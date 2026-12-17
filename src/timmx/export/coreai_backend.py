from __future__ import annotations

import asyncio
import os
import platform
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from enum import StrEnum
from pathlib import Path
from typing import Annotated

import torch
import typer

from timmx.console import console
from timmx.errors import ConfigurationError, ExportError
from timmx.export.base import DependencyStatus, ExportBackend
from timmx.export.common import (
    OUTPUT_DEFAULT_HELP,
    BatchSizeOpt,
    CheckpointOpt,
    DeviceOpt,
    InChansOpt,
    InputSizeOpt,
    MeanOpt,
    ModelNameArg,
    NormalizeOpt,
    NumClassesOpt,
    PretrainedOpt,
    SoftmaxOpt,
    StdOpt,
    batch_dynamic_shapes,
    capture_program,
    prepare_export,
    reference_output,
    verify_outputs,
)
from timmx.export.types import Device

# coreai-torch names the converted graph "main" unless told otherwise; the runtime looks it up
# by that name.
ENTRYPOINT = "main"

# coreai-core 1.0.0 mistakes PyPI installs for dev builds and then uses its bundled runtime, which
# cannot target the Neural Engine (apple/coreai-optimization#202). It reads this variable when
# coreai is first imported, so a call inside the export would be too late for some callers.
if (
    platform.system() == "Darwin"
    and int((platform.mac_ver()[0] or "0").split(".")[0]) >= 27
    and "USE_LOCAL_COREAI" not in os.environ
):
    os.environ.setdefault("USE_OS_COREAI", "1")


class ComputeUnits(StrEnum):
    auto = "auto"
    cpu = "cpu"
    gpu = "gpu"
    neural_engine = "neural-engine"


class _ImageInput(torch.nn.Module):
    """Core AI bridges PIL images to unbatched BGRA bytes, not RGB tensors."""

    def __init__(self, model: torch.nn.Module, dtype: torch.dtype):
        super().__init__()
        self.model = model
        self.dtype = dtype

    def forward(self, bgra: torch.Tensor) -> torch.Tensor:
        rgb = bgra[:, :, :3].flip(2).permute(2, 0, 1).unsqueeze(0).contiguous()
        return self.model(rgb.to(self.dtype) / 255)


class CoreAIBackend(ExportBackend):
    name = "coreai"
    help = "Export a timm model to a Core AI asset (.aimodel)."

    def check_dependencies(self) -> DependencyStatus:
        try:
            import coreai_torch  # noqa: F401
        except ImportError:
            return DependencyStatus(
                available=False,
                missing_packages=["coreai-torch"],
                install_hint="pip install 'timmx[coreai]'",
            )
        return DependencyStatus(available=True, missing_packages=[], install_hint="")

    def create_command(self) -> Callable[..., Path]:
        def command(
            model_name: ModelNameArg,
            output: Annotated[
                Path | None,
                typer.Option(
                    help=f"Path of the .aimodel asset directory to write ({OUTPUT_DEFAULT_HELP})."
                ),
            ] = None,
            checkpoint: CheckpointOpt = None,
            pretrained: PretrainedOpt = False,
            num_classes: NumClassesOpt = None,
            in_chans: InChansOpt = None,
            batch_size: BatchSizeOpt = 1,
            input_size: InputSizeOpt = None,
            dynamic_batch: Annotated[
                bool, typer.Option("--dynamic-batch", help="Mark batch axis as dynamic.")
            ] = False,
            device: DeviceOpt = Device.cpu,
            half: Annotated[
                bool,
                typer.Option(
                    "--half",
                    help="Convert the model, its input and its output to float16, which the "
                    "Neural Engine requires; verification then requests the Neural Engine "
                    "(macOS 27+).",
                ),
            ] = False,
            int8: Annotated[
                bool,
                typer.Option(
                    "--int8", help="Quantize weights to per-channel int8 (no calibration)."
                ),
            ] = False,
            image_input: Annotated[
                bool,
                typer.Option(
                    "--image-input",
                    help="Accept one BGRA image instead of a tensor (requires --normalize).",
                ),
            ] = False,
            verify_compute_units: Annotated[
                ComputeUnits,
                typer.Option(
                    help="Verification only: use CPU or prefer GPU or Neural Engine. Auto requests "
                    "the Neural Engine with --half, otherwise uses the runtime default."
                ),
            ] = ComputeUnits.auto,
            verify: Annotated[
                bool,
                typer.Option(help="Reload the saved asset and compare its output with PyTorch."),
            ] = True,
            normalize: NormalizeOpt = False,
            softmax: SoftmaxOpt = False,
            mean: MeanOpt = None,
            std: StdOpt = None,
        ) -> Path:
            if output is not None and output.suffix != ".aimodel":
                raise ConfigurationError("--output must be an .aimodel path for Core AI.")
            if dynamic_batch and batch_size < 2:
                raise ConfigurationError(
                    "--dynamic-batch requires --batch-size >= 2 for stable symbolic shape capture."
                )

            if int8 and dynamic_batch:
                raise ConfigurationError("--int8 requires a static batch for Core AI.")
            if image_input and not normalize:
                raise ConfigurationError("--image-input requires --normalize.")
            if image_input and batch_size != 1:
                raise ConfigurationError("--image-input requires --batch-size 1.")
            if verify_compute_units == ComputeUnits.neural_engine and not half:
                raise ConfigurationError("--verify-compute-units neural-engine requires --half.")
            coreai_torch = _import_coreai_torch()
            options = _verification_options(verify_compute_units, half) if verify else None

            prep = prepare_export(
                model_name=model_name,
                output=output,
                default_suffix=".aimodel",
                checkpoint=checkpoint,
                pretrained=pretrained,
                num_classes=num_classes,
                in_chans=in_chans,
                batch_size=batch_size,
                input_size=input_size,
                device=device,
                normalize=normalize,
                softmax=softmax,
                mean=mean,
                std=std,
            )

            model, example_input = prep.model, prep.example_input
            image_types = None
            if image_input:
                # Core AI Torch uses the dialect enum; authoring.FourCC only exposes RGBA.
                from coreai._compiler.dialects.coreai import FourCC
                from coreai.authoring import ImageType

                channels, height, width = prep.resolved_input_size
                if channels != 3:
                    raise ConfigurationError("--image-input requires a 3-channel RGB model.")
                image_types = {"input": ImageType(FourCC.BGRA32, height, width)}
                # Compare against the same byte-valued RGB pixels that verification will feed.
                example_input = torch.randint_like(example_input, 256) / 255
            expected = reference_output(model, example_input) if verify else None
            if half:
                model, example_input = model.half(), example_input.half()
                # create_timm_model's exportable=True turns timm's fused attention off (old ONNX
                # export could not take SDPA). get_decomp_table() keeps SDPA whole for the
                # runtime's kernel; without it macOS 27.0.1's Neural Engine runs ViT ~10x slower.
                _set_fused_attn(model, True)

            capture_input = example_input
            if image_input:
                capture_input = torch.zeros(
                    (height, width, 4), dtype=torch.uint8, device=example_input.device
                )

            def capture() -> torch.export.ExportedProgram:
                capture_model = model
                if int8:
                    capture_model = _quantize_weights(model, example_input)
                if image_input:
                    capture_model = _ImageInput(capture_model, example_input.dtype)
                program = capture_program(
                    capture_model, capture_input, dynamic_shapes=batch_dynamic_shapes(dynamic_batch)
                )
                try:
                    # get_decomp_table() keeps composite ops (SDPA, instance_norm, pixel_shuffle)
                    # intact so the Core AI runtime can pick its own kernels for them.
                    table = coreai_torch.get_decomp_table()
                    table[torch.ops.aten.adaptive_avg_pool2d.default] = _adaptive_avg_pool2d
                    return program.run_decompositions(table)
                except Exception as exc:
                    raise ExportError(f"torch.export decomposition failed: {exc}") from exc

            exported_program = capture()
            if half and _has_sdpa_over_4d(exported_program):
                # Apple's Neural Engine compiler aborts the whole process on SDPA over 5-D
                # tensors (twins, hiera), so those models keep timm's unfused attention.
                _set_fused_attn(model, False)
                exported_program = capture()

            try:
                program = (
                    coreai_torch.TorchConverter()
                    .add_exported_program(
                        exported_program,
                        input_names=["input"],
                        input_image_types=image_types,
                        output_names=["output"],
                        entrypoint_name=ENTRYPOINT,
                    )
                    .to_coreai()
                )
            except Exception as exc:
                raise ExportError(f"Core AI conversion failed: {exc}") from exc

            try:
                program.save_asset(prep.output_path)
            except Exception as exc:
                raise ExportError(f"Failed to save Core AI asset: {exc}") from exc

            if verify:
                _verify_asset(
                    prep.output_path,
                    example_input,
                    expected,
                    options=options,
                    image_input=image_input,
                )

            return prep.output_path

        return command


def _import_coreai_torch() -> object:
    try:
        import coreai_torch
    except ImportError as exc:
        raise ExportError(
            "coreai-torch is required for Core AI export. Install with: pip install 'timmx[coreai]'"
        ) from exc
    return coreai_torch


def _quantize_weights(model: torch.nn.Module, example_input: torch.Tensor) -> torch.nn.Module:
    """Finalize int8 weights as Core AI ops before torch.export capture."""
    try:
        from coreai_opt.quantization import Quantizer, QuantizerConfig

        quantizer = Quantizer(model, QuantizerConfig.presets.w8())
        quantizer.prepare((example_input,))
        return quantizer.finalize()
    except ImportError as exc:
        raise ExportError("Core AI --int8 requires coreai-opt. Install 'timmx[coreai]'.") from exc
    except Exception as exc:
        raise ExportError(f"Core AI weight quantization failed: {exc}") from exc


def _adaptive_avg_pool2d(x: torch.Tensor, output_size: list[int]) -> torch.Tensor:
    """torch's decomposition minus the as_strided it adds to 1x1 pooling of channels-last tensors.

    Core AI cannot convert as_strided, and ConvNeXt's final pooling is channels-last.
    """
    if list(output_size) == [1, 1]:
        return x.mean((-2, -1), keepdim=True)
    return torch._adaptive_avg_pool2d(x, output_size)


def _set_fused_attn(model: torch.nn.Module, enabled: bool) -> None:
    for module in model.modules():
        if hasattr(module, "fused_attn"):
            module.fused_attn = enabled


def _has_sdpa_over_4d(program: torch.export.ExportedProgram) -> bool:
    return any(
        node.target is torch.ops.aten.scaled_dot_product_attention.default
        and node.args[0].meta["val"].dim() > 4
        for node in program.graph.nodes
    )


def _verification_options(units: ComputeUnits, half: bool) -> object | None:
    from coreai.runtime import SpecializationOptions

    if units == ComputeUnits.auto and not half:
        return None
    if not SpecializationOptions.is_supported():
        if units != ComputeUnits.auto:
            raise ConfigurationError(
                "--verify-compute-units requires the macOS 27+ system runtime "
                "(set USE_OS_COREAI=1 before starting Python)."
            )
        if platform.system() == "Darwin":
            console.print(
                "[bold yellow]note:[/bold yellow] verifying without the Neural Engine, which needs "
                "the macOS 27+ system runtime (set USE_OS_COREAI=1 before starting Python)."
            )
        return None

    from coreai.runtime import ComputeUnitKind

    if units == ComputeUnits.cpu:
        return SpecializationOptions.cpu_only()
    unit = ComputeUnitKind.gpu() if units == ComputeUnits.gpu else ComputeUnitKind.neural_engine()
    console.print(
        f"[dim]verify: requesting {'GPU' if units == ComputeUnits.gpu else 'Neural Engine'}[/dim]"
    )
    return SpecializationOptions.from_preferred_compute_unit_kind(unit)


def _verify_asset(
    output_path: Path,
    example_input: torch.Tensor,
    expected: torch.Tensor,
    *,
    options: object | None,
    image_input: bool,
) -> None:
    """Reload the asset and, on macOS, run it against the PyTorch reference."""
    try:
        from coreai.authoring import AIModelAsset

        if platform.system() != "Darwin":
            AIModelAsset.load(output_path)
            console.print("[dim]verify: asset only (Core AI inference needs macOS)[/dim]")
            return
        # A worker thread has no running event loop, so asyncio.run() also works when the
        # caller is inside one (Jupyter, async code).
        with ThreadPoolExecutor(max_workers=1) as pool:
            run = _run_asset(output_path, example_input, options, image_input)
            actual = pool.submit(asyncio.run, run).result()
    except Exception as exc:
        raise ExportError(f"Saved Core AI asset failed verification: {exc}") from exc
    verify_outputs(expected, actual, backend="Core AI")


async def _run_asset(
    output_path: Path, example_input: torch.Tensor, options: object | None, image_input: bool
) -> object:
    from coreai.runtime import AIModel, NDArray

    x = example_input.detach().cpu()
    if image_input:
        from PIL import Image

        feed = Image.fromarray((x[0].permute(1, 2, 0) * 255).round().byte().numpy())
    else:
        feed = NDArray(x)
    model = await AIModel.load(output_path, options)
    function = model.load_function(ENTRYPOINT)
    outputs = await function({"input": feed})
    return outputs["output"].numpy()
