from __future__ import annotations

from collections.abc import Callable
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


class OpenVINOBackend(ExportBackend):
    name = "openvino"
    help = "Export a timm model to OpenVINO IR (.xml + .bin)."

    def check_dependencies(self) -> DependencyStatus:
        try:
            import openvino  # noqa: F401
        except ImportError:
            return DependencyStatus(
                available=False,
                missing_packages=["openvino"],
                install_hint="pip install 'timmx[openvino]'",
            )
        return DependencyStatus(available=True, missing_packages=[], install_hint="")

    def create_command(self) -> Callable[..., Path]:
        def command(
            model_name: ModelNameArg,
            output: Annotated[
                Path | None,
                typer.Option(
                    help=f"Path of the IR .xml file (the .bin is written alongside; "
                    f"{OUTPUT_DEFAULT_HELP})."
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
            fp16: Annotated[
                bool, typer.Option(help="Compress weights to fp16 in the saved IR.")
            ] = True,
            verify: Annotated[
                bool,
                typer.Option(
                    help="Reload the saved IR on CPU and compare its output with PyTorch."
                ),
            ] = True,
            normalize: NormalizeOpt = False,
            softmax: SoftmaxOpt = False,
            mean: MeanOpt = None,
            std: StdOpt = None,
        ) -> Path:
            if output is not None and output.suffix != ".xml":
                raise ConfigurationError("--output must be an .xml path for OpenVINO IR.")

            ov = _import_openvino()

            prep = prepare_export(
                model_name=model_name,
                output=output,
                default_suffix=".xml",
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

            example_input = prep.example_input
            if dynamic_batch and batch_size == 1:
                # torch.export would fix a batch dimension of size 1
                example_input = example_input.repeat(2, 1, 1, 1)
            program = capture_program(
                prep.model, example_input, dynamic_shapes=batch_dynamic_shapes(dynamic_batch)
            )
            # With any dynamic dimension, OpenVINO makes height and width dynamic too unless given
            shape = [-1 if dynamic_batch else batch_size, *prep.resolved_input_size]
            try:
                ov_model = ov.convert_model(program, input=[shape])
                ov_model.inputs[0].get_tensor().set_names({"input"})
                ov_model.outputs[0].get_tensor().set_names({"output"})
            except Exception as exc:
                raise ExportError(f"OpenVINO conversion failed: {exc}") from exc

            try:
                ov.save_model(ov_model, str(prep.output_path), compress_to_fp16=fp16)
            except Exception as exc:
                raise ExportError(f"Failed to save OpenVINO model: {exc}") from exc

            if verify:
                _verify_ir(ov, prep.output_path, prep.model, prep.example_input)

            return prep.output_path

        return command


def _verify_ir(
    ov: object, output_path: Path, model: torch.nn.Module, example_input: torch.Tensor
) -> None:
    """Verify the IR the way it will be loaded, then in f32 if the platform default fails.

    The CPU plugin picks its inference precision per platform: f16 on Apple silicon, bf16 on
    AVX512_BF16/AMX x86, f32 elsewhere. Reduced precision turns some models into noise (convnext
    layer scale) or keeps them from loading (hiera) although the IR is correct, and OpenVINO
    ignores the hint when it is stored in the IR, so the user has to set it at load time; the note
    tells them exactly when.
    """
    core = ov.Core()
    expected = reference_output(model, example_input)
    x = example_input.cpu().numpy()
    try:
        default_precision = core.get_property("CPU", "INFERENCE_PRECISION_HINT").get_type_name()
    except Exception as exc:
        raise ExportError(f"Saved OpenVINO model failed verification: {exc}") from exc

    def check(config: dict[str, str] | None = None) -> None:
        try:
            actual = core.compile_model(str(output_path), "CPU", config)(x)[0]
        except Exception as exc:
            raise ExportError(f"Saved OpenVINO model failed verification: {exc}") from exc
        verify_outputs(expected, actual, backend="OpenVINO")

    try:
        check()
        return
    except ExportError:
        if default_precision == "f32":
            raise
    check({"INFERENCE_PRECISION_HINT": "f32"})
    console.print(
        "[bold yellow]note:[/bold yellow] the output matches PyTorch only with "
        f"INFERENCE_PRECISION_HINT=f32; this CPU's OpenVINO default is {default_precision}, which "
        "does not work for this model, so set the hint when loading the IR.",
        highlight=False,
    )


def _import_openvino() -> object:
    try:
        import openvino as ov
    except ImportError as exc:
        raise ExportError(
            "openvino is required for OpenVINO export. Install with: pip install 'timmx[openvino]'"
        ) from exc
    return ov
