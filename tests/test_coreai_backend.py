import asyncio
import os
import platform
import runpy
from pathlib import Path

import numpy as np
import pytest
import torch

from timmx.errors import ConfigurationError
from timmx.export import coreai_backend
from timmx.export.common import create_timm_model, wrap_with_preprocessing
from timmx.export.coreai_backend import CoreAIBackend

pytest.importorskip("coreai_torch")

# The Core AI runtime only executes on Apple platforms; conversion works everywhere.
requires_runtime = pytest.mark.skipif(
    platform.system() != "Darwin", reason="Core AI inference requires macOS"
)


def _build_kwargs(output_path: Path, **overrides: object) -> dict:
    kwargs: dict[str, object] = {
        "model_name": "resnet18",
        "output": output_path,
        "checkpoint": None,
        "pretrained": False,
        "num_classes": None,
        "in_chans": None,
        "batch_size": 1,
        "input_size": (3, 32, 32),
        "dynamic_batch": False,
        "device": "cpu",
        "half": False,
        "verify": True,
        "normalize": False,
        "softmax": False,
        "mean": None,
        "std": None,
    }
    kwargs.update(overrides)
    return kwargs


def _run_asset(output_path: Path, x: torch.Tensor, *, neural_engine: bool = False) -> np.ndarray:
    from coreai.runtime import AIModel, NDArray

    options = coreai_backend._verification_options(coreai_backend.ComputeUnits.auto, neural_engine)

    async def run() -> np.ndarray:
        model = await AIModel.load(output_path, options)
        function = model.load_function("main")
        assert function.desc.input_names == ["input"]
        assert function.desc.output_names == ["output"]
        outputs = await function({"input": NDArray(x)})
        return outputs["output"].numpy()

    return asyncio.run(run())


def test_export_coreai_writes_asset_and_verifies(tmp_path: Path) -> None:
    output_path = tmp_path / "resnet18.aimodel"
    CoreAIBackend().create_command()(**_build_kwargs(output_path))

    assert output_path.is_dir()
    assert {p.name for p in output_path.iterdir()} >= {"main.mlirb", "metadata.json"}


def test_rejects_non_aimodel_output(tmp_path: Path) -> None:
    with pytest.raises(ConfigurationError, match=".aimodel"):
        CoreAIBackend().create_command()(**_build_kwargs(tmp_path / "resnet18.mlpackage"))


def test_rejects_dynamic_batch_with_batch_size_1(tmp_path: Path) -> None:
    with pytest.raises(ConfigurationError, match="--batch-size >= 2"):
        CoreAIBackend().create_command()(
            **_build_kwargs(tmp_path / "resnet18.aimodel", dynamic_batch=True)
        )


@requires_runtime
def test_export_coreai_names_io_and_matches_pytorch(tmp_path: Path) -> None:
    seed = 123
    x = torch.rand(1, 3, 32, 32)

    torch.manual_seed(seed)
    reference = create_timm_model(
        "resnet18", pretrained=False, checkpoint=None, num_classes=None, in_chans=None
    ).eval()

    output_path = tmp_path / "resnet18.aimodel"
    torch.manual_seed(seed)
    CoreAIBackend().create_command()(**_build_kwargs(output_path))

    np.testing.assert_allclose(
        _run_asset(output_path, x), reference(x).detach().numpy(), atol=1e-4, rtol=1e-4
    )


class _Captured(Exception):
    pass


def _spy_on_capture(monkeypatch: pytest.MonkeyPatch, stop_at: int) -> list[tuple]:
    """Record (weight dtype, input dtype, fused_attn flags) per capture; stop at the `stop_at`th."""
    calls: list[tuple] = []
    capture_program = coreai_backend.capture_program

    def spy(model: torch.nn.Module, example_input: torch.Tensor, **kwargs: object) -> object:
        fused = [m.fused_attn for m in model.modules() if hasattr(m, "fused_attn")]
        calls.append((next(model.parameters()).dtype, example_input.dtype, fused))
        if len(calls) == stop_at:
            raise _Captured
        return capture_program(model, example_input, **kwargs)

    monkeypatch.setattr(coreai_backend, "capture_program", spy)
    return calls


def test_half_captures_float16_model_with_fused_attention(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls = _spy_on_capture(monkeypatch, stop_at=1)
    with pytest.raises(_Captured):
        CoreAIBackend().create_command()(
            **_build_kwargs(
                tmp_path / "vit.aimodel",
                model_name="vit_tiny_patch16_224",
                input_size=None,
                half=True,
            )
        )

    [(weight_dtype, input_dtype, fused)] = calls
    assert weight_dtype == input_dtype == torch.float16
    assert fused and all(fused)


def test_half_unfuses_attention_over_5d_tensors(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # twins' locally grouped attention runs SDPA on 5-D tensors, which aborts the ANE compiler.
    calls = _spy_on_capture(monkeypatch, stop_at=2)
    with pytest.raises(_Captured):
        CoreAIBackend().create_command()(
            **_build_kwargs(
                tmp_path / "twins.aimodel", model_name="twins_svt_small", input_size=None, half=True
            )
        )

    assert [all(fused) for _, _, fused in calls] == [True, False]
    assert not any(calls[1][2])


@requires_runtime
def test_half_export_has_float16_io_and_matches_pytorch(tmp_path: Path) -> None:
    seed = 789
    x = torch.rand(1, 3, 32, 32)

    torch.manual_seed(seed)
    reference = create_timm_model(
        "resnet18", pretrained=False, checkpoint=None, num_classes=None, in_chans=None
    ).eval()

    output_path = tmp_path / "resnet18_half.aimodel"
    torch.manual_seed(seed)
    CoreAIBackend().create_command()(**_build_kwargs(output_path, half=True))

    actual = _run_asset(output_path, x.half(), neural_engine=True)
    assert actual.dtype == np.float16
    np.testing.assert_allclose(actual, reference(x).detach().numpy(), atol=1e-2, rtol=1e-2)


@requires_runtime
def test_verify_works_inside_a_running_event_loop(tmp_path: Path) -> None:
    async def export() -> Path:
        return CoreAIBackend().create_command()(**_build_kwargs(tmp_path / "resnet18.aimodel"))

    assert asyncio.run(export()).is_dir()


@requires_runtime
def test_dynamic_batch_accepts_other_batch_sizes(tmp_path: Path) -> None:
    output_path = tmp_path / "resnet18_dynamic.aimodel"
    CoreAIBackend().create_command()(**_build_kwargs(output_path, batch_size=2, dynamic_batch=True))

    for batch_size in (1, 3):
        actual = _run_asset(output_path, torch.rand(batch_size, 3, 32, 32))
        assert actual.shape == (batch_size, 1000)


@requires_runtime
def test_export_coreai_normalize_softmax_matches_wrapped_pytorch(tmp_path: Path) -> None:
    seed = 456
    mean = (0.5, 0.25, 0.75)
    std = (0.125, 0.5, 0.25)
    x = torch.rand(2, 3, 32, 32)

    torch.manual_seed(seed)
    reference = create_timm_model(
        "resnet18", pretrained=False, checkpoint=None, num_classes=None, in_chans=None
    ).eval()
    wrapped = wrap_with_preprocessing(
        reference, normalize=True, softmax=True, mean=mean, std=std
    ).eval()

    output_path = tmp_path / "resnet18_wrapped.aimodel"
    torch.manual_seed(seed)
    CoreAIBackend().create_command()(
        **_build_kwargs(output_path, batch_size=2, normalize=True, softmax=True, mean=mean, std=std)
    )

    actual = _run_asset(output_path, x)
    np.testing.assert_allclose(actual, wrapped(x).detach().numpy(), atol=1e-4, rtol=1e-4)
    np.testing.assert_allclose(actual.sum(axis=-1), np.ones(2), atol=1e-4, rtol=0)


def test_channels_last_pooling_converts(tmp_path: Path) -> None:
    """ConvNeXt pools a channels-last tensor, which torch decomposes into an unsupported op."""
    output_path = tmp_path / "convnext.aimodel"
    CoreAIBackend().create_command()(**_build_kwargs(output_path, model_name="convnext_atto"))
    assert output_path.is_dir()


@pytest.mark.parametrize(
    ("options", "message"),
    [
        ({"image_input": True}, "requires --normalize"),
        ({"image_input": True, "normalize": True, "batch_size": 2}, "--batch-size 1"),
        (
            {"image_input": True, "normalize": True, "in_chans": 1, "input_size": (1, 32, 32)},
            "3-channel",
        ),
        ({"int8": True, "dynamic_batch": True, "batch_size": 2}, "static batch"),
        ({"verify_compute_units": "neural-engine"}, "requires --half"),
    ],
)
def test_coreai_invalid_combinations(tmp_path, options, message):
    with pytest.raises(ConfigurationError, match=message):
        CoreAIBackend().create_command()(**_build_kwargs(tmp_path / "invalid.aimodel", **options))


def test_image_input_is_unbatched_bgra_with_alpha_ignored():
    bgra = torch.tensor([[[0, 51, 255, 42], [255, 102, 0, 1]]], dtype=torch.uint8)
    rgb = coreai_backend._ImageInput(torch.nn.Identity(), torch.float32)(bgra)
    torch.testing.assert_close(rgb, torch.tensor([[[[1.0, 0.0]], [[0.2, 0.4]], [[0.0, 1.0]]]]))


@pytest.mark.parametrize("half", [False, True])
def test_image_asset_verifies_against_rgb_reference(tmp_path, half):
    output = tmp_path / "image.aimodel"
    CoreAIBackend().create_command()(
        **_build_kwargs(output, normalize=True, image_input=True, half=half)
    )
    assert output.is_dir()


def test_int8_weights_are_packed(tmp_path):
    output = tmp_path / "int8.aimodel"
    CoreAIBackend().create_command()(**_build_kwargs(output, half=True, int8=True))
    # Dense resnet18 fp16 weights alone take over 23 MB.
    assert sum(p.stat().st_size for p in output.rglob("*") if p.is_file()) < 15_000_000


def test_explicit_compute_preference_requires_supported_runtime(monkeypatch):
    from coreai.runtime import SpecializationOptions

    monkeypatch.setattr(SpecializationOptions, "is_supported", lambda: False)
    with pytest.raises(ConfigurationError, match="USE_OS_COREAI"):
        coreai_backend._verification_options(coreai_backend.ComputeUnits.gpu, True)
    assert coreai_backend._verification_options(coreai_backend.ComputeUnits.auto, True) is None


@pytest.mark.parametrize(("version", "expected"), [("27.2.1", "1"), ("26.4", None), ("", None)])
def test_system_runtime_is_selected_from_macos_27(monkeypatch, version, expected):
    # setenv first, so that monkeypatch also undoes what the module sets.
    for name in ("USE_OS_COREAI", "USE_LOCAL_COREAI"):
        monkeypatch.setenv(name, "")
        monkeypatch.delenv(name)
    monkeypatch.setattr(platform, "system", lambda: "Darwin")
    monkeypatch.setattr(platform, "mac_ver", lambda: (version, ("", "", ""), ""))
    runpy.run_path(coreai_backend.__file__)
    assert os.environ.get("USE_OS_COREAI") == expected
