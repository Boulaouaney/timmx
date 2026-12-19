# AGENTS.md

## Purpose

This repository provides `timmx`, an extensible CLI/package for exporting `timm` models to
deployment formats. Keep architecture backend-oriented so new formats can be added with minimal
touch points.

Current built-in backends:
- `coreai`
- `coreml`
- `executorch`
- `litert`
- `ncnn`
- `onnx`
- `openvino`
- `tensorrt`
- `torch-export`
- `torchscript`

## Development Commands

```bash
uv sync --extra onnx --extra openvino --extra coreml --extra ncnn --extra coreai --extra executorch --extra litert --group dev  # install extras + pytest
uv run pytest                               # all tests
uv run pytest tests/test_cli.py::test_name  # one test
uvx ruff format . && uvx ruff check .       # format + lint (import sorting included)
uvx tombi format pyproject.toml && uvx tombi lint pyproject.toml  # TOML format + lint
uv build
```

The `justfile` wraps these (`just sync|fmt|lint|test|build|check`).

## Non-Negotiable Tooling Rules

- Use `uv` for dependency management, execution, and builds.
- Script execution: `uv run script.py`
- Python interpreter: `uv run python`
- Module execution: `uv run -m module_name`
- CLI tools (including this project): `uv run timmx ...`
- Build packages with `uv build`
- Run Ruff only through `uvx ruff`, and tombi (TOML formatter/linter) through `uvx tombi`

## Python and Typing Rules

- Minimum Python version is `>=3.11`.
- Use modern built-in typing syntax (`list[str]`, `dict[str, int]`, `A | B`).
- Do not import from `typing` unless a genuinely missing built-in type feature is required.

## Project Layout

- Source package: `src/timmx/`
- Export backend interface: `src/timmx/export/base.py` (`ExportBackend` ABC, `DependencyStatus`)
- Backend registry: `src/timmx/export/registry.py`
- Backend implementations: `src/timmx/export/<format>_backend.py`
- Shared model helpers: `src/timmx/export/common.py` (includes `PrePostWrapper` for preprocessing/postprocessing wrapping, `wrap_with_preprocessing()` helper, `capture_program()`/`batch_dynamic_shapes()` for `torch.export` capture, and `MeanOpt`/`StdOpt`/`NormalizeOpt`/`SoftmaxOpt` Typer type aliases)
- Shared console: `src/timmx/console.py` (rich `Console` instance for all terminal output)
- CLI entrypoint: `src/timmx/cli.py` (includes `info` model inspection, `list` model search, and `doctor` diagnostic commands)
- Python API: `src/timmx/api.py` (`timmx.export_model(backend, model_name, **options)` calls the backend command with the CLI flags as kwargs and returns the written path; `timmx.backends()` lists names)
- Tests: `tests/` (`conftest.py` holds the shared int8 calibration-normalization cases and the
  `calibration_case`/`calibration_capture` fixtures used by the executorch, litert and tensorrt tests)

## Backend Design Contract

Every backend must:
- Implement `ExportBackend` (`name`, `help`, `create_command`)
- If the backend has optional dependencies, override `check_dependencies()` returning `DependencyStatus`
- `create_command()` returns a Typer-compatible function with `Annotated` type parameters that
  returns `prep.output_path` (the Python API relies on it; Typer ignores the return value)
- Own all format-specific CLI flags (as Typer-annotated params) in its own module
- Raise `timmx.errors.TimmxError` subclasses for user-facing failures (the CLI wrapper catches these and exits with code 2)
- Use `typer.Option("--flag-name")` with explicit param_decls for store-true flags (no `--no-` form)
- Use plain `bool` defaults (no explicit param_decls) for `--flag/--no-flag` toggles
- Use `StrEnum` types for choices (e.g., `Device`, `LiteRTMode`, `ConvertTo`)
- Use `tuple[int, int, int] | None` for `--input-size`
- Capture with `capture_program()` and build `--dynamic-batch` shapes with `batch_dynamic_shapes()`
  from `common.py` (the batch bounds differ per backend, the capture call and its error do not)
- Take `output: OutputOpt` (`Path | None`) and pass `default_suffix` (the format's extension, or
  a directory suffix such as `_ncnn`) to `prepare_export()`, which resolves a missing `--output`
  to `<model name><suffix>` in the current directory via `default_output_path()` (`/` and `:`
  become `_`) and refuses to overwrite an existing default path

The CLI must remain format-agnostic and dispatch through the registry.

Runtime nuance:
- `--in-chans` currently supports only `1` or `3`. For 1-channel models, shared
  normalization/calibration helpers average RGB mean/std values down to a single grayscale value.
- For `onnx`, `--slim` (default `True`) runs onnxslim after export for graph optimization (constant
  folding, dead-code elimination, operator fusion); disable with `--no-slim`.
- `torch.onnx.export` is always called with `dynamo=True`; torch `>=2.11` removed the `fallback`
  kwarg, so never pass it.
- Every backend verifies its artifact by default (`--verify/--no-verify`): it reloads the written
  file, runs it on the sample input (int8 exports: the first calibration batch) and calls
  `verify_outputs()` in `common.py`, which prints cosine similarity / max abs diff versus PyTorch
  and raises `ExportError` below `VERIFY_MIN_COSINE` (0.9), keeping the file. `onnx` verifies with
  `onnxruntime` (in the `onnx` extra), `ncnn` with the `ncnn` package (in the `ncnn` extra),
  `executorch` with `executorch.runtime` (CoreML and MLX delegates: macOS only, skipped elsewhere),
  `coreml` by prediction on macOS (metadata-only elsewhere), `litert` with the LiteRT
  interpreter (quantizing int8 inputs/outputs with the model's scale/zero point), `tensorrt` by
  deserializing the engine and running it with torch CUDA buffers (`execute_async_v3`).
- For `coreml`, `--source` selects model capture: `torch-export` (default,
  `torch.export.export()` → `run_decompositions({})` → `ct.convert()`) or `trace`
  (`torch.jit.trace`). Trace fails on ViT/DeiT/Swin with coremltools 9 + torch 2.13, torch-export
  fails on Swin; conversion errors hint at the other source. `_name_io()` renames the single
  input/output to `input`/`output` for both sources. With `torch-export`, `ct.convert()`
  auto-infers shapes from the `ExportedProgram` (no `inputs=` needed), and `--dynamic-batch`
  requires `--batch-size >= 2`. `--batch-upper-bound` applies to both sources (sets `max=` on
  `torch.export.Dim` for torch-export, `ct.RangeDim.upper_bound` for trace).
- For `coreml`, `--compute-precision` is valid only when `--convert-to mlprogram`.
- For `coreml`, `--verify-compute-units all|cpu|cpu-gpu|cpu-ne` picks the `ct.ComputeUnit` used to load
  the saved model for verification (the app chooses its own at load time; the file is the same).
  fp16 results differ between the Neural Engine and the CPU (an M1 benchmark showed cosine 0.995 vs
  1.0 on efficientnet_b0), so verify with the units the app will request.
- For `coreml`, `--image-input` passes `ct.ImageType(scale=1/255, color_layout=RGB|GRAYSCALE)` as
  `inputs=` to `ct.convert()` (works with both capture sources); it requires `--normalize` (mean/std
  stay in the wrapper because `ImageType` has a scalar `scale`, so per-channel std cannot be folded
  in exactly) and `--batch-size 1` (image inputs are single images). `--class-labels FILE` sets
  `ct.ClassifierConfig`, whose outputs are `classLabel` + `classLabel_probs`; `_name_io()` then
  renames only the input, and verification reads the probabilities dict back in label order. Both
  together are what the Xcode model preview needs.
- For `coreai`, `--output` must be an `.aimodel` path; the asset is a *directory* that
  `AIProgram.save_asset()` creates (and replaces if it already exists), so `prepare_export` is
  called without `output_is_dir`. Conversion is `torch.export.export()` →
  `run_decompositions(coreai_torch.get_decomp_table())` → `TorchConverter().add_exported_program(
  ..., input_names=["input"], output_names=["output"], entrypoint_name="main")` → `to_coreai()`,
  which returns an already-optimized program (coreai-torch 0.4.3 removed `optimize()`). The decomp
  table matters: it keeps composite ops (SDPA, `instance_norm`, `pixel_shuffle`) intact for the
  runtime. `_adaptive_avg_pool2d()` overrides one entry: torch's own decomposition adds an
  unsupported `as_strided` to 1x1 pooling of channels-last tensors (ConvNeXt, DaViT, MaxViT).
  `--dynamic-batch` requires `--batch-size >= 2` and then accepts any batch size at runtime (no
  upper bound to plan for, unlike Core ML/ExecuTorch).
  Verification is macOS-only — `coreai.runtime` is async (`await AIModel.load(path)`, then
  `await function({...})`), so it runs under `asyncio.run()`; conversion itself works on Linux, but
  loading an asset there fails with an opaque "No such file or directory", so off-Darwin `--verify`
  only reloads the asset via `AIModelAsset.load()`.
- For `coreai`, `--half` computes the fp32 reference first, then converts `prep.model` and the
  sample input to float16 in place, so the asset's input and output are float16 too: the Neural
  Engine rejects float32 I/O ("F32 I/Os not supported for this ANE architecture" on an M1), and
  casts at the boundary (the TensorRT `_HalfIO` approach) silently fall back to the GPU. Only fp16
  graphs reach the Neural Engine, and only when the app asks for it; the default specialization
  stays on the GPU. `_verification_options()` builds that request
  (`SpecializationOptions.from_preferred_compute_unit_kind(ComputeUnitKind.neural_engine())`) and
  returns `None` when `SpecializationOptions.is_supported()` is False: the in-package runtime used
  before macOS 27 (CI's `macos-26-arm64` VM) fails any load that is given options ("Failed to load
  model with specialization ... AIModelError error 1"). The `--normalize`/`--softmax` wrapper goes
  to fp16 with the rest: unlike TensorRT, Core AI's fp16 softmax is fine (cosine >= 0.9985 on the
  Neural Engine for resnet50/vit_small/effnet_b0/mnv4). `--half` also sets `fused_attn = True`:
  `create_timm_model`'s `exportable=True` turns timm's fused attention off, and without SDPA the
  Neural Engine runs ViT/DeiT at ~30 ms instead of ~3 ms (M1, macOS 27.0.1); fp32 exports keep
  timm's unfused attention (same speed either way). On 27.2 (same packages) CNNs still reach the
  Neural Engine but attention models silently stay at GPU speed even when it is preferred (vit_small
  8.2 ms fused or unfused, no `aned` error). Apple's Neural Engine compiler aborted the whole
  process on 27.0.1, not retested since (SIGABRT, exit 134, `ANERegionFormationPass`) on SDPA over
  5-D tensors (twins' `LocallyGroupedAttn`, hiera's `MaskUnitAttention`; reproduced with a bare 5-D
  SDPA module), so when `_has_sdpa_over_4d()` finds one in the decomposed program the model is
  re-captured with fused attention off. hiera `--half` failed verification on 27.0.1 (cosine -0.01
  on the Neural Engine; PyTorch fp16 is 0.99999) and passes on 27.2 at GPU speed. Load fp16 assets
  with options: on an M1 (macOS 27.0 to 27.2, coreai-core 1.0.0b3) `AIModel.load(path)` without any
  fails in `aned` (`DoProgramCreate failed`, `0xe00002bd` on 27.0.1, `0xe00002e2` on 27.2, also
  after a reboot), while `SpecializationOptions.default()` (GPU) and the Neural Engine preference
  both load them, and fp32 assets load fine without options. `_verification_options()` requests the
  Neural Engine for `--half`; `--verify-compute-units cpu|gpu|neural-engine` requires the macOS 27+
  system runtime. GPU and NE are preferences. coreai-core 1.0.0 looks itself up as `apple-coreai`,
  so it takes every PyPI install for a dev build and picks its bundled runtime
  (apple/coreai-optimization#202); `coreai_backend.py` therefore sets `USE_OS_COREAI=1` at import on
  macOS 27+, before anything imports `coreai`.
  Verification runs `asyncio.run()` on a worker thread so it also works under a running event loop
  (Jupyter).
- Core AI `--image-input` requires `--normalize`, RGB and batch 1. The runtime feeds PIL images as
  BGRA32 bytes (HWC); convert to contiguous NCHW RGB before normalization or torch.export can emit
  unsupported `as_strided`. `--int8` (weight-only, static batch) uses `coreai-opt`, with or without
  `--half`. Capture the fp32 reference first. Depend on plain `coreai-opt`: its `coreai` extra pins
  exact coreai-core and coreai-torch versions. There is no `--int4`: 4-bit palettes kept pretrained
  resnet18's top-1 on 1 of 24 photo crops (12 with one palette per channel, 21 with `--int8`), while
  verification on random noise still passed. twins `--half --int8` is right on the CPU but wrong on
  the macOS 27.2 GPU (cosine 0.71 to 0.98, so verification can pass).
- For `openvino`, `--output` must be an `.xml` path (the `.bin` is written alongside); `--fp16`
  (default `True`) compresses weights via `ov.save_model(compress_to_fp16=...)`. Conversion is
  `torch.export.export()` → `ov.convert_model()`, which needs the explicit `input=[shape]`: with any
  dynamic dimension it otherwise makes height and width dynamic too. `--dynamic-batch` sets the
  batch dim to `-1` and works with `--batch-size 1` (captured with two samples). Verification
  (`_verify_ir`) compiles the IR on the OpenVINO `CPU` device with the platform default first and,
  if that diverges or does not load on a CPU whose default precision is not f32 (f16 on Apple
  silicon, bf16 on AVX512_BF16/AMX x86), retries with `INFERENCE_PRECISION_HINT=f32`; when only f32
  passes it prints a note telling the user to set the hint at load time (OpenVINO ignores the hint
  stored in the IR). Known cases on Apple silicon: convnext_tiny (cosine -0.02 in f16, 1.0 in f32)
  and pretrained hiera_tiny (f16 does not load).
- For `litert`, supported modes are `fp32`, `fp16`, `dynamic-int8`, and `int8`. `fp16` and
  `dynamic-int8` are post-training weight quantization of the saved `.tflite` via
  `litert-quantizer` (no calibration); `int8` is static PT2E quantization (per-channel by
  default, `--no-per-channel` for per-tensor) and needs calibration data. `int8` models have
  int8 input and output tensors (full-integer).
  There is no `--dynamic-batch` (litert-torch cannot lower a symbolic batch), but the TFLite
  interpreter can `resize_tensor_input()` at runtime for convolutional models.
- For `coreml`, `--half`/`--int8` are mutually exclusive weight quantization flags. neuralnetwork
  uses `quantize_weights()` (`linear` for fp16, `linear_symmetric` for int8); mlprogram uses
  `linear_quantize_weights()` (per-channel int8). `--half` is a no-op on mlprogram (already fp16).
  `--int4` (per-tensor palettes) was removed after 0.12.0 as too lossy: resnet18 kept its top-1 on 6
  of 24 photo crops (23 with `--int8`) and still passed verification on random noise, vit_small and
  efficientnet_b0 failed it.
- For `litert`, `--nhwc-input` exposes the first model input as NHWC (channel-last).
- Known test caveat: with every extra installed, the two `litert` static-int8 tests can fail in a
  full in-process `pytest` run with `No module named 'litert_converter.mlir.dialects.quant'`
  (litert-torch ships no Python `quant` dialect; b/362798610). They pass in isolation and the CLI
  export works, since a real export is a fresh process, so CI and the quality gate run
  `tests/test_litert_backend.py` in its own `pytest` process.
- For `litert`, `tensorrt` and `executorch` `--mode int8`, `--calibration-data` accepts either an
  image directory (timm transforms applied automatically, `--calibration-samples` limits count,
  default 128) or a torch-saved tensor `(N, C, H, W)`. Int8 requires `--calibration-data` or
  the explicit `--random-calibration` escape hatch (random noise, not recommended for production).
  `--mean`/`--std` override the timm data config for calibration image normalization (useful for
  fine-tuned models trained with custom normalization).
- For `ncnn`, `--output` is a directory (not a file); pnnx intermediate files (`model.pt`, `model.pnnx.*`,
  `model_pnnx.py`) and `__pycache__` are removed automatically after export. `--fp16` defaults to `True`.
  Requires `pip install 'timmx[ncnn]'` (installs `pnnx` for conversion and `ncnn` for verification).
  ncnn has no batch dimension: `--batch-size` must be `1`, and pnnx cannot convert batch-dependent
  reshapes (ViT attention) — such exports fail verification (the error appends a hint).
- For `tensorrt`, `--device cuda`, TensorRT `>= 11` (`pip install tensorrt`; the 10.x line was
  never tested) and `onnxscript` (via `pip install 'timmx[onnx]'`) are required. TensorRT export uses
  dynamo-based ONNX as an intermediate step (`external_data=False` to embed weights inline).
- For `tensorrt`, networks are built strongly typed (`NetworkDefinitionCreationFlag.STRONGLY_TYPED`),
  so precision comes from the graph: TensorRT 11 removed `EXPLICIT_BATCH`, the `FP16`/`INT8` builder
  flags and every `IInt8*Calibrator`. `--mode fp16` wraps a deep copy of the model in `_HalfIO`
  (`model.half()` behind fp32 I/O); `--mode int8` runs PT2E static quantization with the built-in
  `_TensorRTQuantizer` (needs `torchao`): symmetric int8 per-tensor activations and per-channel
  weights on the *inputs* of `aten.conv2d`/`aten.linear` only. Zero points must be 0 and quantizing
  conv outputs breaks TensorRT's conv+relu+pool fusion ("could not find any implementation").
  The ONNX then carries QuantizeLinear/DequantizeLinear nodes (opset 18). There is no calibration
  cache. Static int8 is fine for CNNs (resnet18 cos 0.9997, mobilenetv4 0.9999) but poor for
  transformers (vit_tiny cos 0.92 with both MinMax and Histogram activation observers); `fp16`
  keeps the softmax/normalization wrapper in fp32 (`_half_model`) because fp16 softmax overflows.
  Verification deserializes the engine and runs it with torch CUDA buffers.
- For `tensorrt`, `--dynamic-batch` requires `--batch-size >= 2` and uses `torch.export.Dim` for
  dynamic shape capture. Supported precision modes are `fp32`, `fp16`, `int8`.
- For `executorch`, delegates are selected via `--delegate xnnpack` (default), `--delegate coreml` or
  `--delegate mlx` (Apple GPU through the MLX framework, executorch >= 1.5; `MLXPartitioner` from
  `executorch.backends.mlx`). MLX is fp32-only here (its int4/int8 covers linear/embedding layers)
  and rejects `--dynamic-batch`: the lowered program specializes reshapes to the export batch and
  fails at runtime on other sizes. It runs only on Apple silicon (macOS 14+), so verification is
  skipped elsewhere like the CoreML delegate. Benchmarked on an M1 it sits at PyTorch MPS speed,
  3-20x behind the CoreML delegate on the Neural Engine, but it captured every timm model tried
  (including Swin, which Core ML cannot) with cosine 1.0000.
- For `executorch`, modes are `fp32`, `dynamic-int8` and `int8`. INT8 uses PT2E quantization with
  the appropriate quantizer per delegate (`XNNPACKQuantizer` for xnnpack, `CoreMLQuantizer` for
  coreml). `dynamic-int8` (xnnpack only, `is_dynamic=True`, no calibration data, incompatible with
  `--dynamic-batch`) is the mode that keeps transformers accurate; static int8 on ViT is garbage.
- For `executorch`, `--compute-precision float16|float32` controls CoreML compute precision (only
  valid with `--delegate coreml`, defaults to float16). CoreML int8 auto-sets iOS 17 deployment target.
- For `executorch`, `--dynamic-batch` requires `--batch-size >= 2` and plans memory for
  `--batch-upper-bound` (default 8, must be `>= --batch-size`); the runtime rejects larger batches.
  `_keep_batch_range()` widens the batch range lower bound to 1 (torch's 0/1 specialization would
  make the CoreML delegate reject batch 1) and suppresses ShapeEnv guards during lowering: XNNPACK
  passes re-trace convs, and torch's CPU conv heuristics guard on `batch < 16`, which otherwise
  narrows the range and clamps the memory plan to 15 (or specializes the batch entirely).
- For `torch-export`, dynamic batch capture is only stable with sample `--batch-size >= 2`.
- For `torchscript`, `--method` selects `trace` (default, recommended) or `script`.
- For `onnx`, `openvino`, `torchscript`, `coreml`, `coreai`, `torch-export`, `ncnn`, `executorch`,
  `litert`, and `tensorrt`, `--normalize` wraps the model with timm's mean/std normalization (via
  `PrePostWrapper` in `common.py`), so exported models accept unnormalized `[0, 1]` float input.
  `--softmax` adds a softmax output layer independently; combine it with `--normalize` when you want
  both embedded preprocessing and probability outputs, or use it alone if your runtime already feeds
  normalized tensors. `--mean`/`--std` override embedded normalization and therefore require
  `--normalize`; for `litert`, `tensorrt`, and `executorch` int8 calibration, they also override
  calibration image preprocessing.

## Adding a New Export Backend

1. Create `src/timmx/export/<format>_backend.py`.
2. Implement `ExportBackend` with `create_command()` returning a Typer-compatible function.
3. If the backend has optional dependencies, override `check_dependencies()` returning
   `DependencyStatus` and add the extra to `[project.optional-dependencies]` in `pyproject.toml`.
4. Register the backend in `create_builtin_registry()` in
   `src/timmx/export/registry.py`.
5. Add tests:
   - CLI help output coverage (via `typer.testing.CliRunner`)
   - Registry coverage
   - At least one end-to-end export smoke test calling `backend.create_command()(**kwargs)`
6. Update `README.md` format support and usage examples.

## Quality Gates Before Shipping

Run these from repo root:

```bash
uv sync --extra onnx --extra openvino --extra coreml --extra ncnn --extra coreai --extra executorch --extra litert --group dev
uvx ruff format .
uvx ruff check .
uvx tombi format pyproject.toml
uvx tombi lint pyproject.toml
uv run pytest --ignore=tests/test_litert_backend.py
uv run pytest tests/test_litert_backend.py   # own process, see the litert test caveat
uv build
```

## Dependencies

Core dependencies (`timm`, `torch`, `typer`, `rich`, `numpy`) are in `[project.dependencies]`. Backend-specific
deps are optional extras in `[project.optional-dependencies]`: `onnx`, `openvino`, `coreml`, `coreai`,
`litert`, `ncnn`, `executorch`.
TensorRT cannot be resolved cross-platform (CUDA-only wheels) so it is not an extra — users install it
directly with `pip install tensorrt`. Core requires `timm>=1.0.32`, `torch>=2.14,<2.16` and Python
`>=3.11,<3.15`.

Version policy: support only what CI tests. CI installs the committed `uv.lock`, which Dependabot
refreshes weekly, so every dependency is tested at its latest resolvable version. The floors in
`pyproject.toml` are the versions the last release's CI ran with (raise them at each release) and
there are no upper bounds beyond those upstream forces. The one cap is `torch<2.16`: 2.16 removed
TorchScript (`torch.jit.trace`/`script`/`save`/`load`), which `ncnn` (pnnx), `torchscript` and
`coreml --source trace` cannot work without, so lifting the cap means dropping them. ExecuTorch 1.6
(`torch==2.15.0`) and LiteRT Torch 0.11.1 (`torch<2.16`) do not allow 2.16 yet either.
Never add version-conditional compatibility code: when an upstream release breaks a backend, fix
forward or drop the backend.
`[tool.uv] override-dependencies` lifts the `typing-extensions<4.13` cap from LiteRT's
`xdsl==0.28.0` dependency for dev/CI only. Torch 2.15 needs `typing-extensions>=4.13`,
so keep the torch and ExecuTorch floors compatible with 2.14 and 1.5 respectively until
the LiteRT dependency chain allows newer versions. LiteRT Torch 0.11.1 also requires
`typer<0.29` in the combined lock.

Platform gaps: `coremltools` has no Python 3.14 wheels yet, so the `coreml` extra needs Python
`<=3.13`; `coreai-core` only builds for macOS 26+ arm64
and manylinux x86_64. The `litert` extra supports Python 3.11–3.14 on Linux x86_64 or macOS arm64.

Known CI flake: the `windows-latest` job intermittently dies with `Windows fatal exception: code
0xc000001d` (illegal instruction) inside an OpenVINO `infer` call, on runs that do not touch
OpenVINO. GitHub's Windows runner pool is heterogeneous and OpenVINO dispatches kernels per CPU, so
the same commit passes on a rerun. Re-run the failed job (`gh run rerun <id> --failed`) and only
investigate if it repeats on the same head commit.

## Scope Discipline

- Keep changes surgical.
- Avoid speculative abstractions.
- Add configuration only when a real backend requires it.
