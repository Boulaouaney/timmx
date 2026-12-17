# timmx
[![PyPI version](https://img.shields.io/pypi/v/timmx)](https://pypi.org/project/timmx) ![Python versions](https://img.shields.io/pypi/pyversions/timmx) ![License](https://img.shields.io/pypi/l/timmx) [![Ask DeepWiki](https://deepwiki.com/badge.svg)](https://deepwiki.com/Boulaouaney/timmx)

An extensible CLI and Python package for exporting [timm](https://github.com/huggingface/pytorch-image-models) models to various deployment formats. Born out of having too many one-off export scripts for fine-tuned timm models — `timmx` unifies them behind a single command-line interface with a plugin-based backend system.

## Supported Formats

| Format | Command | Output |
|--------|---------|--------|
| ONNX | `timmx export onnx` | `.onnx` |
| OpenVINO | `timmx export openvino` | `.xml` + `.bin` |
| Core ML | `timmx export coreml` | `.mlpackage` / `.mlmodel` |
| Core AI | `timmx export coreai` | `.aimodel` |
| LiteRT / TFLite | `timmx export litert` | `.tflite` |
| ncnn | `timmx export ncnn` | directory (`.param` + `.bin`) |
| TensorRT | `timmx export tensorrt` | `.engine` |
| ExecuTorch | `timmx export executorch` | `.pte` |
| torch.export | `timmx export torch-export` | `.pt2` |
| TorchScript | `timmx export torchscript` | `.pt` |

## Requirements

- Python `>=3.11,<3.15`
- [`uv`](https://docs.astral.sh/uv/)

## Installation

Core install (includes `timm`, `torch`, `typer`, `rich`, `numpy`):

```bash
pip install timmx
```

Install with specific backend extras:

```bash
pip install 'timmx[onnx]'           # ONNX export (onnxruntime included for verification)
pip install 'timmx[openvino]'       # OpenVINO IR export
pip install 'timmx[coreml]'         # Core ML export
pip install 'timmx[coreai]'         # Core AI export (Apple; runtime is macOS-only)
pip install 'timmx[litert]'         # LiteRT/TFLite export
pip install 'timmx[ncnn]'           # ncnn export (via pnnx; ncnn runtime for verification)
pip install 'timmx[executorch]'     # ExecuTorch export (XNNPack, CoreML, MLX delegates)
pip install 'timmx[onnx,coreml]'    # multiple backends
```

TensorRT requires CUDA and must be installed separately:

```bash
pip install tensorrt  # Linux/Windows with CUDA only
```

timmx requires `timm>=1.0.32` and `torch>=2.14`. Some extras have additional requirements.

- **LiteRT** supports Python 3.11–3.14 on Linux x86_64 and macOS arm64. Its dependency
  on `xdsl` currently limits fresh installs to torch 2.14.x and, if installed together,
  ExecuTorch 1.5.x. Use separate environments if you also need ExecuTorch 1.6.
- **Core ML** requires Python 3.11–3.13 because `coremltools` lacks Python 3.14 wheels.
- **Core AI** ships wheels for macOS 26+ arm64 and manylinux x86_64.

Check which backends are available:

```bash
timmx doctor
```

## Quick Start

```bash
uv sync --extra onnx --extra openvino --extra coreml --extra ncnn --extra coreai --extra executorch --extra litert --group dev
uv run timmx doctor
uv run timmx --help
```

## Python API

Every export is also a function call. Options are the backend's CLI flags as keyword arguments
(`--dynamic-batch` becomes `dynamic_batch=True`; paths may be strings and choices are their plain
string values, exactly as on the command line), `output` defaults like the CLI, and the written
path is returned:

```python
import timmx

timmx.backends()  # ['coreai', 'coreml', 'executorch', ...]
path = timmx.export_model("onnx", "resnet18", pretrained=True, dynamic_batch=True)
path = timmx.export_model(
    "litert", "resnet18", mode="int8", calibration_data="./images", output="r18.tflite"
)
```

Failures raise `timmx.TimmxError` subclasses: `ConfigurationError` for an unknown backend,
option or choice value and for incompatible flags, `ExportError` for conversion or verification
failures.

## Export Verification

Every backend reloads the file it just wrote, runs it on the sample input, and compares the
output with PyTorch (cosine similarity and max abs diff are printed). An export whose output
diverges (cosine similarity below `0.9`) fails with exit code 2 so silently broken artifacts
never ship; the file is kept for inspection. Quantized exports are compared on the first
calibration batch. Pass `--no-verify` to skip the check (for example when the runtime is not
available on the export machine). Core ML verification runs on `--verify-compute-units all` by
default; pass `cpu`, `cpu-gpu` or `cpu-ne` to check the units your app will request, since fp16
results on the Neural Engine and the CPU differ slightly.

## Which backend on Apple hardware

Measured on an M1 MacBook Pro (macOS 26.5, batch 1, 224×224, pretrained weights, median of 50
runs): Core ML on the Neural Engine is 5 to 20× faster than every CPU or GPU path (resnet50 2.7 ms,
vit_small 3.8 ms, convnext_tiny 3.6 ms), and the ExecuTorch CoreML delegate matches it exactly.
Core ML on CPU only is still the fastest CPU option, ahead of ncnn, OpenVINO, ONNX Runtime and
XNNPACK. ONNX Runtime's CoreML execution provider is 5 to 10× slower than coremltools on the same
graph, PyTorch MPS and the ExecuTorch MLX delegate sit at GPU speed (20 to 45 ms), and PyTorch eager
on CPU is the slowest of all.

Core AI needs macOS 27 to run at speed (on macOS 26.5 it took roughly 400 ms per call). On the same
M1 with macOS 27.0.1, a default export runs on the GPU (resnet50 8.4 ms, vit_small 9.6 ms), and a
`--half` export loaded with the Neural Engine preferred is the fastest path measured: resnet50
1.9 ms, vit_small 3.0 ms, efficientnet_b0 0.8 ms, mobilenetv4_conv_small 0.6 ms. On macOS 27.2 CNNs
still reach the Neural Engine (resnet50 1.8 ms), but attention models stay at GPU speed even with it
preferred (vit_small 8.2 ms).

## Model Info

Inspect a model's metadata (parameter count, input size, number of classes, etc.) without exporting:

```bash
uv run timmx info resnet18 --pretrained
```

This displays architecture details, parameter counts, default input size, and whether weights are loaded.

## Listing Models

Browse and search available timm models:

```bash
uv run timmx list resnet                        # search by substring
uv run timmx list "resnet*"                     # search by glob pattern
uv run timmx list --pretrained-only resnet      # only models with pretrained weights
```

## Usage Examples

### ONNX

```bash
uv run timmx export onnx resnet18 --pretrained --output ./artifacts/resnet18.onnx
```

`--output` is optional for every backend: without it the file is written to the current
directory as `<model name>.<ext>` (here `resnet18.onnx`; Core ML picks `.mlpackage` or
`.mlmodel` from `--convert-to`, ncnn writes a `<model name>_ncnn/` directory, and `/` or `:` in
hub names such as `hf-hub:timm/resnet50.a1_in1k` become `_`). A default path that already
exists is never overwritten; pass `--output` to overwrite a file on purpose. The written path is
printed when the export finishes.

Export a fine-tuned checkpoint with dynamic batching:

```bash
uv run timmx export onnx resnet18 \
  --checkpoint ./checkpoints/model.pth \
  --input-size 3 224 224 \
  --dynamic-batch \
  --output ./artifacts/resnet18_finetuned.onnx
```

Export with built-in normalization and softmax (the model will expect unnormalized `[0, 1]` float input and output probabilities):

```bash
uv run timmx export onnx resnet18 \
  --pretrained \
  --normalize --softmax \
  --output ./artifacts/resnet18_with_preprocess.onnx
```

> `--normalize` embeds the timm model's mean/std normalization into the graph. `--softmax` adds a softmax layer on the output. Use both flags together if you want a self-contained export that accepts raw `[0, 1]` float input and outputs probabilities; use `--softmax` alone if your inputs are already normalized. `--mean` / `--std` override the embedded normalization and therefore require `--normalize`. `--in-chans` currently supports only `1` or `3`; for grayscale (`--in-chans 1`) exports, RGB mean/std values are averaged down to a single channel.

Exported models are automatically optimized with [onnxslim](https://github.com/inisis/OnnxSlim) (constant folding, dead-code elimination, operator fusion). To skip optimization:

```bash
uv run timmx export onnx resnet18 --pretrained --no-slim --output ./artifacts/resnet18.onnx
```

### OpenVINO

Writes an OpenVINO IR pair (`.xml` + `.bin`); weights are compressed to fp16 by default.
OpenVINO's CPU plugin infers in reduced precision by default on some CPUs (fp16 on Apple silicon,
bf16 on AVX512_BF16/AMX x86), which breaks a few models (ConvNeXt). Verification checks the platform
default first and retries in fp32; if only fp32 matches, the export prints a note telling you to
load the IR with `{"INFERENCE_PRECISION_HINT": "f32"}`.

```bash
uv run timmx export openvino resnet18 \
  --pretrained \
  --output ./artifacts/resnet18.xml
```

Dynamic batch with fp32 weights:

```bash
uv run timmx export openvino resnet18 \
  --pretrained \
  --dynamic-batch \
  --no-fp16 \
  --output ./artifacts/resnet18_dynamic.xml
```

### Core AI

Writes a Core AI asset — a `.aimodel` **directory** holding the Core AI IR bytecode, for Apple's
Core AI inference stack. Conversion goes through `torch.export`, so it handles CNNs and
transformers alike, and the graph's input and output are named `input` and `output`.

```bash
uv run timmx export coreai resnet18 \
  --pretrained \
  --output ./artifacts/resnet18.aimodel
```

Dynamic batch (needs `--batch-size >= 2` for symbolic shape capture, then accepts any batch size
at runtime):

```bash
uv run timmx export coreai resnet18 \
  --pretrained \
  --batch-size 2 \
  --dynamic-batch \
  --output ./artifacts/resnet18_dynamic.aimodel
```

Neural Engine: `--half` converts the model to float16, including its input and output (the Neural
Engine rejects float32 inputs and outputs). Feed it float16 tensors, and request the Neural Engine
when loading, since the default specialization keeps the model on the GPU (in Python:
`SpecializationOptions.from_preferred_compute_unit_kind(ComputeUnitKind.neural_engine())`, which
needs macOS 27; verification requests it the same way):

```bash
uv run timmx export coreai vit_small_patch16_224 \
  --pretrained \
  --half \
  --output ./artifacts/vit_small_fp16.aimodel
```

`--verify-compute-units auto|cpu|gpu|neural-engine` only affects verification, not the saved
asset. `cpu` is CPU-only; the GPU and Neural Engine settings are preferences, not guarantees.
`neural-engine` requires `--half`. `auto` keeps the runtime default for float32 and requests
the Neural Engine for float16 when supported. If the Python package picks its bundled runtime,
set `USE_OS_COREAI=1` **before** Python starts to use the macOS 27+ system runtime:

```bash
USE_OS_COREAI=1 uv run timmx export coreai resnet18 --pretrained --half \
  --verify-compute-units gpu --output ./artifacts/resnet18_gpu_check.aimodel
```

`--image-input --normalize` accepts a single BGRA32 pixel buffer at the model's resolution
instead of a tensor. The model drops alpha, converts to RGB, scales by 1/255 and applies timm's
normalization (or `--mean` / `--std`). Requires an RGB model and batch 1. Verification uses a PIL
image with the same RGB bytes as the PyTorch reference.

```bash
uv run timmx export coreai resnet18 --pretrained --image-input --normalize \
  --output ./artifacts/resnet18_image.aimodel
```

Weight compression via [coreai-opt](https://github.com/apple/coreai-optimization) is independent
of `--half`: choose **one** of `--int8` (per-channel weight quantization) or `--int4` (4-bit
k-means palettes, needs a C++ compiler on first use). Both require a static batch, need no
calibration and leave unsupported layers uncompressed. Neither implies integer compute or a
speedup. Check accuracy on your own images, especially for `--int4`.

```bash
uv run timmx export coreai resnet18 --pretrained --half --int8 \
  --output ./artifacts/resnet18_w8.aimodel
```

> **Note:** always load a `--half` asset with options. On an M1 with macOS 27,
> `AIModel.load(path)` without them fails in the Neural Engine driver, while
> `SpecializationOptions.default()` (GPU) and the Neural Engine preference both work.

> **Note:** `--half` also turns timm's fused attention (SDPA) back on, which the Neural Engine
> needed for transformer speed on macOS 27.0.1 (vit_small 3 ms instead of 30 ms on an M1; on macOS
> 27.2 it stays at GPU speed, about 8 ms, either way). Models whose attention runs over 5-D tensors
> (twins, hiera) keep the unfused form, because Apple's Neural Engine compiler aborted the process
> on 5-D SDPA on macOS 27.0.1. hiera's `--half` export failed verification there (the Neural Engine
> returned wrong outputs, although PyTorch's own float16 run is fine); on macOS 27.2 it passes, at
> GPU speed.

> **Note:** conversion works on macOS and Linux, but the Core AI runtime only executes on Apple
> platforms. On Linux `--verify` therefore only checks that the asset reads back, and cannot
> compare outputs against PyTorch.

### Core ML

```bash
uv run timmx export coreml resnet18 \
  --pretrained \
  --convert-to mlprogram \
  --compute-precision float16 \
  --output ./artifacts/resnet18.mlpackage
```

Models are captured with `torch.export` by default; the exported model has one input named
`input` and one output named `output`. If a model fails to capture, fall back to
`torch.jit.trace`:

```bash
uv run timmx export coreml resnet18 \
  --pretrained \
  --source trace \
  --convert-to mlprogram \
  --compute-precision float16 \
  --output ./artifacts/resnet18_traced.mlpackage
```

Flexible batch size:

```bash
uv run timmx export coreml resnet18 \
  --dynamic-batch \
  --batch-size 2 \
  --batch-upper-bound 8 \
  --output ./artifacts/resnet18_dynamic.mlpackage
```

Weight quantization (post-conversion, applied to model weights):

```bash
# 8-bit linear quantization (mlpackage)
uv run timmx export coreml resnet18 \
  --pretrained \
  --convert-to mlprogram \
  --compute-precision float16 \
  --int8 \
  --output ./artifacts/resnet18_int8.mlpackage

# 4-bit k-means quantization (mlpackage only)
uv run timmx export coreml resnet18 \
  --pretrained \
  --convert-to mlprogram \
  --compute-precision float16 \
  --int4 \
  --output ./artifacts/resnet18_int4.mlpackage

# fp16 weight quantization (neuralnetwork)
uv run timmx export coreml resnet18 \
  --pretrained \
  --convert-to neuralnetwork \
  --half \
  --output ./artifacts/resnet18_half.mlmodel

# 8-bit linear quantization (neuralnetwork)
uv run timmx export coreml resnet18 \
  --pretrained \
  --convert-to neuralnetwork \
  --int8 \
  --output ./artifacts/resnet18_int8.mlmodel
```

> `--int4` palettizes weights with per-tensor k-means and is lossy (cosine similarity around
> `0.98` on ResNet-18). Check the `verify:` line printed after export before shipping it.

#### Image input and Xcode preview

`--image-input` makes the model take an image (a `CVPixelBuffer`, pixels scaled by 1/255) instead
of a float tensor, so Vision requests and the Xcode model preview can feed it directly; it requires
`--normalize` (mean/std stay embedded, so per-channel std is exact) and `--batch-size 1`. Add
`--class-labels` (a text file with one label per line, as many as the model has outputs) to
make it a Core ML classifier: the outputs become `classLabel` and `classLabel_probs`, which is what
the Xcode preview and `VNClassificationObservation` show. Combine with `--softmax` so the
probabilities are real probabilities:

```bash
uv run timmx export coreml resnet18 \
  --pretrained \
  --normalize --softmax \
  --image-input \
  --class-labels ./imagenet_labels.txt \
  --output ./artifacts/resnet18_classifier.mlpackage
```

Grayscale models (`--in-chans 1`) get a grayscale image input. Verification feeds the same 8-bit
pixels to Core ML (as a PIL image) and to PyTorch (scaled to `[0, 1]`).

### LiteRT / TFLite

Supported modes: `fp32`, `fp16` (fp16 weights), `dynamic-int8` (int8 weights, fp32
activations) and `int8` (full integer). Only `int8` needs calibration data.

```bash
uv run timmx export litert resnet18 \
  --mode fp16 \
  --output ./artifacts/resnet18_fp16.tflite
```

Dynamic-range INT8 (no calibration needed):

```bash
uv run timmx export litert resnet18 \
  --mode dynamic-int8 \
  --output ./artifacts/resnet18_dynamic_int8.tflite
```

Full INT8 with calibration data (point to an image directory — timm transforms are applied
automatically). Weights are quantized per-channel by default; pass `--no-per-channel` for
per-tensor:

```bash
uv run timmx export litert resnet18 \
  --mode int8 \
  --calibration-data ./my-images/ \
  --output ./artifacts/resnet18_int8.tflite
```

> `int8` models take and return int8 tensors. Quantize inputs with the `scale` and `zero_point`
> from the interpreter's input details (`round(x / scale) + zero_point`) and dequantize the
> output the same way; `--normalize` keeps that input in `[0, 1]` before quantization.
> LiteRT has no `--dynamic-batch`, but `Interpreter.resize_tensor_input()` works at runtime for
> convolutional models (not for ViT-style models whose reshapes bake in the batch size).

Limit the number of calibration images loaded:

```bash
uv run timmx export litert resnet18 \
  --mode int8 \
  --calibration-data ./my-images/ \
  --calibration-samples 64 \
  --output ./artifacts/resnet18_int8.tflite
```

For fine-tuned models with custom normalization, override calibration preprocessing with `--mean` / `--std`:

```bash
uv run timmx export litert resnet18 \
  --mode int8 \
  --calibration-data ./my-images/ \
  --mean 0.5 0.5 0.5 --std 0.5 0.5 0.5 \
  --output ./artifacts/resnet18_int8.tflite
```

For image-directory calibration, `--in-chans` currently supports only `1` or `3`; grayscale models
average RGB mean/std values down to one channel automatically.

A pre-saved torch tensor `(N, C, H, W)` is also accepted:

```bash
uv run timmx export litert resnet18 \
  --mode int8 \
  --calibration-data ./calibration.pt \
  --calibration-steps 8 \
  --output ./artifacts/resnet18_int8.tflite
```

Use `--random-calibration` to skip providing real data (not recommended for production):

```bash
uv run timmx export litert resnet18 \
  --mode int8 \
  --random-calibration \
  --output ./artifacts/resnet18_int8.tflite
```

NHWC input layout:

```bash
uv run timmx export litert resnet18 \
  --mode fp32 \
  --nhwc-input \
  --output ./artifacts/resnet18_nhwc.tflite
```

### ncnn

Exports via [pnnx](https://github.com/pnnx/pnnx) and writes a deployment-ready ncnn model directory containing `model.ncnn.param`, `model.ncnn.bin`, and `model_ncnn.py`. pnnx intermediate files are removed automatically.

```bash
uv run timmx export ncnn resnet18 \
  --pretrained \
  --output ./artifacts/resnet18_ncnn
```

ncnn models have no batch dimension, so `--batch-size` must stay `1`. Models with
batch-dependent reshapes (ViT-style attention) cannot be converted by pnnx; the export fails
verification instead of writing a silently wrong model.

Export without fp16 weight quantization:

```bash
uv run timmx export ncnn resnet18 \
  --pretrained \
  --no-fp16 \
  --output ./artifacts/resnet18_ncnn_fp32
```

### TensorRT

Requires an NVIDIA GPU with CUDA, TensorRT 11 or newer (`pip install tensorrt`) and the `onnx`
extra. Engines are built as strongly typed networks: `fp16` runs the whole graph in half precision
behind fp32 inputs/outputs, and `int8` inserts explicit Q/DQ quantization (symmetric int8, per-channel
weights) on every conv/linear layer, which needs `pip install torchao`. The engine is run once after
the build and compared with PyTorch. Static int8 suits convolutional networks (ResNet-18 keeps a
cosine similarity of 0.9997 to PyTorch); transformer activations quantize poorly this way
(ViT-Tiny drops to 0.92), so prefer `fp16` for those.

```bash
uv run timmx export tensorrt resnet18 \
  --pretrained \
  --mode fp16 \
  --output ./artifacts/resnet18_fp16.engine
```

INT8 with calibration (image directory or torch tensor):

```bash
uv run timmx export tensorrt resnet18 \
  --pretrained \
  --mode int8 \
  --calibration-data ./my-images/ \
  --output ./artifacts/resnet18_int8.engine
```

Override calibration normalization for fine-tuned models with `--mean` / `--std`:

```bash
uv run timmx export tensorrt resnet18 \
  --pretrained \
  --mode int8 \
  --calibration-data ./my-images/ \
  --mean 0.5 0.5 0.5 --std 0.5 0.5 0.5 \
  --output ./artifacts/resnet18_int8.engine
```

Dynamic batch size:

```bash
uv run timmx export tensorrt resnet18 \
  --pretrained \
  --dynamic-batch \
  --batch-size 4 \
  --batch-min 1 \
  --batch-max 32 \
  --output ./artifacts/resnet18_dynamic.engine
```

### ExecuTorch

Export with XNNPack delegation (default, runs on CPU across all platforms):

```bash
uv run timmx export executorch resnet18 \
  --pretrained \
  --output ./artifacts/resnet18.pte
```

CoreML delegation (macOS — targets Apple Neural Engine / GPU / CPU):

```bash
uv run timmx export executorch resnet18 \
  --pretrained \
  --delegate coreml \
  --output ./artifacts/resnet18_coreml.pte
```

MLX delegation (Apple GPU through the [MLX](https://github.com/ml-explore/mlx) framework, macOS 14+
on Apple silicon; fp32 only, static batch). Slower than the CoreML delegate on the Neural Engine,
but it captures models Core ML cannot (Swin, for one) and keeps fp32 exactness:

```bash
uv run timmx export executorch swin_tiny_patch4_window7_224 \
  --pretrained \
  --delegate mlx \
  --output ./artifacts/swin_tiny_mlx.pte
```

CoreML with explicit fp32 compute precision (default is fp16):

```bash
uv run timmx export executorch resnet18 \
  --pretrained \
  --delegate coreml \
  --compute-precision float32 \
  --output ./artifacts/resnet18_coreml_fp32.pte
```

INT8 quantized with XNNPack:

```bash
uv run timmx export executorch resnet18 \
  --pretrained \
  --mode int8 \
  --calibration-data ./my-images/ \
  --output ./artifacts/resnet18_int8.pte
```

Override calibration normalization for fine-tuned models with `--mean` / `--std`:

```bash
uv run timmx export executorch resnet18 \
  --pretrained \
  --mode int8 \
  --calibration-data ./my-images/ \
  --mean 0.5 0.5 0.5 --std 0.5 0.5 0.5 \
  --output ./artifacts/resnet18_int8.pte
```

Dynamic INT8 (int8 weights, activations quantized on the fly at runtime; no calibration data).
This is the mode to use for transformer models, where static INT8 loses accuracy:

```bash
uv run timmx export executorch vit_tiny_patch16_224 \
  --pretrained \
  --mode dynamic-int8 \
  --output ./artifacts/vit_tiny_dynamic_int8.pte
```

INT8 quantized with CoreML:

```bash
uv run timmx export executorch resnet18 \
  --pretrained \
  --delegate coreml \
  --mode int8 \
  --random-calibration \
  --output ./artifacts/resnet18_coreml_int8.pte
```

Dynamic batch size:

```bash
uv run timmx export executorch resnet18 \
  --pretrained \
  --dynamic-batch \
  --batch-size 2 \
  --batch-upper-bound 16 \
  --output ./artifacts/resnet18_dynamic.pte
```

ExecuTorch plans memory ahead of time, so the runtime accepts batches from `1` up to
`--batch-upper-bound` (default `8`) and rejects larger ones. `--mode dynamic-int8` does not
support `--dynamic-batch`.

### torch.export

```bash
uv run timmx export torch-export resnet18 \
  --pretrained \
  --dynamic-batch \
  --batch-size 2 \
  --output ./artifacts/resnet18.pt2
```

> When using `--dynamic-batch`, set `--batch-size` to at least `2` so PyTorch can capture a symbolic batch dimension.

### TorchScript

```bash
uv run timmx export torchscript resnet18 \
  --pretrained \
  --output ./artifacts/resnet18.pt
```

Export with built-in normalization (model accepts unnormalized `[0, 1]` float input):

```bash
uv run timmx export torchscript resnet18 \
  --pretrained \
  --normalize \
  --output ./artifacts/resnet18_normalized.pt
```

For fine-tuned models with custom normalization, override with `--mean` / `--std`:

```bash
uv run timmx export torchscript resnet18 \
  --pretrained \
  --normalize \
  --mean 0.5 0.5 0.5 --std 0.5 0.5 0.5 \
  --output ./artifacts/resnet18_custom_norm.pt
```

Grayscale TorchScript export behaves the same as ONNX here: `--in-chans` is currently limited to
`1` or `3`, and RGB mean/std values are averaged down to one channel for `--in-chans 1`.

For legacy deployments that need `torch.jit.script`, use Python 3.11–3.13. PyTorch
warns that scripting is unsupported on Python 3.14 and later. Tracing is the default.

```bash
uv run timmx export torchscript resnet18 \
  --pretrained \
  --method script \
  --output ./artifacts/resnet18_scripted.pt
```

## Diagnostics

Run `timmx info <model>` to inspect any model's metadata, or `timmx doctor` to check your installation and see which backends are available:

```bash
timmx doctor
```

This shows the timmx version, Python/torch versions, and a table of backend availability with install hints for any missing dependencies.

## Roadmap

- [x] ONNX
- [x] Core ML
- [x] LiteRT / TFLite
- [x] ncnn
- [x] torch.export
- [x] TensorRT
- [x] TorchScript
- [x] ExecuTorch (XNNPack, CoreML and MLX delegates)
- [x] OpenVINO
- [x] Core AI (via [coreai-torch](https://pypi.org/project/coreai-torch/))
- [ ] TensorFlow (SavedModel / .pb)
- [ ] MNN
- [ ] PaddlePaddle

TensorFlow.js (no release since 2024) and the Edge TPU compiler are no longer planned.

## Development

```bash
uv sync --extra onnx --extra openvino --extra coreml --extra ncnn --extra coreai --extra executorch --extra litert --group dev  # install extras + pytest
uvx ruff format . && uvx tombi format pyproject.toml           # format
uvx ruff check . && uvx tombi lint pyproject.toml              # lint
uv run pytest --ignore=tests/test_litert_backend.py            # test
uv run pytest tests/test_litert_backend.py                     # litert tests run in their own process
uv build                                                       # build
```

A [`justfile`](justfile) wraps the same commands: `just sync`, `just fmt`, `just lint`, `just test`, `just build`, and `just check` for everything CI runs.

## Adding a New Backend

See [CONTRIBUTING.md](CONTRIBUTING.md) for a step-by-step guide on implementing and registering a new export backend.

## AI Disclaimer

This project is developed with the assistance of AI tools. The original export logic comes from various standalone scripts I wrote for exporting fine-tuned timm models to different deployment formats. The process of consolidating these scripts into a unified CLI tool has been aided by AI, with my oversight at every step, reviewing generated code, manually fixing issues during backend porting, and validating that exports produce correct results.
