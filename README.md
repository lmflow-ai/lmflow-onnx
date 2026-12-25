# lmflow-onnx

[![Release](https://img.shields.io/github/v/release/lmflow-ai/lmflow-onnx?style=flat-square&color=14b8a6)](https://github.com/lmflow-ai/lmflow-onnx/releases)
[![CI](https://github.com/lmflow-ai/lmflow-onnx/actions/workflows/ci.yml/badge.svg)](https://github.com/lmflow-ai/lmflow-onnx/actions/workflows/ci.yml)
[![ABI](https://img.shields.io/badge/ABI-Core%20v6%20%C2%B7%20Plugin%20v3-0f172a?style=flat-square)](https://github.com/lmflow-ai/lmflow/blob/main/docs/kernel-plugins.md)
[![License](https://img.shields.io/badge/license-Apache--2.0-blue?style=flat-square)](LICENSE)

Flagship out-of-tree **ONNX Runtime** vision inference plugin and end-to-end benchmark suite for [LMFlow](https://github.com/lmflow-ai/lmflow).

Built strictly against the public **LMFlow CMake SDK** (`find_package(lmflow CONFIG REQUIRED)` + `lmflow_add_plugin()`), **Core ABI v6**, and **Plugin ABI v3** — zero LMFlow internal headers, one compiled plugin binary that runs identically in **both** the native `lmflow` CLI and Python via `lmflow.load_plugin()`.

## What This Repo Demonstrates

1. **Out-of-tree plugin architecture**: 5 production C++ kernels (`OnnxInfer`, `OnnxDetect`, `OnnxDrawBoxes`, `OnnxJsonSink`, `OnnxSegment`) built completely outside the LMFlow source tree against ONNX Runtime C API v1.20+, with shared **Execution Provider** selection (`cpu`, `auto`, `cuda`, `tensorrt`, `coreml`, `dml`, `rocm`, `openvino`, `dnnl`, `xnnpack`, or comma-separated fallback lists such as `"cuda,cpu"`) and support for arbitrary multi-I/O pure-tensor ONNX models, **SSD-MobileNetV1**, **YOLOv8/v11**, **YOLOv5/YOLOX**, grid-score detectors, and FP32/FP16 dense segmentation, semantic argmax, and alpha matting models (**U2Net**, **MODNet**, **ISNet**, **BiRefNet**, **DeepLabV3**, **SegFormer**).
2. **Same-YAML Python prototype → Native CLI deployment (zero YAML edits)**:
   - Prototype alerting/business logic in Python with `@lmflow.kernel` + zero-copy NumPy frames (`packet.as_mat().as_numpy()`) while running C++ `OnnxDetect` via `lmflow.load_plugin()`.
   - Deploy the exact same `pipelines/vision_detect.yaml` natively in `lmflow run` by overriding only `high_sink_kernel=OnnxJsonSink high_sink_executor=post` — zero Python runtime in production.
3. **Resilient real-time pipeline features**:
   - **Lossless cooperative backpressure** (`input_queues: { packets: ${queue_capacity} }`) — zero silent drops under load.
   - **Per-frame fault isolation** (`on_error: skip`) — corrupt/dropout frames are isolated and counted without crashing or stalling downstream nodes.
   - **Zero-copy conditional routing** (`type: route`) — routes frames into `high_conf` (`>= 0.70`), `review` (`>= 0.35`), and `low_conf` (`< 0.35`) with **0 bytes copied** (verified `CoW 0 copies / 0B` in `--diag-dot`).
4. **Closed-loop bottleneck diagnosis & reproducible benchmark**:
   - Diagnose bottlenecks with `lmflow run --trace --diag-dot`, tune concurrency/queues via CLI parameters without touching YAML, and compare head-to-head against isolated Python baselines (sequential and hand-rolled multi-threaded).

## Pipeline Architecture

```mermaid
flowchart LR
  source["source<br/>ImageSequenceRead / VideoFileRead+VideoDecode<br/>@io (2t)"]
  preprocess["preprocess<br/>ResizeKernel<br/>@io (2t) · queue=N"]
  detector["detector<br/>OnnxDetect (ORT)<br/>@infer (Mt, max_in_flight=K)<br/>queue=N · on_error=skip"]
  router{"confidence_router<br/>__lmflow.route (Rust)<br/>zero-copy CoW=0B"}
  draw["draw_boxes<br/>OnnxDrawBoxes<br/>@post (1t)"]
  high["high_sink<br/>PyAlertSink (@host) OR<br/>OnnxJsonSink (@post)"]
  review["review_sink<br/>OnnxJsonSink<br/>@post (1t)"]
  low["low_sink<br/>SinkKernel<br/>@post (1t)"]

  source -->|raw_frame| preprocess
  preprocess -->|resized| detector
  detector -->|detections| router
  router -->|"confidence >= 0.70"| draw
  draw -->|annotated| high
  router -->|"confidence >= 0.35"| review
  router -->|default| low
```

## Quick Start

### Option 1 — Install prebuilt plugin (recommended, LMFlow v0.8.0+)

Prebuilt relocatable Plugin ABI v3 bundles (SHA-256 verified) are published on [GitHub Releases](https://github.com/lmflow-ai/lmflow-onnx/releases) for **4 desktop & edge platforms**:

| Target | Artifact | Format |
| --- | --- | --- |
| `linux-x86_64` | `lmflow-onnx-<tag>-linux-x86_64.tar.gz` | Shared plugin (`liblmflow_onnx.so`) |
| `linux-aarch64` | `lmflow-onnx-<tag>-linux-aarch64.tar.gz` | Shared plugin (`liblmflow_onnx.so`) |
| `macos-arm64` | `lmflow-onnx-<tag>-macos-arm64.tar.gz` | Shared plugin (`liblmflow_onnx.dylib`) |
| `windows-x86_64` | `lmflow-onnx-<tag>-windows-x86_64.zip` | Shared plugin (`lmflow_onnx.dll`) |

```bash
lmflow plugin install lmflow-onnx
lmflow kernels --json --contracts | grep OnnxDetect
```

### Option 2 — Build from source

#### 1. Prerequisites

- **LMFlow `v0.5.1+` native SDK** (prebuilt archive from [LMFlow Releases](https://github.com/lmflow-ai/lmflow/releases), or built with `LMFLOW_BUILD_CLI=ON`, exporting `lmflow::plugin`, `lmflow_add_plugin()`, and `lmflow::cli`).
- **ONNX Runtime C/C++ SDK** (tested with v1.20.1, [GitHub Releases](https://github.com/microsoft/onnxruntime/releases/tag/v1.20.1)).
- CMake >= 3.18, Ninja (or Make), C++17 compiler.
- Optional for asset generation / Python prototype / benchmark: Python 3.8+, `numpy`, `pillow`.

#### 2. Build & Test the Out-of-Tree Plugin

```bash
cmake -S . -B build -G Ninja \
  -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_PREFIX_PATH=/path/to/lmflow-sdk \
  -DONNXRUNTIME_ROOT=/path/to/onnxruntime-linux-x64-1.20.1

cmake --build build --parallel
ctest --test-dir build --output-on-failure
```

#### 3. Inspect Static Kernel Contracts

```bash
LMFLOW_KERNEL_PATH=$PWD/build /path/to/lmflow-sdk/bin/lmflow kernels --json --contracts
```

Expected contract entries for the plugin:
- `OnnxInfer`: dynamic N-input / M-output pure-tensor runner (`status: dynamic`, `inputs_dynamic: true`, `outputs_dynamic: true`, all 9 LMFlow dtypes + `BOOL`, ranks 1..8, zero-copy contiguous CPU/`LMFlowGpuBuffer` wrapping)
- `OnnxDetect`: `inputs: { image: any }` (`Buffer` RGB/RGBA `uint8`/`f32` or `LMFlowGpuBuffer`), `outputs: { detections: any }` (`status: declared`)
- `OnnxDrawBoxes`: `inputs: { image: Buffer }`, `outputs: { annotated: Buffer }` (`status: declared`)
- `OnnxJsonSink`: `inputs: { input: any }` (`Buffer` or `LMFlowGpuBuffer`), `outputs: {}` (`status: declared`)
- `OnnxSegment`: `inputs: { image: Buffer }` (HWC `U8` RGB/RGBA or pre-normalized `F32`/`F16` tensor), `outputs: { mask: Buffer }` (`status: declared`)

#### 4. Generate Self-Contained Demo Assets & Run End-to-End

```bash
python3 scripts/generate_demo_assets.py \
  --out-dir build/demo_assets \
  --frames 60 --width 320 --height 240 --inject-corrupt 2

LMFLOW_KERNEL_PATH=$PWD/build /path/to/lmflow-sdk/bin/lmflow run pipelines/vision_detect.yaml \
  --json \
  --trace build/demo_out/pipeline.trace.json \
  --diag-dot build/demo_out/pipeline.diag.dot \
  -- \
  frames_pattern="build/demo_assets/frames/frame_%04d.png" \
  frame_count=60 \
  model_path="$PWD/build/demo_assets/tiny_vision_detector.onnx" \
  output_dir="$PWD/build/demo_out"
```

Open `build/demo_out/pipeline.trace.json` in [Perfetto UI](https://ui.perfetto.dev) or `chrome://tracing`, or render `build/demo_out/pipeline.diag.dot` with Graphviz (`dot -Tsvg pipeline.diag.dot -o pipeline.svg`).

## Python Prototype → Native CLI (Zero YAML Edits)

`python/run_prototype.py` loads the exact same `build/liblmflow_onnx.{so,dylib,dll}` via `lmflow.load_plugin()`, registers a Python `@lmflow.kernel` (`PyAlertSink`) that inspects annotated RGB frames as **zero-copy NumPy arrays**, runs `pipelines/vision_detect.yaml`, and then runs the **exact same YAML** natively via `lmflow run` and verifies identical alert output:

```bash
python3 python/run_prototype.py \
  --plugin build/liblmflow_onnx.so \
  --cli /path/to/lmflow-sdk/bin/lmflow \
  --yaml pipelines/vision_detect.yaml \
  --model build/demo_assets/tiny_vision_detector.onnx \
  --frames-pattern "build/demo_assets/frames/frame_%04d.png" \
  --frame-count 30
```

Sample verified output:

```text
[Python prototype]  high_conf=10 frames, zero-copy NumPy frames=10, wall=107.0 ms
[Native lmflow CLI] high_conf=10 frames, wall=63.5 ms
[PARITY OK] Identical 10 high_conf alerts between Python prototype and native CLI (0 YAML edits).
```

## Closed-Loop Bottleneck Diagnosis & Benchmark

`benchmarks/run_benchmark.py` compares **four configurations** on the exact same model and PNG frame sequence, each in a clean isolated subprocess so Peak RSS (`ru_maxrss`) and steady-state wall time are measured fairly:

1. `python_seq`: Pure-Python single-threaded loop (Pillow + NumPy + ONNX Runtime)
2. `python_threaded`: Hand-rolled Python multi-threaded worker pool (`ThreadPoolExecutor` + bounded `queue.Queue`)
3. `lmflow_untuned`: Native `lmflow` CLI, `infer_threads=1 infer_concurrency=1 queue_capacity=2`
4. `lmflow_tuned`: Native `lmflow` CLI, **same YAML (0 edits)**, `infer_threads=4 infer_concurrency=4 queue_capacity=16`

### Measured Results — Real 28.1 MB COCO Detector (`ssd_mobilenet_v1_12.onnx`, 60 frames @ 300×300)

Measured on Linux x86_64 (CPUExecutionProvider, ORT v1.20.1, official [ONNX Model Zoo `ssd_mobilenet_v1_12.onnx`](https://github.com/onnx/models/tree/main/validated/vision/object_detection_segmentation/ssd-mobilenetv1), 1 injected corrupt frame skipped cleanly):

| Configuration | Steady Wall (ms) | Steady FPS | E2E Wall (ms) | Stage p50 / p95 (ms) | Peak RSS (MiB) | Skipped | Backpressure Blocks |
|---|---:|---:|---:|---:|---:|---:|---:|
| `python_seq` | 1767.1 | **33.4** | 4281.6 | 29.63 / 30.59 | 156.1 | 1 | n/a |
| `python_threaded` (4 workers) | 587.0 | **100.5** | 3123.0 | 38.02 / 49.66 | 224.5 | 1 | n/a |
| `lmflow_untuned` (`1t, q=2`) | 1770.0 | **33.3** | 4337.6 | 28.86 / 32.41 | **129.2** | 1 | **109 (3079.6 ms)** |
| `lmflow_tuned` (`4t, q=16`, 0 YAML edits) | **546.8** | **107.9** | **3106.7** | **32.20 / 43.27** | **206.5** | 1 | **37 (455.4 ms)** |

**Diagnosis loop takeaway:**
- `--json` + `--diag-dot` on `lmflow_untuned` immediately flags `detector` as `HOT #1` (`avg 29.3 ms`) and reports **109 backpressure block events (3079.6 ms blocked)** on `detector.resized`, with `0` dropped frames and `0B` router CoW overhead.
- Overriding `infer_threads=4 infer_concurrency=4 queue_capacity=16` on the CLI (**0 YAML edits**) slashes backpressure time by **85.2%** (3079.6 ms → 455.4 ms), speeds up steady throughput by **3.24×** (33.3 → **107.9 FPS**), and beats hand-rolled multi-threaded Python on throughput (**+7.4%**), p50/p95 stage latency (**-15% / -13%**), and Peak RSS (**206.5 vs 224.5 MiB**) with zero Python runtime.

### Measured Results — Built-in Edge CNN (`tiny_vision_detector.onnx`, 3 KB, 120 frames @ 160×160, 3 corrupt frames)

| Configuration | Steady Wall (ms) | Steady FPS | E2E Wall (ms) | Stage p50 / p95 (ms) | Peak RSS (MiB) | Skipped | Backpressure Blocks |
|---|---:|---:|---:|---:|---:|---:|---:|
| `python_seq` | 232.2 | **503.8** | 247.0 | 1.85 / 2.41 | 54.4 | 3 | n/a |
| `python_threaded` (4 workers) | 90.4 | **1294.0** | 102.2 | 2.51 / 4.01 | 61.3 | 3 | n/a |
| `lmflow_untuned` (`1t, q=2`) | 119.4 | **979.9** | 143.1 | **0.13 / 0.20** | **34.4** | 3 | 0 (0.0 ms) |
| `lmflow_tuned` (`4t, q=16`) | 137.8 | **849.1** | 165.5 | **0.18 / 0.27** | **34.9** | 3 | 0 (0.0 ms) |

**Why profiling matters (honest finding):**
- On the 3 KB CNN, inference takes only **0.13 ms/frame** while single-source PNG decoding (`ImageSequenceRead`) takes **0.95 ms/frame**. `--diag-dot` explicitly reports `slowest_node=source` and `0` backpressure blocks — proving that adding inference threads cannot speed up a source-decode-bound graph, while LMFlow still delivers **1.76× lower Peak RSS** (34.4 MiB vs 61.3 MiB) and **1.94× higher throughput** than sequential Python.

### Reproduce the Benchmark Yourself

```bash
python3 scripts/generate_demo_assets.py --out-dir build/bench_assets --frames 120 --width 320 --height 240 --inject-corrupt 3

python3 benchmarks/run_benchmark.py \
  --cli /path/to/lmflow-sdk/bin/lmflow \
  --plugin-dir build \
  --yaml pipelines/vision_detect.yaml \
  --model /path/to/ssd_mobilenet_v1_12.onnx \
  --frames-pattern "build/bench_assets/frames/frame_%04d.png" \
  --frame-count 60 --input-width 300 --input-height 300 --tuned-concurrency 4 \
  --ort-root /path/to/onnxruntime-linux-x64-1.20.1 \
  --out-dir build/bench_ssd
```

## Video Pipelines (FFmpeg)

When LMFlow is built with `LMFLOW_BUILD_FFMPEG_PLUGINS=ON` (or using the `-ffmpeg` SDK archive), run `pipelines/video_ffmpeg.yaml` directly on MP4/MKV files (`VideoFileRead` → `VideoDecode`) without changing any inference, routing, or sink nodes:

```bash
LMFLOW_KERNEL_PATH=$PWD/build /path/to/lmflow-sdk/bin/lmflow run pipelines/video_ffmpeg.yaml \
  --trace build/video_out/video.trace.json \
  --diag-dot build/video_out/video.diag.dot \
  -- \
  video_path=/path/to/sample.mp4 \
  model_path=/path/to/ssd_mobilenet_v1_12.onnx \
  output_dir=$PWD/build/video_out
```

## Kernel Reference

All three inference kernels (`OnnxInfer`, `OnnxDetect`, `OnnxSegment`) share the same Execution Provider options:
- `provider` (default `"cpu"`): `"cpu"`, `"auto"` (auto-selects highest-priority available EP with CPU fallback), `"cuda"`, `"tensorrt"`, `"coreml"`, `"dml"`, `"rocm"`, `"openvino"`, `"dnnl"`, `"xnnpack"`, `"qnn"`, or a comma-separated fallback list such as `"tensorrt,cuda,cpu"`.
- `device_id` (default `0`), `intra_op_threads` (default `1`), `inter_op_threads` (default `1`), `graph_opt_level` (`"disable"` / `"basic"` / `"extended"` / `"all"`), `provider_options` (JSON key-value map forwarded to ORT).

| Kernel | Inputs | Outputs | Key Options |
|---|---|---|---|
| `OnnxInfer` | *N* dynamic tensor ports (`Buffer` or `lmflow.gpu.Buffer`, ranks 1..8, all 9 LMFlow dtypes + `BOOL`) | *M* dynamic `Buffer` tensor ports (selected model outputs + `inference_ms`, `execution_provider`, `onnx_output_name`) | `model_path` (required), `provider`, `device_id`, `provider_options`, `input_names` / `output_names`, `input_map` / `output_map`, `auto_batch` (false), `forward_metadata` (true) |
| `OnnxDetect` | `image: any` (`Buffer` RGB/RGBA `uint8`/`f32` `Mat` or `lmflow.gpu.Buffer`) | `detections: any` (zero-copy pass-through + metadata: `confidence`, `num_detections`, `category`, `execution_provider`, `detections_json`) | `model_path` (required), `provider`, `output_format` (`auto` / `ssd_mobilenet` / `yolov8` / `yolov5` / `grid_scores`), `conf_threshold` (0.25), `iou_threshold` (0.45), `scale` (`1/255`), `mean` / `std`, `swap_rb` (false), `input_width` / `input_height`, `max_detections` (50), `labels_path`, `fail_on_corrupt_frame` (false) |
| `OnnxDrawBoxes` | `image: Buffer` | `annotated: Buffer` | `thickness` (2), `color_r` (32), `color_g` (220), `color_b` (96) |
| `OnnxJsonSink` | `input: any` (`Buffer` or `lmflow.gpu.Buffer`) | *(sink)* | `output_path`, `branch` (`"default"`) |
| `OnnxSegment` | `image: Buffer` (HWC `U8` RGB/RGBA or pre-normalized `F32`/`F16` 3D/4D tensor) | `mask: Buffer` (2D `[H, W]` `U8`/`F32` probability mask or `U8`/`I32` argmax class-ID map) | `model_path` (required), `provider`, `output_mode` (`probability` / `argmax`), `output_dtype` (`u8` / `f32` / `i32`), `output_layout` (`auto` / `nchw` / `nhwc`), `output_name` / `output_index` (0), `foreground_class` (0), `activation` (`none` / `sigmoid` / `softmax`), `max_normalize` (false), `normalize_minmax` (false), `mean` / `std`, `scale` (`1/255`), `swap_rb` (false), `resize_to_input` (true), `fail_on_corrupt_frame` (false) |

## Human Silhouette & Alpha Matting Pipelines (Cross-Plugin)

`pipelines/human_silhouette.yaml` and `pipelines/human_cutout.yaml` compose two independent Plugin ABI v3 libraries with zero Python inference/imaging code:

- **`lmflow-onnx`**: `OnnxSegment` runs ONNX Runtime segmentation/matting (`u2net_human_seg.onnx`, `modnet.onnx`, `isnet`, `birefnet`, etc.).
- **`plugins/lmflow-image`** (from the main LMFlow repository): `GuidedFilter` (3×3 RGB covariance edge refinement) → `GaussianBlur` (separable alpha feathering) → `AlphaCompose` (solid RGBA silhouette or transparent foreground cutout).

Run directly via the native `lmflow` CLI (or via the thin `python/run_silhouette.py` orchestrator):

```bash
LMFLOW_KERNEL_PATH=$PWD/build:/path/to/build-lmflow-image \
  lmflow run pipelines/human_silhouette.yaml -- \
    input_path=portrait.jpg output_path=silhouette.png \
    model_path=u2net_human_seg.onnx \
    max_normalize=true normalize_minmax=true \
    mean_r=0.485 mean_g=0.456 mean_b=0.406 \
    std_r=0.229 std_g=0.224 std_b=0.225 \
    guided_radius=8 guided_eps=0.001 guided_subsample=1 \
    feather_sigma=1.5 fill_r=0 fill_g=0 fill_b=0 infer_threads=4
```

Or via the thin Python orchestrator (uses `lmflow.load_plugin()` + `lmflow.Graph.from_yaml()`, or `--cli`):

```bash
python3 python/run_silhouette.py \
  --plugin-dir build --plugin-dir /path/to/build-lmflow-image \
  --input portrait.jpg --output silhouette.png \
  --model u2net_human_seg.onnx --preset u2net
```

## License

Apache-2.0 — see [LICENSE](LICENSE).
