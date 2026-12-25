"""Generate deterministic ONNX opset-17 CNN detector and synthetic vision frames.

Uses only Python stdlib + NumPy + Pillow (no PyTorch or onnx pip package required).
Produces:
  1. <out_dir>/tiny_vision_detector.onnx:
       Real Conv(3->6, 5x5, stride=4) -> Relu -> MaxPool(4x4) -> Conv(6->3, 3x3) -> Sigmoid
       Input:  images [1, 3, 160, 160] float32 (RGB in [0, 1])
       Output: scores [1, 3, 10, 10]   float32 (class probability map: 0=person, 1=vehicle, 2=warning)
  2. <out_dir>/frames/frame_0000.png .. frame_NNNN.png:
       640x480 RGB sequence exercising all three confidence_router branches:
         - High-confidence red target ("person", score >= 0.85 -> high_conf)
         - Medium-confidence blue target ("vehicle", score ~ 0.50 -> review)
         - Background scene (score < 0.15 -> low_conf)
         - Optional corrupt all-zero frames (for testing on_error: skip)
"""

from __future__ import annotations

import argparse
import pathlib
import struct
import numpy as np
from PIL import Image


# --- Minimal ONNX protobuf wire-format encoder (proto3 / onnx.proto3) ---

def _varint(val: int) -> bytes:
    if val < 0:
        val &= (1 << 64) - 1
    out = bytearray()
    while True:
        b = val & 0x7F
        val >>= 7
        if val:
            out.append(b | 0x80)
        else:
            out.append(b)
            break
    return bytes(out)


def _tag(field_num: int, wire_type: int) -> bytes:
    return _varint((field_num << 3) | wire_type)


def _field_varint(field_num: int, val: int) -> bytes:
    return _tag(field_num, 0) + _varint(val)


def _field_bytes(field_num: int, data: bytes) -> bytes:
    return _tag(field_num, 2) + _varint(len(data)) + data


def _field_str(field_num: int, text: str) -> bytes:
    return _field_bytes(field_num, text.encode("utf-8"))


def _attr_int(name: str, value: int) -> bytes:
    # AttributeProto: 1=name, 3=i (int64), 20=type (INT=2)
    return _field_str(1, name) + _field_varint(3, value) + _field_varint(20, 2)


def _attr_ints(name: str, values: list[int]) -> bytes:
    # AttributeProto: 1=name, 8=ints (repeated int64), 20=type (INTS=7)
    parts = [_field_str(1, name)]
    for v in values:
        parts.append(_field_varint(8, v))
    parts.append(_field_varint(20, 7))
    return b"".join(parts)


def _node(op_type: str, inputs: list[str], outputs: list[str], name: str,
          attrs: list[bytes] | None = None) -> bytes:
    parts = []
    for i in inputs:
        parts.append(_field_str(1, i))
    for o in outputs:
        parts.append(_field_str(2, o))
    parts.append(_field_str(3, name))
    parts.append(_field_str(4, op_type))
    for a in attrs or []:
        parts.append(_field_bytes(5, a))
    return b"".join(parts)


def _tensor_raw(name: str, arr: np.ndarray, elem_type: int) -> bytes:
    arr = np.ascontiguousarray(arr)
    parts = []
    for d in arr.shape:
        parts.append(_field_varint(1, int(d)))
    parts.append(_field_varint(2, elem_type))
    parts.append(_field_str(8, name))
    parts.append(_field_bytes(9, arr.tobytes()))
    return b"".join(parts)


def _tensor_f32(name: str, arr: np.ndarray) -> bytes:
    return _tensor_raw(name, np.asarray(arr, dtype="<f4"), 1)  # FLOAT = 1


def _tensor_i64(name: str, arr: np.ndarray) -> bytes:
    return _tensor_raw(name, np.asarray(arr, dtype="<i8"), 7)  # INT64 = 7


def _value_info(name: str, elem_type: int, shape: list[int | str]) -> bytes:
    dim_parts = []
    for d in shape:
        if isinstance(d, str):
            dim_parts.append(_field_bytes(1, _field_str(2, d)))  # dim_param
        else:
            dim_parts.append(_field_bytes(1, _field_varint(1, int(d))))  # dim_value
    tensor_type = _field_varint(1, elem_type) + _field_bytes(2, b"".join(dim_parts))
    type_proto = _field_bytes(1, tensor_type)
    return _field_str(1, name) + _field_bytes(2, type_proto)


def _value_info_f32(name: str, shape: list[int | str]) -> bytes:
    return _value_info(name, 1, shape)


def _wrap_model(graph: bytes, opset_version: int = 17) -> bytes:
    opset = _field_str(1, "") + _field_varint(2, opset_version)
    return (
        _field_varint(1, 8)  # ir_version = 8
        + _field_str(2, "lmflow-onnx")
        + _field_bytes(7, graph)
        + _field_bytes(8, opset)
    )


def build_tiny_cnn_detector(output_path: pathlib.Path) -> None:
    """Build a real 2-stage Conv2D+ReLU+MaxPool+Conv2D+Sigmoid ONNX opset-17 detector."""
    # Conv1: [6, 3, 5, 5], stride 4, pad 2 -> [1, 6, 40, 40]
    # Channels 0..2 detect red/blue/amber target signatures while suppressing grey/white/green.
    # Channels 3..5 add spatial edge/contrast selectivity.
    w1 = np.zeros((6, 3, 5, 5), dtype=np.float32)
    b1 = np.zeros((6,), dtype=np.float32)
    scale = 1.0 / 25.0

    # Ch0: bright red-dominant ("person")
    w1[0, 0, :, :] = +2.6 * scale
    w1[0, 1, :, :] = -1.6 * scale
    w1[0, 2, :, :] = -1.6 * scale
    b1[0] = -0.35

    # Ch1: blue-dominant ("vehicle")
    w1[1, 0, :, :] = -1.3 * scale
    w1[1, 1, :, :] = -0.6 * scale
    w1[1, 2, :, :] = +2.2 * scale
    b1[1] = -0.25

    # Ch2: amber/yellow-dominant ("warning")
    w1[2, 0, :, :] = +1.5 * scale
    w1[2, 1, :, :] = +1.3 * scale
    w1[2, 2, :, :] = -2.2 * scale
    b1[2] = -0.40

    # Ch3..5: subtle luminance context channels
    w1[3, 0, 1:4, 1:4] = +0.5 / 9.0
    w1[4, 2, 1:4, 1:4] = +0.5 / 9.0
    w1[5, 1, 1:4, 1:4] = +0.5 / 9.0
    b1[3:] = -0.30

    # Conv2: [3, 6, 3, 3], stride 1, pad 1 -> [1, 3, 10, 10]
    # Aggregates 3x3 neighborhood response into calibrated class logits before Sigmoid.
    w2 = np.zeros((3, 6, 3, 3), dtype=np.float32)
    b2 = np.array([-2.6, -2.6, -2.6], dtype=np.float32)

    center = np.array([[0.15, 0.25, 0.15],
                       [0.25, 0.60, 0.25],
                       [0.15, 0.25, 0.15]], dtype=np.float32)
    w2[0, 0] = 3.2 * center
    w2[0, 3] = 0.8 * center
    w2[1, 1] = 1.65 * center
    w2[1, 4] = 0.6 * center
    w2[2, 2] = 3.0 * center
    w2[2, 5] = 0.6 * center

    nodes = [
        _node("Conv", ["images", "w1", "b1"], ["c1"], "conv1", [
            _attr_ints("kernel_shape", [5, 5]),
            _attr_ints("strides", [4, 4]),
            _attr_ints("pads", [2, 2, 2, 2]),
        ]),
        _node("Relu", ["c1"], ["r1"], "relu1"),
        _node("MaxPool", ["r1"], ["p1"], "pool1", [
            _attr_ints("kernel_shape", [4, 4]),
            _attr_ints("strides", [4, 4]),
        ]),
        _node("Conv", ["p1", "w2", "b2"], ["logits"], "conv2", [
            _attr_ints("kernel_shape", [3, 3]),
            _attr_ints("strides", [1, 1]),
            _attr_ints("pads", [1, 1, 1, 1]),
        ]),
        _node("Sigmoid", ["logits"], ["scores"], "sigmoid"),
    ]

    inits = [
        _tensor_f32("w1", w1),
        _tensor_f32("b1", b1),
        _tensor_f32("w2", w2),
        _tensor_f32("b2", b2),
    ]

    graph = b"".join(
        [_field_bytes(1, n) for n in nodes]
        + [_field_str(2, "tiny_vision_detector")]
        + [_field_bytes(5, t) for t in inits]
        + [_field_bytes(11, _value_info_f32("images", [1, 3, 160, 160]))]
        + [_field_bytes(12, _value_info_f32("scores", [1, 3, 10, 10]))]
    )
    opset = _field_str(1, "") + _field_varint(2, 17)
    model = (
        _field_varint(1, 8)  # ir_version = 8
        + _field_str(2, "lmflow-onnx")
        + _field_bytes(7, graph)
        + _field_bytes(8, opset)
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_bytes(model)


def build_tiny_matting_net(output_path: pathlib.Path) -> None:
    """Build a deterministic ONNX opset-17 Conv2D+Sigmoid foreground matting network.

    Input:  image [1, 3, 64, 64] float32 (RGB in [0, 1])
    Output: alpha [1, 1, 64, 64] float32 (foreground probability in (0, 1))
    Separates warm foreground subjects (high R/G, low B) from cool dark backgrounds.
    """
    w = np.zeros((1, 3, 3, 3), dtype=np.float32)
    scale = 1.0 / 9.0
    w[0, 0, :, :] = +12.0 * scale
    w[0, 1, :, :] = +4.0 * scale
    w[0, 2, :, :] = -12.0 * scale
    b = np.array([-1.6], dtype=np.float32)

    nodes = [
        _node("Conv", ["image", "w", "b"], ["logits"], "conv1", [
            _attr_ints("kernel_shape", [3, 3]),
            _attr_ints("strides", [1, 1]),
            _attr_ints("pads", [1, 1, 1, 1]),
        ]),
        _node("Sigmoid", ["logits"], ["alpha"], "sigmoid1"),
    ]
    inits = [
        _tensor_f32("w", w),
        _tensor_f32("b", b),
    ]
    graph = b"".join(
        [_field_bytes(1, n) for n in nodes]
        + [_field_str(2, "tiny_matting_net")]
        + [_field_bytes(5, t) for t in inits]
        + [_field_bytes(11, _value_info_f32("image", [1, 3, 64, 64]))]
        + [_field_bytes(12, _value_info_f32("alpha", [1, 1, 64, 64]))]
    )
    opset = _field_str(1, "") + _field_varint(2, 17)
    model = (
        _field_varint(1, 8)
        + _field_str(2, "lmflow-onnx")
        + _field_bytes(7, graph)
        + _field_bytes(8, opset)
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_bytes(model)


def build_tiny_multi_io_net(output_path: pathlib.Path) -> None:
    """Build a dynamic-batch 2-input / 2-output opset-17 ONNX model for OnnxInfer.

    Inputs:
      a: float32[batch, 4]
      b: float32[batch, 4]
    Outputs:
      sum:         float32[batch, 4] = a + b
      scaled_diff: float32[batch, 4] = 2.0 * (a - b)
    """
    scale_two = np.array([2.0], dtype=np.float32)
    nodes = [
        _node("Add", ["a", "b"], ["sum"], "add_ab"),
        _node("Sub", ["a", "b"], ["raw_diff"], "sub_ab"),
        _node("Mul", ["raw_diff", "scale_two"], ["scaled_diff"], "mul_diff"),
    ]
    inits = [_tensor_f32("scale_two", scale_two)]
    graph = b"".join(
        [_field_bytes(1, n) for n in nodes]
        + [_field_str(2, "tiny_multi_io")]
        + [_field_bytes(5, t) for t in inits]
        + [_field_bytes(11, _value_info_f32("a", ["batch", 4]))]
        + [_field_bytes(11, _value_info_f32("b", ["batch", 4]))]
        + [_field_bytes(12, _value_info_f32("sum", ["batch", 4]))]
        + [_field_bytes(12, _value_info_f32("scaled_diff", ["batch", 4]))]
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_bytes(_wrap_model(graph))


def build_tiny_i64_bool_net(output_path: pathlib.Path) -> None:
    """Build a 2-input / 2-output INT64 + BOOL opset-17 ONNX model for OnnxInfer.

    Inputs:
      tokens: int64[2, 3]
      mask:   bool[2, 3]
    Outputs:
      masked_tokens: int64[2, 3] = tokens * int64(mask)
      is_positive:   bool[2, 3]  = masked_tokens > 0
    """
    zero = np.array([0], dtype=np.int64)
    nodes = [
        _node("Cast", ["mask"], ["mask_i64"], "cast_mask", [_attr_int("to", 7)]),
        _node("Mul", ["tokens", "mask_i64"], ["masked_tokens"], "mul_mask"),
        _node("Greater", ["masked_tokens", "zero"], ["is_positive"], "gt_zero"),
    ]
    inits = [_tensor_i64("zero", zero)]
    graph = b"".join(
        [_field_bytes(1, n) for n in nodes]
        + [_field_str(2, "tiny_i64_bool")]
        + [_field_bytes(5, t) for t in inits]
        + [_field_bytes(11, _value_info("tokens", 7, [2, 3]))]
        + [_field_bytes(11, _value_info("mask", 9, [2, 3]))]
        + [_field_bytes(12, _value_info("masked_tokens", 7, [2, 3]))]
        + [_field_bytes(12, _value_info("is_positive", 9, [2, 3]))]
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_bytes(_wrap_model(graph))


def build_tiny_fp16_seg_net(output_path: pathlib.Path) -> None:
    """Build an FP16-I/O foreground matting opset-17 ONNX model.

    Input:  image float16[1, 3, 16, 16]
    Output: alpha float16[1, 1, 16, 16]
    Uses Cast(f16->f32) -> Conv -> Sigmoid -> Cast(f32->f16) so CPU EP runs on every arch.
    """
    w = np.zeros((1, 3, 3, 3), dtype=np.float32)
    scale = 1.0 / 9.0
    w[0, 0, :, :] = +12.0 * scale
    w[0, 1, :, :] = +4.0 * scale
    w[0, 2, :, :] = -12.0 * scale
    b = np.array([-1.6], dtype=np.float32)

    nodes = [
        _node("Cast", ["image"], ["image_f32"], "cast_in", [_attr_int("to", 1)]),
        _node("Conv", ["image_f32", "w", "b"], ["logits"], "conv1", [
            _attr_ints("kernel_shape", [3, 3]),
            _attr_ints("strides", [1, 1]),
            _attr_ints("pads", [1, 1, 1, 1]),
        ]),
        _node("Sigmoid", ["logits"], ["alpha_f32"], "sigmoid1"),
        _node("Cast", ["alpha_f32"], ["alpha"], "cast_out", [_attr_int("to", 10)]),
    ]
    inits = [_tensor_f32("w", w), _tensor_f32("b", b)]
    graph = b"".join(
        [_field_bytes(1, n) for n in nodes]
        + [_field_str(2, "tiny_fp16_seg")]
        + [_field_bytes(5, t) for t in inits]
        + [_field_bytes(11, _value_info("image", 10, [1, 3, 16, 16]))]
        + [_field_bytes(12, _value_info("alpha", 10, [1, 1, 16, 16]))]
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_bytes(_wrap_model(graph))


def build_tiny_multiclass_seg_net(output_path: pathlib.Path) -> None:
    """Build a 3-class semantic segmentation opset-17 ONNX model for argmax mode.

    Input:  image  float32[1, 3, 16, 16]
    Output: logits float32[1, 3, 16, 16]
      class 0 = dark/neutral background
      class 1 = red-dominant object
      class 2 = blue-dominant object
    """
    w = np.zeros((3, 3, 1, 1), dtype=np.float32)
    w[0, :, 0, 0] = [-0.8, -0.8, -0.8]
    w[1, :, 0, 0] = [+2.5, -1.2, -1.2]
    w[2, :, 0, 0] = [-1.2, -1.2, +2.5]
    b = np.array([0.4, -0.3, -0.3], dtype=np.float32)

    nodes = [
        _node("Conv", ["image", "w", "b"], ["logits"], "conv_cls", [
            _attr_ints("kernel_shape", [1, 1]),
            _attr_ints("strides", [1, 1]),
            _attr_ints("pads", [0, 0, 0, 0]),
        ]),
    ]
    inits = [_tensor_f32("w", w), _tensor_f32("b", b)]
    graph = b"".join(
        [_field_bytes(1, n) for n in nodes]
        + [_field_str(2, "tiny_multiclass_seg")]
        + [_field_bytes(5, t) for t in inits]
        + [_field_bytes(11, _value_info_f32("image", [1, 3, 16, 16]))]
        + [_field_bytes(12, _value_info_f32("logits", [1, 3, 16, 16]))]
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_bytes(_wrap_model(graph))


def build_tiny_yolov5_head(output_path: pathlib.Path) -> None:
    """Build a deterministic YOLOv5-format [1, 2, 7] opset-17 detector for OnnxDetect.

    Input:  images float32[1, 3, 32, 32]
    Output: preds  float32[1, 2, 7]  ([cx, cy, w, h, obj_conf, cls0, cls1])
      Red-dominant frames trigger anchor 0 (class 0 = 'person', score > 0.85).
    """
    w = np.zeros((3, 14), dtype=np.float32)
    b = np.zeros((14,), dtype=np.float32)
    # Anchor 0: box=[0.5, 0.5, 0.5, 0.5], obj responds to red channel, class 0 high.
    w[:, 4] = [+8.0, -4.0, -4.0]
    b[4] = -2.0
    b[5] = +3.0
    b[6] = -3.0
    # Anchor 1: suppressed objectness.
    b[11] = -6.0

    shape_1x3 = np.array([1, 3], dtype=np.int64)
    shape_1x2x7 = np.array([1, 2, 7], dtype=np.int64)
    nodes = [
        _node("GlobalAveragePool", ["images"], ["gap"], "gap1"),
        _node("Reshape", ["gap", "shape_1x3"], ["flat"], "reshape1"),
        _node("MatMul", ["flat", "w"], ["mm"], "matmul1"),
        _node("Add", ["mm", "b"], ["raw"], "add1"),
        _node("Sigmoid", ["raw"], ["sig"], "sigmoid1"),
        _node("Reshape", ["sig", "shape_1x2x7"], ["preds"], "reshape2"),
    ]
    inits = [
        _tensor_f32("w", w),
        _tensor_f32("b", b),
        _tensor_i64("shape_1x3", shape_1x3),
        _tensor_i64("shape_1x2x7", shape_1x2x7),
    ]
    graph = b"".join(
        [_field_bytes(1, n) for n in nodes]
        + [_field_str(2, "tiny_yolov5_head")]
        + [_field_bytes(5, t) for t in inits]
        + [_field_bytes(11, _value_info_f32("images", [1, 3, 32, 32]))]
        + [_field_bytes(12, _value_info_f32("preds", [1, 2, 7]))]
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_bytes(_wrap_model(graph))


def generate_portrait_image(output_path: pathlib.Path, width: int = 160, height: int = 160) -> None:
    """Generate a synthetic portrait (warm person silhouette over cool dark studio bg)."""
    yy, xx = np.mgrid[0:height, 0:width].astype(np.float32)
    # Head circle + torso ellipse
    head = ((xx - width * 0.5) / (width * 0.16)) ** 2 + ((yy - height * 0.30) / (height * 0.16)) ** 2
    body = ((xx - width * 0.5) / (width * 0.30)) ** 2 + ((yy - height * 0.78) / (height * 0.36)) ** 2
    dist = np.minimum(head, body)
    # Soft 3-pixel anti-aliased boundary for guided-filter edge refinement testing.
    fg = np.clip((1.05 - dist) / 0.10, 0.0, 1.0)[..., None]

    bg_rgb = np.array([28.0, 42.0, 88.0], dtype=np.float32)
    fg_rgb = np.array([232.0, 178.0, 128.0], dtype=np.float32)
    img = np.clip(np.rint(bg_rgb * (1.0 - fg) + fg_rgb * fg), 0, 255).astype(np.uint8)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(img, mode="RGB").save(output_path)


def generate_frames(frames_dir: pathlib.Path, count: int, width: int, height: int,
                    inject_corrupt: int) -> None:
    frames_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(42)

    corrupt_indices = set()
    if inject_corrupt > 0 and count >= 10:
        step = max(1, count // (inject_corrupt + 1))
        for k in range(1, inject_corrupt + 1):
            corrupt_indices.add(k * step)

    for i in range(count):
        if i in corrupt_indices:
            arr = np.zeros((height, width, 3), dtype=np.uint8)
        else:
            # Subtle neutral textured background.
            arr = np.full((height, width, 3), 38, dtype=np.uint8)
            noise = rng.integers(-6, 7, size=(height, width, 3), dtype=np.int16)
            arr = np.clip(arr.astype(np.int16) + noise, 0, 255).astype(np.uint8)

            kind = i % 3
            cx = int((0.20 + 0.60 * ((i * 7) % 23) / 22.0) * width)
            cy = int((0.25 + 0.50 * ((i * 5) % 17) / 16.0) * height)
            bw = int(0.18 * width)
            bh = int(0.22 * height)
            x1, x2 = max(0, cx - bw // 2), min(width, cx + bw // 2)
            y1, y2 = max(0, cy - bh // 2), min(height, cy + bh // 2)

            if kind == 0:
                # High-confidence red object ("person") -> routes to high_conf (>= 0.70)
                arr[y1:y2, x1:x2] = (242, 24, 24)
            elif kind == 1:
                # Medium-confidence muted blue object ("vehicle") -> routes to review (0.35..0.70)
                arr[y1:y2, x1:x2] = (46, 56, 172)
            else:
                # Background-only scene -> routes to low_conf (< 0.35)
                pass

        Image.fromarray(arr, mode="RGB").save(frames_dir / f"frame_{i:04d}.png")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", type=pathlib.Path, default=pathlib.Path("assets"))
    ap.add_argument("--frames", type=int, default=60)
    ap.add_argument("--width", type=int, default=640)
    ap.add_argument("--height", type=int, default=480)
    ap.add_argument("--inject-corrupt", type=int, default=3)
    args = ap.parse_args()

    model_path = args.out_dir / "tiny_vision_detector.onnx"
    matting_model_path = args.out_dir / "tiny_matting_net.onnx"
    multi_io_path = args.out_dir / "tiny_multi_io.onnx"
    i64_bool_path = args.out_dir / "tiny_i64_bool.onnx"
    fp16_seg_path = args.out_dir / "tiny_fp16_seg.onnx"
    multiclass_seg_path = args.out_dir / "tiny_multiclass_seg.onnx"
    yolov5_path = args.out_dir / "tiny_yolov5_head.onnx"
    portrait_path = args.out_dir / "portrait.png"
    build_tiny_cnn_detector(model_path)
    build_tiny_matting_net(matting_model_path)
    build_tiny_multi_io_net(multi_io_path)
    build_tiny_i64_bool_net(i64_bool_path)
    build_tiny_fp16_seg_net(fp16_seg_path)
    build_tiny_multiclass_seg_net(multiclass_seg_path)
    build_tiny_yolov5_head(yolov5_path)
    generate_portrait_image(portrait_path)
    generate_frames(args.out_dir / "frames", args.frames, args.width, args.height, args.inject_corrupt)
    print(f"Generated model: {model_path} ({model_path.stat().st_size} bytes)")
    print(f"Generated matting model: {matting_model_path} ({matting_model_path.stat().st_size} bytes)")
    print(f"Generated multi-I/O model: {multi_io_path} ({multi_io_path.stat().st_size} bytes)")
    print(f"Generated i64/bool model: {i64_bool_path} ({i64_bool_path.stat().st_size} bytes)")
    print(f"Generated fp16 seg model: {fp16_seg_path} ({fp16_seg_path.stat().st_size} bytes)")
    print(f"Generated multiclass seg model: {multiclass_seg_path} ({multiclass_seg_path.stat().st_size} bytes)")
    print(f"Generated yolov5 head model: {yolov5_path} ({yolov5_path.stat().st_size} bytes)")
    print(f"Generated portrait: {portrait_path}")
    print(f"Generated {args.frames} frames ({args.width}x{args.height}, {args.inject_corrupt} corrupt) in {args.out_dir / 'frames'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
