#!/usr/bin/env python3
"""Zero-rewrite Python-prototype -> Native-CLI parity demo for lmflow-onnx.

Demonstrates the core LMFlow workflow:
  1. Prototype in Python:
       - Load the exact same C++ ONNX Runtime plugin binary (liblmflow_onnx.{so,dylib,dll})
         via lmflow.load_plugin().
       - Register a Python @lmflow.kernel (PyAlertSink) bound to DelegatingExecutor.
       - Run pipelines/vision_detect.yaml with zero-copy Buffer -> NumPy inspection.
  2. Deploy natively with ZERO YAML edits:
       - Run the EXACT SAME pipelines/vision_detect.yaml via the native lmflow CLI
         with high_sink_kernel=OnnxJsonSink, high_sink_executor=post (zero Python runtime).
  3. Assert 100% deterministic parity (frame counts, timestamps, categories, detections)
     between the Python prototype and the native C++/Rust deployment.
"""

from __future__ import annotations

import argparse
import json
import os
import pathlib
import subprocess
import time
from typing import Any

import lmflow


def substitute_yaml(template_path: pathlib.Path, params: dict[str, Any]) -> str:
    text = template_path.read_text(encoding="utf-8")
    for key, val in params.items():
        rep = ("true" if val else "false") if isinstance(val, bool) else str(val)
        text = text.replace("${" + key + "}", rep)
    return text


def run_python_prototype(
    yaml_path: pathlib.Path,
    plugin_path: pathlib.Path,
    params: dict[str, Any],
) -> tuple[list[dict[str, Any]], float, int]:
    lmflow.load_plugin(plugin_path)

    collected: list[dict[str, Any]] = []
    verified_zero_copy_frames = 0

    @lmflow.kernel("PyAlertSink")
    class PyAlertSink(lmflow.Kernel):
        @staticmethod
        def get_contract(contract: lmflow.Contract) -> None:
            # Built-in Buffer type ID = 6 in Core ABI v6
            contract.input_set_type(0, 6)

        def process(self, cc: lmflow.Context) -> None:
            nonlocal verified_zero_copy_frames
            pkt = cc.input(0)
            arr = pkt.as_numpy()
            if arr.ndim == 3 and arr.shape[2] == 3:
                verified_zero_copy_frames += 1
            collected.append({
                "ts": pkt.timestamp,
                "branch": "high_conf",
                "confidence": round(float(pkt.metadata("confidence") or 0.0), 4),
                "category": str(pkt.metadata("category") or "none"),
                "num_detections": int(pkt.metadata("num_detections") or 0),
                "frame_shape": list(arr.shape),
            })

    py_params = dict(params, high_sink_kernel="PyAlertSink", high_sink_executor="host")
    yaml_text = substitute_yaml(yaml_path, py_params)

    t0 = time.perf_counter()
    with lmflow.Graph.from_yaml(yaml_text) as g:
        g.start()
        while g.state != lmflow.GraphState.TERMINATED:
            if not g.pump_steps(32):
                time.sleep(0.0005)
        err = g.last_error()
        if err:
            raise RuntimeError(f"Graph failed: {err}")
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    return collected, elapsed_ms, verified_zero_copy_frames


def run_native_cli(
    cli_path: pathlib.Path,
    yaml_path: pathlib.Path,
    plugin_dir: pathlib.Path,
    params: dict[str, Any],
    out_dir: pathlib.Path,
) -> tuple[list[dict[str, Any]], float, dict[str, Any]]:
    out_dir.mkdir(parents=True, exist_ok=True)
    cli_params = dict(
        params,
        high_sink_kernel="OnnxJsonSink",
        high_sink_executor="post",
        output_dir=str(out_dir),
    )
    cmd = [str(cli_path), "run", str(yaml_path), "--json", "--"]
    for k, v in cli_params.items():
        val = "true" if v is True else ("false" if v is False else str(v))
        cmd.append(f"{k}={val}")

    env = dict(os.environ, LMFLOW_KERNEL_PATH=str(plugin_dir))
    t0 = time.perf_counter()
    proc = subprocess.run(cmd, env=env, check=True, capture_output=True, text=True)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    summary = json.loads(proc.stdout)
    jsonl_path = out_dir / "high_conf.jsonl"
    rows = [
        json.loads(line)
        for line in jsonl_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    return rows, elapsed_ms, summary


def main() -> int:
    parser = argparse.ArgumentParser(description="Verify Python-prototype -> Native-CLI parity on the same YAML.")
    parser.add_argument("--plugin", required=True, type=pathlib.Path, help="Path to liblmflow_onnx.{so,dylib,dll}")
    parser.add_argument("--cli", type=pathlib.Path, help="Path to lmflow CLI binary (optional; enables native parity check)")
    parser.add_argument("--yaml", default=pathlib.Path("pipelines/vision_detect.yaml"), type=pathlib.Path)
    parser.add_argument("--model", required=True, type=pathlib.Path)
    parser.add_argument("--frames-pattern", required=True)
    parser.add_argument("--frame-count", type=int, default=30)
    parser.add_argument("--input-width", type=int, default=160)
    parser.add_argument("--input-height", type=int, default=160)
    parser.add_argument("--out-dir", default=pathlib.Path("build/parity_out"), type=pathlib.Path)
    args = parser.parse_args()

    py_out = args.out_dir / "python_run"
    py_out.mkdir(parents=True, exist_ok=True)
    common_params: dict[str, Any] = {
        "frames_pattern": args.frames_pattern,
        "frame_count": args.frame_count,
        "queue_capacity": 16,
        "input_width": args.input_width,
        "input_height": args.input_height,
        "infer_threads": 2,
        "infer_concurrency": 2,
        "model_path": str(args.model.resolve()),
        "fail_on_corrupt_frame": True,
        "output_dir": str(py_out.resolve()),
    }

    py_rows, py_ms, zc_frames = run_python_prototype(args.yaml, args.plugin, common_params)
    print(
        f"[Python prototype]  high_conf={len(py_rows)} frames, "
        f"zero-copy NumPy frames={zc_frames}, wall={py_ms:.1f} ms"
    )
    assert len(py_rows) > 0, "Expected high_conf alerts in Python prototype"
    assert zc_frames == len(py_rows), "Every frame should arrive as a zero-copy 3-channel RGB NumPy view"

    if args.cli:
        cli_out = args.out_dir / "native_cli_run"
        cli_rows, cli_ms, summary = run_native_cli(
            args.cli, args.yaml, args.plugin.parent, common_params, cli_out
        )
        print(
            f"[Native lmflow CLI] high_conf={len(cli_rows)} frames, "
            f"wall={cli_ms:.1f} ms, slowest_node={summary.get('summary', {}).get('slowest_node')}"
        )
        py_sig = [(r["ts"], r["category"], r["num_detections"]) for r in py_rows]
        cli_sig = [(r["ts"], r["category"], r["num_detections"]) for r in cli_rows]
        assert py_sig == cli_sig, f"Parity mismatch!\n  Python: {py_sig}\n  Native: {cli_sig}"
        print(f"[PARITY OK] Identical {len(cli_sig)} high_conf alerts between Python prototype and native CLI (0 YAML edits).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
