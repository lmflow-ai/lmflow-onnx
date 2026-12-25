#!/usr/bin/env python3
"""Thin Python orchestrator for the pluginized LMFlow human silhouette pipeline.

Zero ML math or image processing runs in Python:
  - Inference runs in C++ via lmflow-onnx (OnnxSegment + ONNX Runtime).
  - Edge refinement, feathering, and RGBA compositing run in C++ via
    plugins/lmflow-image (GuidedFilter -> GaussianBlur -> AlphaCompose).
  - Image decoding and RGBA PNG encoding run in C++ via built-in ImageRead / ImageWrite.

Python only validates arguments, selects a model preprocessing preset, loads
the compiled Plugin ABI v3 shared libraries (or delegates to the native lmflow
CLI), and executes pipelines/human_silhouette.yaml (or pipelines/human_cutout.yaml).
"""

from __future__ import annotations

import argparse
import json
import math
import os
import pathlib
import subprocess
import sys
import time
from typing import Any


PRESETS: dict[str, dict[str, Any]] = {
    "u2net": {
        "max_normalize": True,
        "normalize_minmax": True,
        "mean": (0.485, 0.456, 0.406),
        "std": (0.229, 0.224, 0.225),
    },
    "modnet": {
        "max_normalize": False,
        "normalize_minmax": False,
        "mean": (0.5, 0.5, 0.5),
        "std": (0.5, 0.5, 0.5),
    },
    "tiny": {
        "max_normalize": False,
        "normalize_minmax": False,
        "mean": (0.0, 0.0, 0.0),
        "std": (1.0, 1.0, 1.0),
    },
}


def parse_rgb(text: str) -> tuple[int, int, int]:
    parts = [p.strip() for p in text.split(",")]
    if len(parts) != 3:
        raise argparse.ArgumentTypeError(f"expected R,G,B triplet, got {text!r}")
    vals = []
    for p in parts:
        try:
            v = int(p)
        except ValueError as exc:
            raise argparse.ArgumentTypeError(f"invalid RGB integer {p!r}") from exc
        if v < 0 or v > 255:
            raise argparse.ArgumentTypeError(f"RGB value {v} out of range [0, 255]")
        vals.append(v)
    return vals[0], vals[1], vals[2]


def yaml_escape(s: str) -> str:
    # Escape backslashes and double quotes for double-quoted YAML strings.
    return s.replace("\\", "\\\\").replace('"', '\\"')


def substitute_yaml(template_path: pathlib.Path, params: dict[str, Any]) -> str:
    text = template_path.read_text(encoding="utf-8")
    for key, val in params.items():
        if isinstance(val, bool):
            rep = "true" if val else "false"
        elif isinstance(val, str):
            rep = yaml_escape(val)
        else:
            rep = str(val)
        text = text.replace("${" + key + "}", rep)
    return text


def discover_plugin_libraries(plugin_dirs: list[pathlib.Path]) -> list[pathlib.Path]:
    exts = {".so", ".dylib", ".dll"}
    found: list[pathlib.Path] = []
    for d in plugin_dirs:
        if d.is_file() and d.suffix in exts:
            found.append(d)
            continue
        if not d.is_dir():
            raise FileNotFoundError(f"plugin path does not exist: {d}")
        for entry in sorted(d.iterdir()):
            if entry.is_file() and entry.suffix in exts and "lmflow_" in entry.name:
                found.append(entry)
    return found


def run_via_python_sdk(
    yaml_path: pathlib.Path,
    plugin_dirs: list[pathlib.Path],
    params: dict[str, Any],
) -> float:
    import lmflow  # Imported lazily so --cli mode works without pylmflow installed.

    libs = discover_plugin_libraries(plugin_dirs)
    if not libs:
        raise RuntimeError(f"no LMFlow plugin shared libraries found under: {plugin_dirs}")
    for lib in libs:
        lmflow.load_plugin(lib)

    yaml_text = substitute_yaml(yaml_path, params)
    t0 = time.perf_counter()
    with lmflow.Graph.from_yaml(yaml_text) as graph:
        graph.start()
        graph.wait_done()
        err = graph.last_error()
        if err:
            raise RuntimeError(f"LMFlow graph failed: {err}")
    return (time.perf_counter() - t0) * 1000.0


def run_via_cli(
    cli_path: pathlib.Path,
    yaml_path: pathlib.Path,
    plugin_dirs: list[pathlib.Path],
    params: dict[str, Any],
    trace_path: pathlib.Path | None,
) -> tuple[float, dict[str, Any]]:
    search_dirs = [str(p.parent if p.is_file() else p) for p in plugin_dirs]
    env = dict(os.environ)
    env["LMFLOW_KERNEL_PATH"] = os.pathsep.join(search_dirs)

    cmd = [str(cli_path), "run", str(yaml_path), "--json"]
    if trace_path is not None:
        cmd.extend(["--trace", str(trace_path)])
    cmd.append("--")
    for k, v in params.items():
        val = "true" if v is True else ("false" if v is False else str(v))
        cmd.append(f"{k}={val}")

    t0 = time.perf_counter()
    proc = subprocess.run(cmd, env=env, check=True, capture_output=True, text=True)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    return elapsed_ms, json.loads(proc.stdout)


def main() -> int:
    repo_root = pathlib.Path(__file__).resolve().parent.parent
    ap = argparse.ArgumentParser(
        description="Thin orchestrator for pluginized LMFlow human silhouette / cutout graphs."
    )
    ap.add_argument("--input", required=True, type=pathlib.Path, help="Input portrait image (JPG/PNG)")
    ap.add_argument("--output", required=True, type=pathlib.Path, help="Output RGBA PNG path")
    ap.add_argument("--model", required=True, type=pathlib.Path, help="ONNX segmentation model path")
    ap.add_argument(
        "--plugin-dir",
        dest="plugin_dirs",
        action="append",
        required=True,
        type=pathlib.Path,
        help="Directory (or shared library) for lmflow-onnx / lmflow-image plugins; pass multiple times",
    )
    ap.add_argument(
        "--mode",
        choices=("silhouette", "cutout"),
        default="silhouette",
        help="silhouette: solid RGBA silhouette; cutout: foreground RGBA cutout",
    )
    ap.add_argument(
        "--preset",
        choices=tuple(PRESETS.keys()),
        default="u2net",
        help="Model preprocessing / postprocessing preset",
    )
    ap.add_argument("--fill-color", type=parse_rgb, default=(0, 0, 0), help="Silhouette RGB color (R,G,B)")
    ap.add_argument("--guided-radius", type=int, default=8)
    ap.add_argument("--guided-eps", type=float, default=1e-3)
    ap.add_argument("--guided-subsample", type=int, default=1)
    ap.add_argument("--feather-sigma", type=float, default=1.5)
    ap.add_argument("--infer-threads", type=int, default=4)
    ap.add_argument("--cli", type=pathlib.Path, help="Optional path to native lmflow CLI binary")
    ap.add_argument("--trace", type=pathlib.Path, help="Optional Chrome trace output path (CLI mode)")
    args = ap.parse_args()

    if not args.input.is_file():
        ap.error(f"input image not found: {args.input}")
    if not args.model.is_file():
        ap.error(f"ONNX model not found: {args.model}")
    if args.guided_radius < 0:
        ap.error("--guided-radius must be >= 0")
    if not math.isfinite(args.guided_eps) or args.guided_eps <= 0.0:
        ap.error("--guided-eps must be finite and > 0")
    if args.guided_subsample < 1:
        ap.error("--guided-subsample must be >= 1")
    if not math.isfinite(args.feather_sigma) or args.feather_sigma < 0.0:
        ap.error("--feather-sigma must be finite and >= 0")
    if args.infer_threads <= 0:
        ap.error("--infer-threads must be positive")

    args.output.parent.mkdir(parents=True, exist_ok=True)
    preset = PRESETS[args.preset]
    yaml_path = repo_root / "pipelines" / (
        "human_silhouette.yaml" if args.mode == "silhouette" else "human_cutout.yaml"
    )

    params: dict[str, Any] = {
        "input_path": str(args.input.resolve()),
        "output_path": str(args.output.resolve()),
        "model_path": str(args.model.resolve()),
        "infer_threads": args.infer_threads,
        "max_normalize": preset["max_normalize"],
        "normalize_minmax": preset["normalize_minmax"],
        "mean_r": preset["mean"][0],
        "mean_g": preset["mean"][1],
        "mean_b": preset["mean"][2],
        "std_r": preset["std"][0],
        "std_g": preset["std"][1],
        "std_b": preset["std"][2],
        "guided_radius": args.guided_radius,
        "guided_eps": args.guided_eps,
        "guided_subsample": args.guided_subsample,
        "feather_sigma": args.feather_sigma,
        "fill_r": args.fill_color[0],
        "fill_g": args.fill_color[1],
        "fill_b": args.fill_color[2],
    }

    if args.cli is not None:
        elapsed_ms, summary = run_via_cli(args.cli, yaml_path, args.plugin_dirs, params, args.trace)
        print(
            f"[lmflow-cli] mode={args.mode} preset={args.preset} "
            f"elapsed={elapsed_ms:.1f} ms output={args.output}"
        )
        if "nodes" in summary:
            nodes_val = summary["nodes"]
            node_count = len(nodes_val) if isinstance(nodes_val, list) else nodes_val
            print(f"  graph_nodes={node_count}")
    else:
        elapsed_ms = run_via_python_sdk(yaml_path, args.plugin_dirs, params)
        print(
            f"[lmflow-python] mode={args.mode} preset={args.preset} "
            f"elapsed={elapsed_ms:.1f} ms output={args.output}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
