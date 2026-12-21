#!/usr/bin/env python3
"""Reproducible LMFlow + ONNX Runtime benchmark & bottleneck diagnosis suite.

Compares FOUR configurations on the exact same ONNX model and PNG frame sequence,
each executed in a clean isolated subprocess so peak RSS and wall-clock time are
measured fairly without allocator or cache cross-contamination:

  1. python_seq      : Pure-Python single-threaded loop (PIL + NumPy + ONNX Runtime)
  2. python_threaded : Hand-rolled Python 3-stage ThreadPoolExecutor + bounded Queue
  3. lmflow_untuned  : Native lmflow CLI, SAME YAML, infer_threads=1 infer_concurrency=1 queue_capacity=2
                       (--trace + --diag-dot reveal detector bottleneck & lossless backpressure)
  4. lmflow_tuned    : Native lmflow CLI, SAME YAML (0 edits!), infer_threads=N infer_concurrency=N queue_capacity=16
"""

from __future__ import annotations

import argparse
import concurrent.futures
import ctypes
import json
import os
import pathlib
import platform
import queue
import re
import resource
import subprocess
import sys
import time
from typing import Any

import numpy as np
from PIL import Image, ImageDraw


def _load_python_ort_backend(ort_root: pathlib.Path | None, cache_dir: pathlib.Path):
    try:
        import onnxruntime as ort  # type: ignore
        return ("onnxruntime-pip", ort)
    except ImportError:
        pass

    if ort_root is None:
        raise RuntimeError(
            "Neither pip onnxruntime nor --ort-root was provided for the Python baseline."
        )

    cache_dir.mkdir(parents=True, exist_ok=True)
    ext = ".dylib" if sys.platform == "darwin" else ".so"
    shim_so = cache_dir / ("py_ort_shim" + ext)
    shim_c = cache_dir / "py_ort_shim.c"
    if not shim_so.exists():
        shim_c.write_text(
            r'''
#include <onnxruntime_c_api.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

typedef struct {
  const OrtApi* api;
  OrtEnv* env;
  OrtSessionOptions* opts;
  OrtSession* sess;
  OrtMemoryInfo* mem;
  char* in_name;
  int is_uint8;
  size_t num_outputs;
  char** out_names;
} PyOrtHandle;

static void check_rel(const OrtApi* api, OrtStatus* st) {
  if (st) api->ReleaseStatus(st);
}

void* py_ort_create(const char* model_path, int intra_threads, int* is_uint8_out, int* num_out) {
  const OrtApi* api = OrtGetApiBase()->GetApi(ORT_API_VERSION);
  if (!api) return NULL;
  PyOrtHandle* h = (PyOrtHandle*)calloc(1, sizeof(PyOrtHandle));
  h->api = api;
  if (api->CreateEnv(ORT_LOGGING_LEVEL_ERROR, "py_bench", &h->env)) return NULL;
  if (api->CreateSessionOptions(&h->opts)) return NULL;
  check_rel(api, api->SetIntraOpNumThreads(h->opts, intra_threads));
  check_rel(api, api->SetInterOpNumThreads(h->opts, 1));
  check_rel(api, api->SetSessionGraphOptimizationLevel(h->opts, ORT_ENABLE_ALL));
  if (api->CreateSession(h->env, model_path, h->opts, &h->sess)) return NULL;
  if (api->CreateCpuMemoryInfo(OrtArenaAllocator, OrtMemTypeDefault, &h->mem)) return NULL;

  OrtAllocator* alloc = NULL;
  check_rel(api, api->GetAllocatorWithDefaultOptions(&alloc));
  check_rel(api, api->SessionGetInputName(h->sess, 0, alloc, &h->in_name));
  OrtTypeInfo* ti = NULL;
  check_rel(api, api->SessionGetInputTypeInfo(h->sess, 0, &ti));
  const OrtTensorTypeAndShapeInfo* tsi = NULL;
  check_rel(api, api->CastTypeInfoToTensorInfo(ti, &tsi));
  ONNXTensorElementDataType dt;
  check_rel(api, api->GetTensorElementType(tsi, &dt));
  h->is_uint8 = (dt == ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT8) ? 1 : 0;
  api->ReleaseTypeInfo(ti);

  check_rel(api, api->SessionGetOutputCount(h->sess, &h->num_outputs));
  h->out_names = (char**)calloc(h->num_outputs, sizeof(char*));
  for (size_t i = 0; i < h->num_outputs; ++i) {
    check_rel(api, api->SessionGetOutputName(h->sess, i, alloc, &h->out_names[i]));
  }
  *is_uint8_out = h->is_uint8;
  *num_out = (int)h->num_outputs;
  return h;
}

int py_ort_run(void* handle, const void* data, size_t nbytes, const int64_t* dims, size_t ndim,
               float conf_thresh, float* top_conf_out, int* count_out, float* boxes_out, int max_boxes) {
  PyOrtHandle* h = (PyOrtHandle*)handle;
  const OrtApi* api = h->api;
  OrtValue* in_val = NULL;
  ONNXTensorElementDataType dt = h->is_uint8 ? ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT8 : ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT;
  OrtStatus* st = api->CreateTensorWithDataAsOrtValue(h->mem, (void*)data, nbytes, dims, ndim, dt, &in_val);
  if (st) { api->ReleaseStatus(st); return -1; }
  const char* in_names[1] = { h->in_name };
  OrtValue* outs[8] = {0};
  st = api->Run(h->sess, NULL, in_names, (const OrtValue* const*)&in_val, 1,
                (const char* const*)h->out_names, h->num_outputs, outs);
  api->ReleaseValue(in_val);
  if (st) { api->ReleaseStatus(st); return -2; }

  float top = 0.0f;
  int count = 0;
  if (h->num_outputs >= 4) {
    float *boxes = NULL, *scores = NULL, *num_f = NULL;
    check_rel(api, api->GetTensorMutableData(outs[0], (void**)&boxes));
    check_rel(api, api->GetTensorMutableData(outs[2], (void**)&scores));
    check_rel(api, api->GetTensorMutableData(outs[3], (void**)&num_f));
    int n = (int)(num_f[0]);
    for (int i = 0; i < n; ++i) {
      if (scores[i] >= conf_thresh) {
        if (scores[i] > top) top = scores[i];
        if (count < max_boxes) {
          boxes_out[count*4+0] = boxes[i*4+1];
          boxes_out[count*4+1] = boxes[i*4+0];
          boxes_out[count*4+2] = boxes[i*4+3];
          boxes_out[count*4+3] = boxes[i*4+2];
        }
        count++;
      }
    }
  } else {
    OrtTensorTypeAndShapeInfo* info = NULL;
    check_rel(api, api->GetTensorTypeAndShape(outs[0], &info));
    int64_t odims[4] = {1, 1, 1, 1};
    check_rel(api, api->GetDimensions(info, odims, 4));
    api->ReleaseTensorTypeAndShapeInfo(info);
    float* s = NULL;
    check_rel(api, api->GetTensorMutableData(outs[0], (void**)&s));
    int C = (int)odims[1], H = (int)odims[2], W = (int)odims[3];
    for (int c = 0; c < C; ++c) {
      for (int y = 0; y < H; ++y) {
        for (int x = 0; x < W; ++x) {
          float v = s[(c * H + y) * W + x];
          if (v >= conf_thresh) {
            if (v > top) top = v;
            if (count < max_boxes) {
              float cx = (x + 0.5f) / W, cy = (y + 0.5f) / H;
              float cw = 1.1f / W, ch = 1.1f / H;
              boxes_out[count*4+0] = cx - cw;
              boxes_out[count*4+1] = cy - ch;
              boxes_out[count*4+2] = cx + cw;
              boxes_out[count*4+3] = cy + ch;
            }
            count++;
          }
        }
      }
    }
  }
  for (size_t i = 0; i < h->num_outputs; ++i) if (outs[i]) api->ReleaseValue(outs[i]);
  *top_conf_out = top;
  *count_out = count;
  return 0;
}

void py_ort_destroy(void* handle) {
  PyOrtHandle* h = (PyOrtHandle*)handle;
  if (!h) return;
  const OrtApi* api = h->api;
  OrtAllocator* alloc = NULL;
  check_rel(api, api->GetAllocatorWithDefaultOptions(&alloc));
  if (h->in_name) check_rel(api, api->AllocatorFree(alloc, h->in_name));
  for (size_t i = 0; i < h->num_outputs; ++i)
    if (h->out_names[i]) check_rel(api, api->AllocatorFree(alloc, h->out_names[i]));
  free(h->out_names);
  if (h->mem) api->ReleaseMemoryInfo(h->mem);
  if (h->sess) api->ReleaseSession(h->sess);
  if (h->opts) api->ReleaseSessionOptions(h->opts);
  if (h->env) api->ReleaseEnv(h->env);
  free(h);
}
''',
            encoding="utf-8",
        )
        inc_dir = ort_root / "include"
        lib_dir = ort_root / "lib"
        subprocess.run(
            [
                "cc", "-O3", "-shared", "-fPIC",
                "-I" + str(inc_dir), "-L" + str(lib_dir), "-Wl,-rpath," + str(lib_dir),
                str(shim_c), "-lonnxruntime", "-o", str(shim_so),
            ],
            check=True,
        )
    lib = ctypes.CDLL(str(shim_so))
    lib.py_ort_create.argtypes = [ctypes.c_char_p, ctypes.c_int, ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_int)]
    lib.py_ort_create.restype = ctypes.c_void_p
    lib.py_ort_run.argtypes = [
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_size_t,
        ctypes.POINTER(ctypes.c_int64), ctypes.c_size_t,
        ctypes.c_float, ctypes.POINTER(ctypes.c_float), ctypes.POINTER(ctypes.c_int),
        ctypes.POINTER(ctypes.c_float), ctypes.c_int,
    ]
    lib.py_ort_run.restype = ctypes.c_int
    lib.py_ort_destroy.argtypes = [ctypes.c_void_p]
    return ("ctypes-ort-c-api", lib)


def _peak_rss_mib() -> float:
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    if sys.platform == "darwin":
        return rss / (1024.0 * 1024.0)
    return rss / 1024.0


def _run_python_worker(mode: str, args: argparse.Namespace) -> dict[str, Any]:
    backend_name, backend = _load_python_ort_backend(args.ort_root, args.out_dir / "_cache")
    t_total_start = time.perf_counter()

    if backend_name == "onnxruntime-pip":
        so = backend.SessionOptions()
        so.intra_op_num_threads = 1
        so.inter_op_num_threads = 1
        sess = backend.InferenceSession(str(args.model), sess_options=so, providers=["CPUExecutionProvider"])
        in_meta = sess.get_inputs()[0]
        is_uint8 = (in_meta.type == "tensor(uint8)")
        in_name = in_meta.name
    else:
        is_u8_c = ctypes.c_int(0)
        num_out_c = ctypes.c_int(0)
        handle = backend.py_ort_create(str(args.model).encode(), 1, ctypes.byref(is_u8_c), ctypes.byref(num_out_c))
        if not handle:
            raise RuntimeError("py_ort_create failed")
        is_uint8 = bool(is_u8_c.value)

    def infer_image(img_resized: Image.Image) -> tuple[float, int, list[tuple[float, float, float, float]]]:
        arr = np.asarray(img_resized, dtype=np.uint8)
        if not arr.any():
            raise ValueError("corrupt all-zero dropout frame")
        if is_uint8:
            inp = np.ascontiguousarray(arr[None, :, :, :], dtype=np.uint8)
        else:
            inp = np.ascontiguousarray(
                np.transpose(arr.astype(np.float32) * (1.0 / 255.0), (2, 0, 1))[None, :, :, :]
            )
        if backend_name == "onnxruntime-pip":
            outs = sess.run(None, {in_name: inp})
            boxes_list: list[tuple[float, float, float, float]] = []
            top = 0.0
            cnt = 0
            if len(outs) >= 4:
                boxes, _classes, scores, num_f = outs[0][0], outs[1][0], outs[2][0], int(outs[3][0])
                for i in range(num_f):
                    sc = float(scores[i])
                    if sc >= 0.25:
                        top = max(top, sc)
                        cnt += 1
                        if len(boxes_list) < 50:
                            boxes_list.append((float(boxes[i][1]), float(boxes[i][0]), float(boxes[i][3]), float(boxes[i][2])))
            else:
                s = outs[0][0]
                mask = s >= 0.25
                if mask.any():
                    top = float(s[mask].max())
                    cnt = int(mask.sum())
                    ys, xs = np.where(mask.any(axis=0))
                    h, w = s.shape[1], s.shape[2]
                    for y, x in zip(ys[:50], xs[:50]):
                        boxes_list.append(((x + 0.5) / w - 1.1 / w, (y + 0.5) / h - 1.1 / h,
                                           (x + 0.5) / w + 1.1 / w, (y + 0.5) / h + 1.1 / h))
            return top, cnt, boxes_list
        else:
            dims = (ctypes.c_int64 * len(inp.shape))(*inp.shape)
            top_c = ctypes.c_float(0.0)
            cnt_c = ctypes.c_int(0)
            boxes_buf = (ctypes.c_float * (50 * 4))()
            rc = backend.py_ort_run(
                handle, inp.ctypes.data, inp.nbytes, dims, len(inp.shape),
                0.25, ctypes.byref(top_c), ctypes.byref(cnt_c), boxes_buf, 50,
            )
            if rc != 0:
                raise RuntimeError("py_ort_run failed: " + str(rc))
            n = min(cnt_c.value, 50)
            boxes_list = [
                (boxes_buf[i * 4], boxes_buf[i * 4 + 1], boxes_buf[i * 4 + 2], boxes_buf[i * 4 + 3])
                for i in range(n)
            ]
            return float(top_c.value), int(cnt_c.value), boxes_list

    t_steady_start = time.perf_counter()
    latencies_ms: list[float] = []
    skipped = 0
    high_cnt = 0
    review_cnt = 0
    low_cnt = 0
    out_dir = args.out_dir / mode
    out_dir.mkdir(parents=True, exist_ok=True)
    high_f = (out_dir / "high_conf.jsonl").open("w", encoding="utf-8")
    rev_f = (out_dir / "review.jsonl").open("w", encoding="utf-8")

    def process_one(idx: int) -> tuple[int, str, float, int, float]:
        t0 = time.perf_counter()
        p = args.frames_pattern % idx
        with Image.open(p) as im:
            rgb = im.convert("RGB")
            resized = rgb.resize((args.input_width, args.input_height), Image.Resampling.BILINEAR)
        top_conf, num_det, boxes = infer_image(resized)
        if top_conf >= 0.70:
            draw = ImageDraw.Draw(resized)
            w, h = resized.size
            for x1, y1, x2, y2 in boxes:
                draw.rectangle([x1 * w, y1 * h, x2 * w, y2 * h], outline=(32, 220, 96), width=2)
            branch = "high_conf"
        elif top_conf >= 0.35:
            branch = "review"
        else:
            branch = "low_conf"
        return idx, branch, top_conf, num_det, (time.perf_counter() - t0) * 1000.0

    if mode == "python_seq":
        for i in range(args.frame_count):
            try:
                idx, branch, conf, ndet, lat = process_one(i)
                latencies_ms.append(lat)
                if branch == "high_conf":
                    high_cnt += 1
                    high_f.write(json.dumps({"ts": idx, "branch": branch, "confidence": round(conf, 4), "num_detections": ndet}) + "\n")
                elif branch == "review":
                    review_cnt += 1
                    rev_f.write(json.dumps({"ts": idx, "branch": branch, "confidence": round(conf, 4), "num_detections": ndet}) + "\n")
                else:
                    low_cnt += 1
            except ValueError:
                skipped += 1
    else:
        q: queue.Queue[int | None] = queue.Queue(maxsize=16)
        results_q: queue.Queue[tuple[int, str, float, int, float]] = queue.Queue()

        def worker() -> None:
            while True:
                item = q.get()
                if item is None:
                    q.task_done()
                    break
                try:
                    results_q.put(process_one(item))
                except ValueError:
                    results_q.put((-1, "skipped", 0.0, 0, 0.0))
                finally:
                    q.task_done()

        with concurrent.futures.ThreadPoolExecutor(max_workers=args.tuned_concurrency) as pool:
            futs = [pool.submit(worker) for _ in range(args.tuned_concurrency)]
            for i in range(args.frame_count):
                q.put(i)
            for _ in range(args.tuned_concurrency):
                q.put(None)
            for f in futs:
                f.result()

        while not results_q.empty():
            idx, branch, conf, ndet, lat = results_q.get()
            if branch == "skipped":
                skipped += 1
                continue
            latencies_ms.append(lat)
            if branch == "high_conf":
                high_cnt += 1
                high_f.write(json.dumps({"ts": idx, "branch": branch, "confidence": round(conf, 4), "num_detections": ndet}) + "\n")
            elif branch == "review":
                review_cnt += 1
                rev_f.write(json.dumps({"ts": idx, "branch": branch, "confidence": round(conf, 4), "num_detections": ndet}) + "\n")
            else:
                low_cnt += 1

    high_f.close()
    rev_f.close()
    t_end = time.perf_counter()
    if backend_name != "onnxruntime-pip":
        backend.py_ort_destroy(handle)

    steady_ms = (t_end - t_steady_start) * 1000.0
    total_ms = (t_end - t_total_start) * 1000.0
    valid = len(latencies_ms)
    s_lat = sorted(latencies_ms) if latencies_ms else [0.0]

    def pct(p: float) -> float:
        return s_lat[min(len(s_lat) - 1, int(round((p / 100.0) * (len(s_lat) - 1))))]

    return {
        "arm": mode,
        "backend": backend_name,
        "frames_total": args.frame_count,
        "frames_processed": valid,
        "frames_skipped": skipped,
        "routed": {"high_conf": high_cnt, "review": review_cnt, "low_conf": low_cnt},
        "total_wall_ms": round(total_ms, 2),
        "steady_wall_ms": round(steady_ms, 2),
        "steady_fps": round(valid / (steady_ms / 1000.0), 1) if steady_ms > 0 else 0.0,
        "e2e_fps": round(valid / (total_ms / 1000.0), 1) if total_ms > 0 else 0.0,
        "stage_p50_ms": round(pct(50), 2),
        "stage_p95_ms": round(pct(95), 2),
        "peak_rss_mib": round(_peak_rss_mib(), 1),
    }


def _parse_diag_dot(dot_text: str) -> dict[str, Any]:
    out: dict[str, Any] = {}
    m_snap = re.search(r"snapshot \+([0-9.]+)(ms|s|µs)", dot_text)
    if m_snap:
        val, unit = float(m_snap.group(1)), m_snap.group(2)
        out["steady_wall_ms"] = val * 1000.0 if unit == "s" else (val / 1000.0 if unit == "µs" else val)
    m_top = re.search(r'top nodes ([^\\\n"]+)', dot_text)
    if m_top:
        out["top_nodes"] = m_top.group(1).strip()
    m_det = re.search(r'label="detector\\n.*?lat p50 ([0-9.]+)(µs|ms|s) · p95 ([0-9.]+)(µs|ms|s) · p99 ([0-9.]+)(µs|ms|s)', dot_text)
    if m_det:
        def to_ms(v: str, u: str) -> float:
            f = float(v)
            return f / 1000.0 if u == "µs" else (f * 1000.0 if u == "s" else f)
        out["detector_p50_ms"] = round(to_ms(m_det.group(1), m_det.group(2)), 2)
        out["detector_p95_ms"] = round(to_ms(m_det.group(3), m_det.group(4)), 2)
        out["detector_p99_ms"] = round(to_ms(m_det.group(5), m_det.group(6)), 2)
    return out


def _run_lmflow_arm(
    arm_name: str,
    args: argparse.Namespace,
    infer_threads: int,
    infer_concurrency: int,
    queue_capacity: int,
) -> dict[str, Any]:
    arm_dir = args.out_dir / arm_name
    arm_dir.mkdir(parents=True, exist_ok=True)
    trace_path = arm_dir / "pipeline.trace.json"
    dot_path = arm_dir / "pipeline.diag.dot"

    cmd = [
        str(args.cli),
        "run",
        str(args.yaml),
        "--json",
        "--trace", str(trace_path),
        "--diag-dot", str(dot_path),
        "--",
        "frames_pattern=" + args.frames_pattern,
        "frame_count=" + str(args.frame_count),
        "queue_capacity=" + str(queue_capacity),
        "input_width=" + str(args.input_width),
        "input_height=" + str(args.input_height),
        "infer_threads=" + str(infer_threads),
        "infer_concurrency=" + str(infer_concurrency),
        "model_path=" + str(args.model.resolve()),
        "fail_on_corrupt_frame=true",
        "high_sink_kernel=OnnxJsonSink",
        "high_sink_executor=post",
        "output_dir=" + str(arm_dir.resolve()),
    ]
    env = dict(os.environ, LMFLOW_KERNEL_PATH=str(args.plugin_dir.resolve()))

    stdout_file = arm_dir / "cli_stdout.json"
    stderr_file = arm_dir / "cli_stderr.log"
    t0 = time.perf_counter()
    with stdout_file.open("w", encoding="utf-8") as fout, stderr_file.open("w", encoding="utf-8") as ferr:
        proc = subprocess.Popen(cmd, env=env, stdout=fout, stderr=ferr)
        _, status, ru = os.wait4(proc.pid, 0)
    wall_ms = (time.perf_counter() - t0) * 1000.0
    returncode = os.waitstatus_to_exitcode(status)
    stdout = stdout_file.read_text(encoding="utf-8")
    stderr = stderr_file.read_text(encoding="utf-8")
    if returncode != 0:
        raise RuntimeError("lmflow run failed: " + stderr + stdout)

    rss_raw = ru.ru_maxrss
    peak_rss_mib = rss_raw / (1024.0 * 1024.0) if sys.platform == "darwin" else rss_raw / 1024.0

    cli_json = json.loads(stdout)
    summary = cli_json.get("summary", {})
    counters = cli_json.get("counters", {})
    dot_info = _parse_diag_dot(dot_path.read_text(encoding="utf-8"))

    # Compute exact per-frame detector p50/p95 from --trace JSON (avoiding diag.dot log2 histogram bucket rounding).
    trace_doc = json.loads(trace_path.read_text(encoding="utf-8"))
    trace_events = trace_doc if isinstance(trace_doc, list) else trace_doc.get("traceEvents", [])
    det_ms = sorted(
        float(e["dur"]) / 1000.0
        for e in trace_events
        if e.get("ph") == "X" and e.get("name") == "detector" and e.get("cat") == "process"
    )
    if det_ms:
        p50_ms = round(det_ms[min(len(det_ms) - 1, int(round(0.50 * (len(det_ms) - 1))))], 2)
        p95_ms = round(det_ms[min(len(det_ms) - 1, int(round(0.95 * (len(det_ms) - 1))))], 2)
    else:
        p50_ms = dot_info.get("detector_p50_ms", 0.0)
        p95_ms = dot_info.get("detector_p95_ms", 0.0)

    frames_inferred = int(counters.get("onnx.frames_inferred", args.frame_count))
    steady_ms = float(dot_info.get("steady_wall_ms", cli_json.get("elapsed_ms", wall_ms)))
    return {
        "arm": arm_name,
        "config": f"threads={infer_threads}, max_in_flight={infer_concurrency}, queue={queue_capacity}",
        "frames_total": args.frame_count,
        "frames_processed": frames_inferred,
        "frames_skipped": args.frame_count - frames_inferred,
        "routed": {
            "high_conf": int(counters.get("route.confidence_router.emitted.high_conf", 0)),
            "review": int(counters.get("route.confidence_router.emitted.review", 0)),
            "low_conf": int(counters.get("sink.packets", 0)),
        },
        "total_wall_ms": round(wall_ms, 2),
        "steady_wall_ms": round(steady_ms, 2),
        "steady_fps": round(frames_inferred / (steady_ms / 1000.0), 1) if steady_ms > 0 else 0.0,
        "e2e_fps": round(frames_inferred / (wall_ms / 1000.0), 1) if wall_ms > 0 else 0.0,
        "stage_p50_ms": p50_ms,
        "stage_p95_ms": p95_ms,
        "peak_rss_mib": round(peak_rss_mib, 1),
        "slowest_node": summary.get("slowest_node"),
        "backpressure_block_events": summary.get("backpressure_block_events", 0),
        "backpressure_blocked_us": summary.get("backpressure_blocked_us", 0),
        "peak_queue_depth": summary.get("peak_queue_depth", 0),
        "top_nodes": dot_info.get("top_nodes", ""),
        "trace_path": str(trace_path),
        "diag_dot_path": str(dot_path),
    }


def _invoke_isolated_python_arm(mode: str, args: argparse.Namespace) -> dict[str, Any]:
    cmd = [
        sys.executable, str(pathlib.Path(__file__).resolve()),
        "--internal-worker", mode,
        "--model", str(args.model),
        "--frames-pattern", args.frames_pattern,
        "--frame-count", str(args.frame_count),
        "--input-width", str(args.input_width),
        "--input-height", str(args.input_height),
        "--tuned-concurrency", str(args.tuned_concurrency),
        "--out-dir", str(args.out_dir),
    ]
    if args.ort_root:
        cmd += ["--ort-root", str(args.ort_root)]
    out = subprocess.check_output(cmd, text=True)
    return json.loads(out)


def main() -> int:
    parser = argparse.ArgumentParser(description="LMFlow + ONNX Runtime head-to-head benchmark & bottleneck diagnosis.")
    parser.add_argument("--cli", type=pathlib.Path, help="Path to lmflow CLI binary")
    parser.add_argument("--plugin-dir", type=pathlib.Path, help="Directory containing liblmflow_onnx.{so,dylib,dll}")
    parser.add_argument("--yaml", default=pathlib.Path("pipelines/vision_detect.yaml"), type=pathlib.Path)
    parser.add_argument("--model", required=True, type=pathlib.Path)
    parser.add_argument("--frames-pattern", required=True)
    parser.add_argument("--frame-count", type=int, default=120)
    parser.add_argument("--input-width", type=int, default=160)
    parser.add_argument("--input-height", type=int, default=160)
    parser.add_argument("--tuned-concurrency", type=int, default=4)
    parser.add_argument("--ort-root", type=pathlib.Path, help="ONNX Runtime root dir (used if pip onnxruntime is absent)")
    parser.add_argument("--out-dir", default=pathlib.Path("build/bench_out"), type=pathlib.Path)
    parser.add_argument("--internal-worker", choices=["python_seq", "python_threaded"], help=argparse.SUPPRESS)
    args = parser.parse_args()

    if args.internal_worker:
        print(json.dumps(_run_python_worker(args.internal_worker, args)))
        return 0

    if not args.cli or not args.plugin_dir:
        parser.error("--cli and --plugin-dir are required")

    args.out_dir.mkdir(parents=True, exist_ok=True)
    results = [
        _invoke_isolated_python_arm("python_seq", args),
        _invoke_isolated_python_arm("python_threaded", args),
        _run_lmflow_arm("lmflow_untuned", args, infer_threads=1, infer_concurrency=1, queue_capacity=2),
        _run_lmflow_arm("lmflow_tuned", args, infer_threads=args.tuned_concurrency, infer_concurrency=args.tuned_concurrency, queue_capacity=16),
    ]

    report = {
        "machine": {
            "platform": platform.platform(),
            "processor": platform.processor() or platform.machine(),
            "cpu_count": os.cpu_count(),
            "python": platform.python_version(),
        },
        "workload": {
            "model": args.model.name,
            "model_size_mb": round(args.model.stat().st_size / (1024 * 1024), 2),
            "frames": args.frame_count,
            "input_resolution": f"{args.input_width}x{args.input_height}",
            "tuned_concurrency": args.tuned_concurrency,
        },
        "results": results,
    }
    report_path = args.out_dir / "benchmark_report.json"
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    print(f"\n### Benchmark: {args.model.name} ({report['workload']['model_size_mb']} MB, {args.frame_count} frames @ {args.input_width}x{args.input_height})\n")
    print("| Configuration | Steady Wall (ms) | Steady FPS | E2E Wall (ms) | Stage p50 / p95 (ms) | Peak RSS (MiB) | Skipped | Backpressure Blocks |")
    print("|---|---:|---:|---:|---:|---:|---:|---:|")
    for r in results:
        bp = f"{r.get('backpressure_block_events', 0)} ({r.get('backpressure_blocked_us', 0)/1000:.1f} ms)" if "backpressure_block_events" in r else "n/a"
        print(
            f"| `{r['arm']}` | {r['steady_wall_ms']:.1f} | **{r['steady_fps']:.1f}** | {r['total_wall_ms']:.1f} | "
            f"{r['stage_p50_ms']:.2f} / {r['stage_p95_ms']:.2f} | {r['peak_rss_mib']:.1f} | "
            f"{r['frames_skipped']} | {bp} |"
        )

    untuned, tuned, py_seq, py_thr = results[2], results[3], results[0], results[1]
    print("\n**Closed-loop bottleneck diagnosis (`--trace` + `--diag-dot`):**")
    print(
        f"- Untuned (threads=1, max_in_flight=1, queue=2): slowest_node={untuned['slowest_node']}, "
        f"backpressure_blocks={untuned['backpressure_block_events']} ({untuned['backpressure_blocked_us']/1000:.1f} ms blocked), "
        f"steady={untuned['steady_fps']:.1f} FPS."
    )
    print(
        f"- Tuned (threads={args.tuned_concurrency}, max_in_flight={args.tuned_concurrency}, queue=16, 0 YAML edits): "
        f"backpressure_blocks={tuned['backpressure_block_events']} ({tuned['backpressure_blocked_us']/1000:.1f} ms blocked), "
        f"steady={tuned['steady_fps']:.1f} FPS ({tuned['steady_fps']/max(untuned['steady_fps'], 0.1):.2f}x vs untuned, "
        f"{tuned['steady_fps']/max(py_seq['steady_fps'], 0.1):.2f}x vs Python sequential, "
        f"{tuned['steady_fps']/max(py_thr['steady_fps'], 0.1):.2f}x vs Python threaded)."
    )
    print(
        f"- Peak RSS: LMFlow tuned {tuned['peak_rss_mib']:.1f} MiB vs Python threaded {py_thr['peak_rss_mib']:.1f} MiB "
        f"({py_thr['peak_rss_mib']/max(tuned['peak_rss_mib'], 0.1):.2f}x lower memory footprint)."
    )
    print(f"- Full report written to: {report_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
