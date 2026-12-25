#include <cstdlib>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <optional>
#include <string>

#include <lmflow/flow.hpp>
#include <lmflow/mat.hpp>

#include "onnx_detect.hpp"
#include "onnx_draw_boxes.hpp"
#include "onnx_infer.hpp"
#include "onnx_json_sink.hpp"
#include "onnx_segment.hpp"

namespace lmflow_onnx {
LMFLOW_REGISTER_KERNEL(OnnxDetect);
LMFLOW_REGISTER_KERNEL(OnnxDrawBoxes);
LMFLOW_REGISTER_KERNEL(OnnxInfer);
LMFLOW_REGISTER_KERNEL(OnnxJsonSink);
LMFLOW_REGISTER_KERNEL(OnnxSegment);
}  // namespace lmflow_onnx

#define CHECK(cond)                                                            \
  do {                                                                         \
    if (!(cond)) {                                                             \
      std::cerr << "CHECK FAILED at " << __FILE__ << ":" << __LINE__ << ": "   \
                << #cond << "\n";                                              \
      std::exit(1);                                                            \
    }                                                                          \
  } while (0)

namespace {

lmflow::Packet MakeRgbFrame(int h, int w, uint8_t bg, bool with_box,
                            uint8_t br, uint8_t bg_c, uint8_t bb) {
  const int64_t shape[3] = {h, w, 3};
  lmflow::Mat mat = lmflow::Mat::New(3, shape, LMFLOW_DTYPE_U8);
  {
    lmflow::MutableMatView v = mat.MutableView();
    auto* data = static_cast<uint8_t*>(v.data());
    std::memset(data, bg, static_cast<size_t>(h) * static_cast<size_t>(w) * 3);
    if (with_box) {
      for (int y = h / 4; y < (h * 3) / 4; ++y) {
        for (int x = w / 4; x < (w * 3) / 4; ++x) {
          uint8_t* px = data + (static_cast<size_t>(y) * w + x) * 3;
          px[0] = br;
          px[1] = bg_c;
          px[2] = bb;
        }
      }
    }
  }
  return mat.ToPacket();
}

void TestDetectLifecycleAndConfidenceTiers(const std::string& model_path) {
  lmflow::KernelRunner runner("OnnxDetect", 1, 1);
  const std::string opts =
      std::string(R"({"model_path":")") + model_path +
      R"(","conf_threshold":0.25,"iou_threshold":0.45,"intra_op_threads":1,"fail_on_corrupt_frame":true})";
  CHECK(runner.set_options_json(opts.c_str()).ok());
  CHECK(runner.initialize().ok());

  // Run 1: high-confidence red object, medium-confidence blue object, background, corrupt frame.
  CHECK(runner.begin_run().ok());

  // Frame 0: bright red object -> high confidence "person" (>= 0.70)
  CHECK(runner.add_input(0, MakeRgbFrame(160, 160, 36, true, 245, 20, 20)).ok());
  CHECK(runner.process(0).ok());
  auto out0 = runner.try_next(0);
  CHECK(out0.has_value());
  double conf0 = 0.0;
  const char* cat0 = nullptr;
  int64_t ndet0 = 0;
  CHECK(out0->Metadata("confidence", &conf0));
  CHECK(out0->Metadata("category", &cat0) && cat0);
  CHECK(out0->Metadata("num_detections", &ndet0));
  std::cout << "  frame0 (red):    conf=" << conf0 << " cat=" << cat0 << " n=" << ndet0 << "\n";
  CHECK(conf0 >= 0.70);
  CHECK(std::string(cat0) == "person");
  CHECK(ndet0 >= 1);

  // Frame 1: muted blue object -> review tier "vehicle" (0.35..0.70)
  CHECK(runner.add_input(0, MakeRgbFrame(160, 160, 36, true, 46, 56, 172)).ok());
  CHECK(runner.process(1).ok());
  auto out1 = runner.try_next(0);
  CHECK(out1.has_value());
  double conf1 = 0.0;
  const char* cat1 = nullptr;
  CHECK(out1->Metadata("confidence", &conf1));
  CHECK(out1->Metadata("category", &cat1) && cat1);
  std::cout << "  frame1 (blue):   conf=" << conf1 << " cat=" << cat1 << "\n";
  CHECK(conf1 >= 0.35 && conf1 < 0.70);
  CHECK(std::string(cat1) == "vehicle");

  // Frame 2: dark neutral background -> low confidence (< 0.35)
  CHECK(runner.add_input(0, MakeRgbFrame(160, 160, 36, false, 0, 0, 0)).ok());
  CHECK(runner.process(2).ok());
  auto out2 = runner.try_next(0);
  CHECK(out2.has_value());
  double conf2 = 0.0;
  CHECK(out2->Metadata("confidence", &conf2));
  std::cout << "  frame2 (bg):     conf=" << conf2 << "\n";
  CHECK(conf2 < 0.35);

  // Frame 3: all-zero corrupt frame -> rejected cleanly (exercises on_error: skip)
  CHECK(runner.add_input(0, MakeRgbFrame(160, 160, 0, false, 0, 0, 0)).ok());
  CHECK(!runner.process(3).ok());

  CHECK(runner.end_run().ok());

  // Run 2: verify clean multi-run BeginRun/EndRun reuse without recreating OrtSession.
  CHECK(runner.begin_run().ok());
  CHECK(runner.add_input(0, MakeRgbFrame(160, 160, 36, true, 245, 20, 20)).ok());
  CHECK(runner.process(10).ok());
  CHECK(runner.try_next(0).has_value());
  CHECK(runner.end_run().ok());
  CHECK(runner.shutdown().ok());
}

void TestDrawBoxesAndJsonSink(const std::filesystem::path& tmp_dir) {
  lmflow::Packet frame = MakeRgbFrame(64, 64, 20, false, 0, 0, 0);
  CHECK(frame.SetMetadata("confidence", 0.91) == LMFLOW_OK);
  CHECK(frame.SetMetadata("category", "person") == LMFLOW_OK);
  CHECK(frame.SetMetadata("num_detections", int64_t{1}) == LMFLOW_OK);
  CHECK(frame.SetMetadata("inference_ms", 1.25) == LMFLOW_OK);
  CHECK(frame.SetMetadata("detections_json",
                           R"([{"x1":0.25,"y1":0.25,"x2":0.75,"y2":0.75,"score":0.91,"class_id":0,"label":"person"}])") ==
         LMFLOW_OK);

  lmflow::KernelRunner draw("OnnxDrawBoxes", 1, 1);
  CHECK(draw.set_options_json(R"({"color_r":10,"color_g":240,"color_b":50,"thickness":2})").ok());
  CHECK(draw.initialize().ok());
  CHECK(draw.begin_run().ok());
  CHECK(draw.add_input(0, std::move(frame)).ok());
  CHECK(draw.process(7).ok());
  auto drawn = draw.try_next(0);
  CHECK(drawn.has_value());
  double conf = 0.0;
  CHECK(drawn->Metadata("confidence", &conf) && std::fabs(conf - 0.91) < 1e-6);

  // Check painted border pixel at (x1, y1) = (15, 15).
  LMFlowBuffer buf{};
  CHECK(drawn->AsBuffer(&buf));
  const auto* px = static_cast<const uint8_t*>(buf.data) + 15 * buf.strides[0] + 15 * buf.strides[1];
  CHECK(px[0] == 10 && px[1] == 240 && px[2] == 50);
  CHECK(draw.end_run().ok());
  CHECK(draw.shutdown().ok());

  // Feed annotated packet into OnnxJsonSink.
  const std::filesystem::path jsonl = tmp_dir / "sink_test.jsonl";
  lmflow::KernelRunner sink("OnnxJsonSink", 1, 0);
  const std::string sopts =
      std::string(R"({"branch":"high_conf","output_path":")") + jsonl.generic_string() + R"("})";
  CHECK(sink.set_options_json(sopts.c_str()).ok());
  CHECK(sink.initialize().ok());
  CHECK(sink.begin_run().ok());
  CHECK(sink.add_input(0, std::move(*drawn)).ok());
  CHECK(sink.process(7).ok());
  CHECK(sink.end_run().ok());
  CHECK(sink.shutdown().ok());

  std::ifstream ifs(jsonl);
  std::string line;
  CHECK(std::getline(ifs, line));
  CHECK(line.find("\"branch\":\"high_conf\"") != std::string::npos);
  CHECK(line.find("\"category\":\"person\"") != std::string::npos);
}

#if LMFLOW_ONNX_HAS_GPU_BUFFER
void TestGpuBufferZeroCopyInference(const std::string& model_path,
                                    const std::filesystem::path& tmp_dir) {
  lmflow::gpu::RegisterType();
  lmflow::KernelRunner runner("OnnxDetect", 1, 1);
  const std::string opts =
      std::string(R"({"model_path":")") + model_path +
      R"(","conf_threshold":0.25,"iou_threshold":0.45,"intra_op_threads":1,"fail_on_corrupt_frame":true})";
  CHECK(runner.set_options_json(opts.c_str()).ok());
  CHECK(runner.initialize().ok());
  CHECK(runner.begin_run().ok());

  constexpr int kH = 160;
  constexpr int kW = 160;
  struct MockGpuTensor {
    std::vector<float> nchw;
    int sync_waits = 0;
    int maps = 0;
    int unmaps = 0;
  };
  auto gpu_tensor = std::make_shared<MockGpuTensor>();
  gpu_tensor->nchw.resize(static_cast<size_t>(3 * kH * kW));
  const size_t plane = static_cast<size_t>(kH * kW);
  for (int y = 0; y < kH; ++y) {
    for (int x = 0; x < kW; ++x) {
      const bool in_box =
          (y >= kH / 4 && y < (kH * 3) / 4 && x >= kW / 4 && x < (kW * 3) / 4);
      const float r = (in_box ? 245.0f : 36.0f) / 255.0f;
      const float g = (in_box ? 20.0f : 36.0f) / 255.0f;
      const float b = (in_box ? 20.0f : 36.0f) / 255.0f;
      const size_t off = static_cast<size_t>(y) * kW + x;
      gpu_tensor->nchw[off] = r;
      gpu_tensor->nchw[plane + off] = g;
      gpu_tensor->nchw[2 * plane + off] = b;
    }
  }
  LMFlowGpuBuffer tdesc = lmflow::gpu::MakeDescriptor();
  tdesc.handle_kind = LMFLOW_GPU_HANDLE_HOST_BUFFER;
  tdesc.memory_space = LMFLOW_GPU_MEMORY_UNIFIED;
  tdesc.format = LMFLOW_GPU_FORMAT_TENSOR;
  tdesc.width = kW;
  tdesc.height = kH;
  tdesc.channels = 3;
  const int64_t tshape[4] = {1, 3, kH, kW};
  lmflow::gpu::SetTensorShape(tdesc, 4, tshape, LMFLOW_DTYPE_F32,
                              LMFLOW_GPU_LAYOUT_NCHW);
  tdesc.handle.host_buffer.ptr = gpu_tensor->nchw.data();
  tdesc.handle.host_buffer.size = tdesc.byte_size;
  tdesc.owner_ctx = gpu_tensor.get();
  tdesc.sync.kind = LMFLOW_GPU_SYNC_CALLBACK;
  tdesc.sync.sync_ctx = gpu_tensor.get();
  tdesc.sync.wait_fn = [](void* ctx, uint64_t) -> int {
    static_cast<MockGpuTensor*>(ctx)->sync_waits += 1;
    return LMFLOW_OK;
  };
  tdesc.host_map = [](void* ctx, void** p, size_t* n) -> int {
    auto* o = static_cast<MockGpuTensor*>(ctx);
    o->maps += 1;
    *p = o->nchw.data();
    *n = o->nchw.size() * sizeof(float);
    return LMFLOW_OK;
  };
  tdesc.host_unmap = [](void* ctx, void*) {
    auto* o = static_cast<MockGpuTensor*>(ctx);
    o->unmaps += 1;
  };

  CHECK(runner.add_input(0, lmflow::gpu::MakePacket(tdesc, gpu_tensor)).ok());
  CHECK(runner.process(100).ok());
  auto out_t = runner.try_next(0);
  CHECK(out_t.has_value());
  CHECK(gpu_tensor->sync_waits == 1 && gpu_tensor->maps == 1 && gpu_tensor->unmaps == 1);
  CHECK(lmflow::gpu::TryGet(*out_t) != nullptr);
  double conf_t = 0.0;
  const char* cat_t = nullptr;
  const char* src_t = nullptr;
  CHECK(out_t->Metadata("confidence", &conf_t) && conf_t >= 0.70);
  CHECK(out_t->Metadata("category", &cat_t) && std::string(cat_t) == "person");
  CHECK(out_t->Metadata("input_source", &src_t) &&
        std::string(src_t) == "gpu_tensor_zero_copy");
  const std::string src_t_str(src_t);

  const std::filesystem::path gpu_jsonl = tmp_dir / "gpu_sink_test.jsonl";
  lmflow::KernelRunner sink("OnnxJsonSink", 1, 0);
  const std::string sopts =
      std::string(R"({"branch":"gpu_zero_copy","output_path":")") +
      gpu_jsonl.generic_string() + R"("})";
  CHECK(sink.set_options_json(sopts.c_str()).ok());
  CHECK(sink.initialize().ok());
  CHECK(sink.begin_run().ok());
  CHECK(sink.add_input(0, std::move(*out_t)).ok());
  CHECK(sink.process(100).ok());
  CHECK(sink.end_run().ok());
  CHECK(sink.shutdown().ok());
  std::ifstream ifs(gpu_jsonl);
  std::string line;
  CHECK(std::getline(ifs, line));
  CHECK(line.find("\"input_source\":\"gpu_tensor_zero_copy\"") != std::string::npos);

  auto raw_rgb = std::make_shared<std::vector<uint8_t>>(static_cast<size_t>(kH * kW * 3), 36);
  for (int y = kH / 4; y < (kH * 3) / 4; ++y) {
    for (int x = kW / 4; x < (kW * 3) / 4; ++x) {
      uint8_t* px = raw_rgb->data() + (static_cast<size_t>(y) * kW + x) * 3;
      px[0] = 46;
      px[1] = 56;
      px[2] = 172;
    }
  }
  LMFlowGpuBuffer idesc = lmflow::gpu::MakeDescriptor();
  idesc.handle_kind = LMFLOW_GPU_HANDLE_HOST_BUFFER;
  idesc.memory_space = LMFLOW_GPU_MEMORY_HOST_PINNED;
  idesc.format = LMFLOW_GPU_FORMAT_RGB8;
  idesc.dtype = LMFLOW_DTYPE_U8;
  idesc.width = kW;
  idesc.height = kH;
  idesc.channels = 3;
  idesc.plane_count = 1;
  idesc.planes[0].stride = static_cast<uint32_t>(kW * 3);
  idesc.planes[0].height = kH;
  idesc.byte_size = raw_rgb->size();
  idesc.host_ptr = raw_rgb->data();
  idesc.handle.host_buffer.ptr = raw_rgb->data();
  idesc.handle.host_buffer.size = raw_rgb->size();
  CHECK(runner.add_input(0, lmflow::gpu::MakePacket(idesc, raw_rgb)).ok());
  CHECK(runner.process(101).ok());
  auto out_i = runner.try_next(0);
  CHECK(out_i.has_value());
  double conf_i = 0.0;
  const char* cat_i = nullptr;
  const char* src_i = nullptr;
  CHECK(out_i->Metadata("confidence", &conf_i) && conf_i >= 0.35 && conf_i < 0.70);
  CHECK(out_i->Metadata("category", &cat_i) && std::string(cat_i) == "vehicle");
  CHECK(out_i->Metadata("input_source", &src_i) &&
        std::string(src_i) == "gpu_image_mapped");

  CHECK(runner.end_run().ok());
  CHECK(runner.shutdown().ok());

  // Also verify OnnxInfer zero-copy LMFlowGpuBuffer tensor input + sync/map/unmap lifecycle.
  {
    const std::string multi_io = (tmp_dir / "tiny_multi_io.onnx").generic_string();
    lmflow::KernelRunner infer("OnnxInfer", 2, 2);
    const std::string iopts = std::string(R"({"model_path":")") + multi_io + R"("})";
    CHECK(infer.set_options_json(iopts.c_str()).ok());
    CHECK(infer.initialize().ok());
    CHECK(infer.begin_run().ok());

    auto gpu_a = std::make_shared<MockGpuTensor>();
    gpu_a->nchw = {10.0f, 20.0f, 30.0f, 40.0f};
    LMFlowGpuBuffer adesc = lmflow::gpu::MakeDescriptor();
    adesc.handle_kind = LMFLOW_GPU_HANDLE_HOST_BUFFER;
    adesc.memory_space = LMFLOW_GPU_MEMORY_UNIFIED;
    adesc.format = LMFLOW_GPU_FORMAT_TENSOR;
    const int64_t ashape[2] = {1, 4};
    lmflow::gpu::SetTensorShape(adesc, 2, ashape, LMFLOW_DTYPE_F32, LMFLOW_GPU_LAYOUT_UNKNOWN);
    adesc.handle.host_buffer.ptr = gpu_a->nchw.data();
    adesc.handle.host_buffer.size = adesc.byte_size;
    adesc.owner_ctx = gpu_a.get();
    adesc.sync.kind = LMFLOW_GPU_SYNC_CALLBACK;
    adesc.sync.sync_ctx = gpu_a.get();
    adesc.sync.wait_fn = [](void* ctx, uint64_t) -> int {
      static_cast<MockGpuTensor*>(ctx)->sync_waits += 1;
      return LMFLOW_OK;
    };
    adesc.host_map = [](void* ctx, void** p, size_t* n) -> int {
      auto* o = static_cast<MockGpuTensor*>(ctx);
      o->maps += 1;
      *p = o->nchw.data();
      *n = o->nchw.size() * sizeof(float);
      return LMFLOW_OK;
    };
    adesc.host_unmap = [](void* ctx, void*) {
      static_cast<MockGpuTensor*>(ctx)->unmaps += 1;
    };

    const int64_t bshape[2] = {1, 4};
    LMFlowBuffer bb{};
    auto bpkt = lmflow::Packet::NewBufferUninitialized(2, bshape, LMFLOW_DTYPE_F32, &bb);
    const float bvals[4] = {1.0f, 2.0f, 3.0f, 4.0f};
    std::memcpy(bb.data, bvals, sizeof(bvals));

    CHECK(infer.add_input(0, lmflow::gpu::MakePacket(adesc, gpu_a)).ok());
    CHECK(infer.add_input(1, std::move(bpkt)).ok());
    CHECK(infer.process(102).ok());
    CHECK(gpu_a->sync_waits == 1 && gpu_a->maps == 1 && gpu_a->unmaps == 1);

    auto out_sum = infer.try_next(0);
    auto out_diff = infer.try_next(1);
    CHECK(out_sum.has_value() && out_diff.has_value());
    LMFlowBuffer sb{}, db{};
    CHECK(out_sum->AsBuffer(&sb) && out_diff->AsBuffer(&db));
    const auto* sp = static_cast<const float*>(sb.data);
    const auto* dp = static_cast<const float*>(db.data);
    for (int i = 0; i < 4; ++i) {
      CHECK(std::fabs(sp[i] - (gpu_a->nchw[i] + bvals[i])) < 1e-5f);
      CHECK(std::fabs(dp[i] - 2.0f * (gpu_a->nchw[i] - bvals[i])) < 1e-5f);
    }
    CHECK(infer.end_run().ok());
    CHECK(infer.shutdown().ok());
  }

  std::cout << "  gpu_buffer: OnnxDetect(tensor=" << src_t_str
            << ", raw_rgb=" << src_i << ") + OnnxInfer(zero_copy) OK\n";
}
#endif

}  // namespace

lmflow::Packet MakeWarmForegroundImage(int h, int w, int channels) {
  const int64_t shape[3] = {h, w, channels};
  lmflow::Mat mat = lmflow::Mat::New(3, shape, LMFLOW_DTYPE_U8);
  {
    lmflow::MutableMatView v = mat.MutableView();
    auto* data = static_cast<uint8_t*>(v.data());
    for (int y = 0; y < h; ++y) {
      for (int x = 0; x < w; ++x) {
        const bool fg = (y >= h / 4 && y < (h * 3) / 4 && x >= w / 4 && x < (w * 3) / 4);
        uint8_t* px = data + (static_cast<size_t>(y) * static_cast<size_t>(w) + static_cast<size_t>(x)) *
                                 static_cast<size_t>(channels);
        px[0] = fg ? 232 : 28;
        px[1] = fg ? 178 : 42;
        px[2] = fg ? 128 : 88;
        if (channels == 4) px[3] = 255;
      }
    }
  }
  return mat.ToPacket();
}

void TestSegmentLifecycleAndPreprocessedTensor(const std::string& matting_model_path) {
  // 1. Fail-fast option validation.
  {
    lmflow::KernelRunner bad("OnnxSegment", 1, 1);
    CHECK(bad.set_options_json(R"({})").ok());
    CHECK(!bad.initialize().ok());
  }
  {
    lmflow::KernelRunner bad("OnnxSegment", 1, 1);
    const std::string opts = std::string(R"({"model_path":")") + matting_model_path +
                             R"(","std":[0.0,1.0,1.0]})";
    CHECK(bad.set_options_json(opts.c_str()).ok());
    CHECK(!bad.initialize().ok());
  }
  {
    lmflow::KernelRunner bad("OnnxSegment", 1, 1);
    const std::string opts = std::string(R"({"model_path":")") + matting_model_path +
                             R"(","activation":"invalid_act"})";
    CHECK(bad.set_options_json(opts.c_str()).ok());
    CHECK(!bad.initialize().ok());
  }

  // 2. Direct RGB + RGBA HWC U8 image input with resize-back to 120x160 + multi-run reuse.
  {
    lmflow::KernelRunner runner("OnnxSegment", 1, 1);
    const std::string opts =
        std::string(R"({"model_path":")") + matting_model_path +
        R"(","mean":[0.0,0.0,0.0],"std":[1.0,1.0,1.0],"normalize_minmax":true,"fail_on_corrupt_frame":true})";
    CHECK(runner.set_options_json(opts.c_str()).ok());
    CHECK(runner.initialize().ok());
    CHECK(runner.begin_run().ok());

    lmflow::Packet rgb = MakeWarmForegroundImage(120, 160, 3);
    CHECK(rgb.SetMetadata("frame_index", int64_t{42}) == LMFLOW_OK);
    CHECK(runner.add_input(0, std::move(rgb)).ok());
    CHECK(runner.process(0).ok());

    auto out = runner.try_next(0);
    CHECK(out.has_value());
    LMFlowBuffer buf{};
    CHECK(out->AsBuffer(&buf));
    CHECK(buf.ndim == 2 && buf.dtype == LMFLOW_DTYPE_U8);
    CHECK(buf.shape[0] == 120 && buf.shape[1] == 160);
    const auto* m = static_cast<const uint8_t*>(buf.data);
    // Center pixel is warm foreground; corner pixel is cool background.
    const uint8_t center_v = m[60 * 160 + 80];
    const uint8_t corner_v = m[2 * 160 + 2];
    CHECK(center_v >= 230);
    CHECK(corner_v <= 25);

    int64_t fidx = 0;
    double fg_ratio = 0.0;
    double infer_ms = -1.0;
    CHECK(out->Metadata("frame_index", &fidx) && fidx == 42);
    CHECK(out->Metadata("foreground_ratio", &fg_ratio) && fg_ratio > 0.15 && fg_ratio < 0.40);
    CHECK(out->Metadata("inference_ms", &infer_ms) && infer_ms >= 0.0);

    // RGBA 4-channel input works seamlessly too.
    CHECK(runner.add_input(0, MakeWarmForegroundImage(96, 128, 4)).ok());
    CHECK(runner.process(1).ok());
    auto out_rgba = runner.try_next(0);
    CHECK(out_rgba.has_value());
    LMFlowBuffer rgba_buf{};
    CHECK(out_rgba->AsBuffer(&rgba_buf));
    CHECK(rgba_buf.ndim == 2 && rgba_buf.shape[0] == 96 && rgba_buf.shape[1] == 128);
    const auto* m2 = static_cast<const uint8_t*>(rgba_buf.data);
    CHECK(m2[48 * 128 + 64] >= 230 && m2[1 * 128 + 1] <= 25);

    // All-zero corrupt frame rejected cleanly when fail_on_corrupt_frame=true.
    CHECK(runner.add_input(0, MakeRgbFrame(64, 64, 0, false, 0, 0, 0)).ok());
    CHECK(!runner.process(2).ok());

    CHECK(runner.end_run().ok());

    // Run 2: verify clean session reuse across BeginRun/EndRun.
    CHECK(runner.begin_run().ok());
    CHECK(runner.add_input(0, MakeWarmForegroundImage(80, 80, 3)).ok());
    CHECK(runner.process(10).ok());
    CHECK(runner.try_next(0).has_value());
    CHECK(runner.end_run().ok());
    CHECK(runner.shutdown().ok());
  }

  // 3. Pre-normalized 4D F32 NCHW tensor input (ImageToTensor output format) + F32 mask output.
  {
    lmflow::KernelRunner runner("OnnxSegment", 1, 1);
    const std::string opts =
        std::string(R"({"model_path":")") + matting_model_path +
        R"(","output_dtype":"f32","resize_to_input":false})";
    CHECK(runner.set_options_json(opts.c_str()).ok());
    CHECK(runner.initialize().ok());
    CHECK(runner.begin_run().ok());

    const int64_t tshape[4] = {1, 3, 64, 64};
    LMFlowBuffer tb{};
    lmflow::Packet tensor_pkt =
        lmflow::Packet::Adopt(lmflow_packet_new_buffer(4, tshape, LMFLOW_DTYPE_F32, 0, &tb));
    CHECK(tb.data != nullptr && tensor_pkt.AsBuffer(&tb));
    {
      auto* d = static_cast<float*>(tb.data);
      constexpr size_t plane = 64 * 64;
      for (int y = 0; y < 64; ++y) {
        for (int x = 0; x < 64; ++x) {
          const bool fg = (y >= 16 && y < 48 && x >= 16 && x < 48);
          const size_t idx = static_cast<size_t>(y) * 64 + static_cast<size_t>(x);
          d[idx] = (fg ? 232.0f : 28.0f) / 255.0f;
          d[plane + idx] = (fg ? 178.0f : 42.0f) / 255.0f;
          d[2 * plane + idx] = (fg ? 128.0f : 88.0f) / 255.0f;
        }
      }
    }
    CHECK(runner.add_input(0, std::move(tensor_pkt)).ok());
    CHECK(runner.process(0).ok());
    auto out = runner.try_next(0);
    CHECK(out.has_value());
    LMFlowBuffer buf{};
    CHECK(out->AsBuffer(&buf));
    CHECK(buf.ndim == 2 && buf.dtype == LMFLOW_DTYPE_F32);
    CHECK(buf.shape[0] == 64 && buf.shape[1] == 64);
    const auto* f = static_cast<const float*>(buf.data);
    CHECK(f[32 * 64 + 32] >= 0.90f);
    CHECK(f[2 * 64 + 2] <= 0.15f);
    CHECK(runner.end_run().ok());
    CHECK(runner.shutdown().ok());
  }

  std::cout << "  segment: RGB/RGBA/F32-tensor + validation + multi-run OK\n";
}

lmflow::Packet MakeRgbaColorFrame(int h, int w, uint8_t r, uint8_t g, uint8_t b, uint8_t a = 255) {
  const int64_t shape[3] = {h, w, 4};
  lmflow::Mat mat = lmflow::Mat::New(3, shape, LMFLOW_DTYPE_U8);
  {
    lmflow::MutableMatView mv = mat.MutableView();
    auto* data = static_cast<uint8_t*>(mv.data());
    for (int y = 0; y < h; ++y) {
      for (int x = 0; x < w; ++x) {
        const size_t idx = (static_cast<size_t>(y) * static_cast<size_t>(w) +
                            static_cast<size_t>(x)) * 4;
        data[idx + 0] = r;
        data[idx + 1] = g;
        data[idx + 2] = b;
        data[idx + 3] = a;
      }
    }
  }
  return mat.ToPacket();
}

lmflow::Packet MakeMulticlassColorImage(int h, int w) {
  const int64_t shape[3] = {h, w, 3};
  lmflow::Mat mat = lmflow::Mat::New(3, shape, LMFLOW_DTYPE_U8);
  {
    lmflow::MutableMatView mv = mat.MutableView();
    auto* data = static_cast<uint8_t*>(mv.data());
    for (int y = 0; y < h; ++y) {
      for (int x = 0; x < w; ++x) {
        uint8_t r = 20, g = 20, b = 20;
        if (y >= h / 4 && y < (3 * h) / 4) {
          if (x >= w / 8 && x < (3 * w) / 8) {
            r = 240; g = 20; b = 20;  // class 1
          } else if (x >= (5 * w) / 8 && x < (7 * w) / 8) {
            r = 20; g = 20; b = 240;  // class 2
          }
        }
        const size_t idx = (static_cast<size_t>(y) * static_cast<size_t>(w) +
                            static_cast<size_t>(x)) * 3;
        data[idx + 0] = r;
        data[idx + 1] = g;
        data[idx + 2] = b;
      }
    }
  }
  return mat.ToPacket();
}

lmflow::Packet MakeF32Buffer(const std::vector<int64_t>& shape,
                             const std::vector<float>& values) {
  LMFlowBuffer buf{};
  lmflow::Packet pkt = lmflow::Packet::NewBufferUninitialized(
      static_cast<int32_t>(shape.size()), shape.data(), LMFLOW_DTYPE_F32, &buf);
  CHECK(!pkt.IsEmpty() && buf.data != nullptr);
  std::memcpy(buf.data, values.data(), values.size() * sizeof(float));
  return pkt;
}

void TestExecutionProviders(const std::string& multi_io_path) {
  // 1. provider="auto" always succeeds (falls back to CPUExecutionProvider when no GPU EP).
  {
    lmflow::KernelRunner runner("OnnxInfer", 2, 2);
    const std::string opts =
        std::string(R"({"model_path":")") + multi_io_path +
        R"(","provider":"auto","graph_opt_level":"basic","provider_options":{"enable_mem_arena":true}})";
    CHECK(runner.set_options_json(opts.c_str()).ok());
    CHECK(runner.initialize().ok());
    CHECK(runner.begin_run().ok());
    CHECK(runner.add_input(0, MakeF32Buffer({1, 4}, {1.f, 2.f, 3.f, 4.f})).ok());
    CHECK(runner.add_input(1, MakeF32Buffer({1, 4}, {2.f, 2.f, 2.f, 2.f})).ok());
    CHECK(runner.process(0).ok());
    auto out0 = runner.try_next(0);
    CHECK(out0.has_value());
    const char* ep = nullptr;
    CHECK(out0->Metadata("execution_provider", &ep) && ep != nullptr && std::string(ep).size() > 0);
    CHECK(runner.end_run().ok());
    CHECK(runner.shutdown().ok());
  }

  // 2. Fallback list "cuda,cpu" succeeds cleanly even on CPU-only builds.
  {
    lmflow::KernelRunner runner("OnnxInfer", 2, 2);
    const std::string opts =
        std::string(R"({"model_path":")") + multi_io_path + R"(","provider":"cuda,cpu"})";
    CHECK(runner.set_options_json(opts.c_str()).ok());
    CHECK(runner.initialize().ok());
    CHECK(runner.shutdown().ok());
  }

  // 3. Single unavailable provider fails fast.
  {
    lmflow::KernelRunner runner("OnnxInfer", 2, 2);
    const std::string opts =
        std::string(R"({"model_path":")") + multi_io_path +
        R"(","provider":"nonexistent_ep_xyz"})";
    CHECK(runner.set_options_json(opts.c_str()).ok());
    CHECK(!runner.initialize().ok());
  }

  // 4. Invalid graph_opt_level and negative device_id fail fast.
  {
    lmflow::KernelRunner runner("OnnxInfer", 2, 2);
    const std::string opts =
        std::string(R"({"model_path":")") + multi_io_path +
        R"(","graph_opt_level":"invalid_level"})";
    CHECK(runner.set_options_json(opts.c_str()).ok());
    CHECK(!runner.initialize().ok());
  }
  {
    lmflow::KernelRunner runner("OnnxInfer", 2, 2);
    const std::string opts =
        std::string(R"({"model_path":")") + multi_io_path + R"(","device_id":-1})";
    CHECK(runner.set_options_json(opts.c_str()).ok());
    CHECK(!runner.initialize().ok());
  }

  // 5. If CUDA is not built into this ORT library, single provider="cuda" must fail fast.
  const auto avail = lmflow_onnx::detail::GetAvailableProviders(lmflow_onnx::detail::GetOrtApi());
  const bool has_cuda =
      std::find(avail.begin(), avail.end(), "CUDAExecutionProvider") != avail.end();
  if (!has_cuda) {
    lmflow::KernelRunner runner("OnnxInfer", 2, 2);
    const std::string opts =
        std::string(R"({"model_path":")") + multi_io_path + R"(","provider":"cuda"})";
    CHECK(runner.set_options_json(opts.c_str()).ok());
    CHECK(!runner.initialize().ok());
  }

  std::cout << "  providers: auto / fallback / fail-fast validation OK\n";
}

void TestOnnxInferMultiIOAndDtypes(const std::filesystem::path& asset_dir) {
  const std::string multi_io_path = (asset_dir / "tiny_multi_io.onnx").generic_string();
  const std::string i64_bool_path = (asset_dir / "tiny_i64_bool.onnx").generic_string();
  const std::string fp16_seg_path = (asset_dir / "tiny_fp16_seg.onnx").generic_string();

  // 1. Multi-input / multi-output + dynamic batch (B=1, B=3) + strided non-contiguous input + metadata forwarding.
  {
    lmflow::KernelRunner runner("OnnxInfer", 2, 2);
    const std::string opts = std::string(R"({"model_path":")") + multi_io_path + R"("})";
    CHECK(runner.set_options_json(opts.c_str()).ok());
    CHECK(runner.initialize().ok());
    CHECK(runner.begin_run().ok());

    // Batch 1 (contiguous zero-copy fast path)
    auto pa = MakeF32Buffer({1, 4}, {1.f, 2.f, 3.f, 4.f});
    CHECK(pa.SetMetadata("trace_id", int64_t{99}) == LMFLOW_OK);
    auto pb = MakeF32Buffer({1, 4}, {10.f, 20.f, 30.f, 40.f});
    CHECK(runner.add_input(0, std::move(pa)).ok());
    CHECK(runner.add_input(1, std::move(pb)).ok());
    CHECK(runner.process(10).ok());

    auto out_sum = runner.try_next(0);
    auto out_diff = runner.try_next(1);
    CHECK(out_sum.has_value() && out_diff.has_value());
    int64_t trace_id = 0;
    const char* out0_name = nullptr;
    const char* out1_name = nullptr;
    CHECK(out_sum->Metadata("trace_id", &trace_id) && trace_id == 99);
    CHECK(out_sum->Metadata("onnx_output_name", &out0_name) && std::string(out0_name) == "sum");
    CHECK(out_diff->Metadata("onnx_output_name", &out1_name) && std::string(out1_name) == "scaled_diff");

    LMFlowBuffer b0{}, b1{};
    CHECK(out_sum->AsBuffer(&b0) && out_diff->AsBuffer(&b1));
    CHECK(b0.ndim == 2 && b0.shape[0] == 1 && b0.shape[1] == 4 && b0.dtype == LMFLOW_DTYPE_F32);
    const auto* s0 = static_cast<const float*>(b0.data);
    const auto* d0 = static_cast<const float*>(b1.data);
    CHECK(std::fabs(s0[0] - 11.f) < 1e-5f && std::fabs(s0[3] - 44.f) < 1e-5f);
    CHECK(std::fabs(d0[0] - (-18.f)) < 1e-5f && std::fabs(d0[3] - (-72.f)) < 1e-5f);

    // Batch 3 (dynamic batch dim)
    CHECK(runner.add_input(0, MakeF32Buffer({3, 4}, {
        1.f, 2.f, 3.f, 4.f,
        5.f, 6.f, 7.f, 8.f,
        9.f, 10.f, 11.f, 12.f})).ok());
    CHECK(runner.add_input(1, MakeF32Buffer({3, 4}, {
        1.f, 1.f, 1.f, 1.f,
        2.f, 2.f, 2.f, 2.f,
        3.f, 3.f, 3.f, 3.f})).ok());
    CHECK(runner.process(20).ok());
    auto out_sum3 = runner.try_next(0);
    auto out_diff3 = runner.try_next(1);
    CHECK(out_sum3.has_value() && out_diff3.has_value());
    CHECK(out_sum3->AsBuffer(&b0) && b0.shape[0] == 3 && b0.shape[1] == 4);
    const auto* s3 = static_cast<const float*>(b0.data);
    CHECK(std::fabs(s3[8] - 12.f) < 1e-5f && std::fabs(s3[11] - 15.f) < 1e-5f);

    // Non-contiguous strided [2, 4] view into [2, 8] array (row stride = 32 bytes)
    auto* backing = new std::vector<float>({
        10.f, 20.f, 30.f, 40.f, 999.f, 999.f, 999.f, 999.f,
        50.f, 60.f, 70.f, 80.f, 888.f, 888.f, 888.f, 888.f,
    });
    LMFlowBuffer strided_desc{};
    strided_desc.data = backing->data();
    strided_desc.ndim = 2;
    strided_desc.shape[0] = 2;
    strided_desc.shape[1] = 4;
    strided_desc.strides[0] = 8 * static_cast<int64_t>(sizeof(float));
    strided_desc.strides[1] = static_cast<int64_t>(sizeof(float));
    strided_desc.dtype = LMFLOW_DTYPE_F32;
    strided_desc.device = LMFLOW_DEVICE_CPU;
    lmflow::Packet strided_a = lmflow::Packet::AdoptBuffer(
        strided_desc,
        [](void* ctx) { delete static_cast<std::vector<float>*>(ctx); },
        backing);
    CHECK(runner.add_input(0, std::move(strided_a)).ok());
    CHECK(runner.add_input(1, MakeF32Buffer({2, 4}, {
        1.f, 2.f, 3.f, 4.f,
        5.f, 6.f, 7.f, 8.f})).ok());
    CHECK(runner.process(30).ok());
    auto out_strided = runner.try_next(0);
    CHECK(out_strided.has_value() && out_strided->AsBuffer(&b0));
    const auto* ss = static_cast<const float*>(b0.data);
    CHECK(std::fabs(ss[0] - 11.f) < 1e-5f && std::fabs(ss[4] - 55.f) < 1e-5f &&
          std::fabs(ss[7] - 88.f) < 1e-5f);

    CHECK(runner.end_run().ok());
    CHECK(runner.shutdown().ok());
  }

  // 2. Explicit input_names (swapped order) + subset output_names (1 of 2 outputs).
  {
    lmflow::KernelRunner runner("OnnxInfer", 2, 1);
    const std::string opts =
        std::string(R"({"model_path":")") + multi_io_path +
        R"(","input_names":["b","a"],"output_names":["scaled_diff"]})";
    CHECK(runner.set_options_json(opts.c_str()).ok());
    CHECK(runner.initialize().ok());
    CHECK(runner.begin_run().ok());
    // Port 0 -> b = [1, 2, 3, 4], Port 1 -> a = [10, 20, 30, 40]
    // scaled_diff = 2 * (a - b) = [18, 36, 54, 72]
    CHECK(runner.add_input(0, MakeF32Buffer({1, 4}, {1.f, 2.f, 3.f, 4.f})).ok());
    CHECK(runner.add_input(1, MakeF32Buffer({1, 4}, {10.f, 20.f, 30.f, 40.f})).ok());
    CHECK(runner.process(0).ok());
    auto out = runner.try_next(0);
    CHECK(out.has_value());
    LMFlowBuffer b{};
    CHECK(out->AsBuffer(&b));
    const auto* d = static_cast<const float*>(b.data);
    CHECK(std::fabs(d[0] - 18.f) < 1e-5f && std::fabs(d[3] - 72.f) < 1e-5f);
    CHECK(runner.end_run().ok());
    CHECK(runner.shutdown().ok());
  }

  // 3. Explicit input_map / output_map by port index.
  {
    lmflow::KernelRunner runner("OnnxInfer", 2, 1);
    const std::string opts =
        std::string(R"({"model_path":")") + multi_io_path +
        R"(","input_map":{"0":"b","1":"a"},"output_map":{"0":"sum"}})";
    CHECK(runner.set_options_json(opts.c_str()).ok());
    CHECK(runner.initialize().ok());
    CHECK(runner.begin_run().ok());
    CHECK(runner.add_input(0, MakeF32Buffer({1, 4}, {2.f, 3.f, 4.f, 5.f})).ok());
    CHECK(runner.add_input(1, MakeF32Buffer({1, 4}, {8.f, 7.f, 6.f, 5.f})).ok());
    CHECK(runner.process(0).ok());
    auto out = runner.try_next(0);
    CHECK(out.has_value());
    LMFlowBuffer b{};
    CHECK(out->AsBuffer(&b));
    const auto* d = static_cast<const float*>(b.data);
    CHECK(std::fabs(d[0] - 10.f) < 1e-5f && std::fabs(d[3] - 10.f) < 1e-5f);
    CHECK(runner.end_run().ok());
    CHECK(runner.shutdown().ok());
  }

  // 4. INT64 + BOOL (LMFLOW_DTYPE_U8 <-> ONNX BOOL) round-trip.
  {
    lmflow::KernelRunner runner("OnnxInfer", 2, 2);
    const std::string opts = std::string(R"({"model_path":")") + i64_bool_path + R"("})";
    CHECK(runner.set_options_json(opts.c_str()).ok());
    CHECK(runner.initialize().ok());
    CHECK(runner.begin_run().ok());

    const int64_t shape[2] = {2, 3};
    LMFlowBuffer tok_buf{}, msk_buf{};
    lmflow::Packet tok_pkt = lmflow::Packet::NewBufferUninitialized(2, shape, LMFLOW_DTYPE_I64, &tok_buf);
    lmflow::Packet msk_pkt = lmflow::Packet::NewBufferUninitialized(2, shape, LMFLOW_DTYPE_U8, &msk_buf);
    const int64_t tok_vals[6] = {-5, 0, 7, 12, -3, 9};
    const uint8_t msk_vals[6] = {1, 1, 1, 0, 1, 255};  // 255 normalized to true (1)
    std::memcpy(tok_buf.data, tok_vals, sizeof(tok_vals));
    std::memcpy(msk_buf.data, msk_vals, sizeof(msk_vals));

    CHECK(runner.add_input(0, std::move(tok_pkt)).ok());
    CHECK(runner.add_input(1, std::move(msk_pkt)).ok());
    CHECK(runner.process(0).ok());

    auto out_tok = runner.try_next(0);
    auto out_pos = runner.try_next(1);
    CHECK(out_tok.has_value() && out_pos.has_value());
    LMFlowBuffer b_tok{}, b_pos{};
    CHECK(out_tok->AsBuffer(&b_tok) && out_pos->AsBuffer(&b_pos));
    CHECK(b_tok.dtype == LMFLOW_DTYPE_I64 && b_pos.dtype == LMFLOW_DTYPE_U8);
    const auto* got_tok = static_cast<const int64_t*>(b_tok.data);
    const auto* got_pos = static_cast<const uint8_t*>(b_pos.data);
    const int64_t exp_tok[6] = {-5, 0, 7, 0, -3, 9};
    const uint8_t exp_pos[6] = {0, 0, 1, 0, 0, 1};
    for (int i = 0; i < 6; ++i) {
      CHECK(got_tok[i] == exp_tok[i]);
      CHECK(got_pos[i] == exp_pos[i]);
    }
    CHECK(runner.end_run().ok());
    CHECK(runner.shutdown().ok());
  }

  // 5. FLOAT16 (LMFLOW_DTYPE_F16) + auto_batch=true ([3, 16, 16] -> [1, 3, 16, 16]).
  {
    lmflow::KernelRunner runner("OnnxInfer", 1, 1);
    const std::string opts =
        std::string(R"({"model_path":")") + fp16_seg_path + R"(","auto_batch":true})";
    CHECK(runner.set_options_json(opts.c_str()).ok());
    CHECK(runner.initialize().ok());
    CHECK(runner.begin_run().ok());

    const int64_t shape[3] = {3, 16, 16};
    LMFlowBuffer tb{};
    lmflow::Packet f16_pkt = lmflow::Packet::NewBufferUninitialized(3, shape, LMFLOW_DTYPE_F16, &tb);
    auto* d = static_cast<uint16_t*>(tb.data);
    constexpr size_t plane = 16 * 16;
    for (int y = 0; y < 16; ++y) {
      for (int x = 0; x < 16; ++x) {
        const bool fg = (y >= 4 && y < 12 && x >= 4 && x < 12);
        const size_t idx = static_cast<size_t>(y) * 16 + static_cast<size_t>(x);
        d[idx] = lmflow_onnx::detail::Float32ToFloat16Bits(fg ? 0.92f : 0.10f);
        d[plane + idx] = lmflow_onnx::detail::Float32ToFloat16Bits(fg ? 0.70f : 0.16f);
        d[2 * plane + idx] = lmflow_onnx::detail::Float32ToFloat16Bits(fg ? 0.45f : 0.35f);
      }
    }
    CHECK(runner.add_input(0, std::move(f16_pkt)).ok());
    CHECK(runner.process(0).ok());

    auto out = runner.try_next(0);
    CHECK(out.has_value());
    LMFlowBuffer ob{};
    CHECK(out->AsBuffer(&ob));
    CHECK(ob.ndim == 4 && ob.dtype == LMFLOW_DTYPE_F16);
    CHECK(ob.shape[0] == 1 && ob.shape[1] == 1 && ob.shape[2] == 16 && ob.shape[3] == 16);
    const auto* out16 = static_cast<const uint16_t*>(ob.data);
    const float center = lmflow_onnx::detail::Float16BitsToFloat32(out16[8 * 16 + 8]);
    const float corner = lmflow_onnx::detail::Float16BitsToFloat32(out16[0]);
    CHECK(center >= 0.85f && corner <= 0.20f);
    CHECK(runner.end_run().ok());
    CHECK(runner.shutdown().ok());
  }

  // 6. Fail-fast config & runtime validation.
  {
    // Both input_names and input_map -> fail
    lmflow::KernelRunner r1("OnnxInfer", 2, 2);
    const std::string o1 = std::string(R"({"model_path":")") + multi_io_path +
                           R"(","input_names":["a","b"],"input_map":{"0":"a","1":"b"}})";
    CHECK(r1.set_options_json(o1.c_str()).ok());
    CHECK(!r1.initialize().ok());

    // Wrong input port count (1 port on 2-input model) -> fail
    lmflow::KernelRunner r2("OnnxInfer", 1, 2);
    const std::string o2 = std::string(R"({"model_path":")") + multi_io_path + R"("})";
    CHECK(r2.set_options_json(o2.c_str()).ok());
    CHECK(!r2.initialize().ok());

    // Nonexistent output tensor name -> fail
    lmflow::KernelRunner r3("OnnxInfer", 2, 1);
    const std::string o3 = std::string(R"({"model_path":")") + multi_io_path +
                           R"(","output_names":["does_not_exist"]})";
    CHECK(r3.set_options_json(o3.c_str()).ok());
    CHECK(!r3.initialize().ok());

    // Runtime dtype mismatch (I32 fed to F32 input) & static shape mismatch ([1, 5] vs [batch, 4])
    lmflow::KernelRunner r4("OnnxInfer", 2, 2);
    CHECK(r4.set_options_json(o2.c_str()).ok());
    CHECK(r4.initialize().ok());
    CHECK(r4.begin_run().ok());
    const int64_t bad_shape[2] = {1, 4};
    LMFlowBuffer ib{};
    auto i32_pkt = lmflow::Packet::NewBuffer(2, bad_shape, LMFLOW_DTYPE_I32, &ib);
    CHECK(r4.add_input(0, std::move(i32_pkt)).ok());
    CHECK(r4.add_input(1, MakeF32Buffer({1, 4}, {1.f, 2.f, 3.f, 4.f})).ok());
    CHECK(!r4.process(0).ok());

    CHECK(r4.add_input(0, MakeF32Buffer({1, 5}, {1.f, 2.f, 3.f, 4.f, 5.f})).ok());
    CHECK(r4.add_input(1, MakeF32Buffer({1, 4}, {1.f, 2.f, 3.f, 4.f})).ok());
    CHECK(!r4.process(1).ok());
    CHECK(r4.end_run().ok());
    CHECK(r4.shutdown().ok());
  }

  std::cout << "  infer: multi-I/O + dynamic batch + strided + names/map + i64/bool + f16/auto_batch OK\n";
}

void TestSegmentFp16AndArgmax(const std::filesystem::path& asset_dir) {
  const std::string fp16_seg_path = (asset_dir / "tiny_fp16_seg.onnx").generic_string();
  const std::string multiclass_path = (asset_dir / "tiny_multiclass_seg.onnx").generic_string();

  // 1. FP16 segmentation model fed directly with U8 RGB image AND with 4D F16 tensor.
  {
    lmflow::KernelRunner runner("OnnxSegment", 1, 1);
    const std::string opts =
        std::string(R"({"model_path":")") + fp16_seg_path +
        R"(","provider":"auto","mean":[0,0,0],"std":[1,1,1],"resize_to_input":true,"output_dtype":"u8"})";
    CHECK(runner.set_options_json(opts.c_str()).ok());
    CHECK(runner.initialize().ok());
    CHECK(runner.begin_run().ok());

    CHECK(runner.add_input(0, MakeWarmForegroundImage(48, 64, 3)).ok());
    CHECK(runner.process(0).ok());
    auto out = runner.try_next(0);
    CHECK(out.has_value());
    LMFlowBuffer buf{};
    CHECK(out->AsBuffer(&buf));
    CHECK(buf.ndim == 2 && buf.dtype == LMFLOW_DTYPE_U8);
    CHECK(buf.shape[0] == 48 && buf.shape[1] == 64);
    const auto* p = static_cast<const uint8_t*>(buf.data);
    CHECK(p[24 * 64 + 32] >= 210);
    CHECK(p[2 * 64 + 2] <= 45);
    const char* ep = nullptr;
    CHECK(out->Metadata("execution_provider", &ep) && ep != nullptr);

    // Also feed a pre-normalized 4D F16 tensor ([1, 3, 16, 16]) directly into the FP16 model.
    const int64_t f16_shape[4] = {1, 3, 16, 16};
    LMFlowBuffer f16b{};
    lmflow::Packet f16_pkt =
        lmflow::Packet::NewBufferUninitialized(4, f16_shape, LMFLOW_DTYPE_F16, &f16b);
    auto* f16d = static_cast<uint16_t*>(f16b.data);
    constexpr size_t kPlane = 16 * 16;
    for (int y = 0; y < 16; ++y) {
      for (int x = 0; x < 16; ++x) {
        const bool fg = (y >= 4 && y < 12 && x >= 4 && x < 12);
        const size_t idx = static_cast<size_t>(y) * 16 + static_cast<size_t>(x);
        f16d[idx] = lmflow_onnx::detail::Float32ToFloat16Bits(fg ? 0.91f : 0.11f);
        f16d[kPlane + idx] = lmflow_onnx::detail::Float32ToFloat16Bits(fg ? 0.70f : 0.16f);
        f16d[2 * kPlane + idx] = lmflow_onnx::detail::Float32ToFloat16Bits(fg ? 0.50f : 0.35f);
      }
    }
    CHECK(runner.add_input(0, std::move(f16_pkt)).ok());
    CHECK(runner.process(1).ok());
    auto out_f16 = runner.try_next(0);
    CHECK(out_f16.has_value());
    LMFlowBuffer out_f16_buf{};
    CHECK(out_f16->AsBuffer(&out_f16_buf));
    CHECK(out_f16_buf.ndim == 2 && out_f16_buf.dtype == LMFLOW_DTYPE_U8);
    CHECK(out_f16_buf.shape[0] == 16 && out_f16_buf.shape[1] == 16);
    const auto* pf16 = static_cast<const uint8_t*>(out_f16_buf.data);
    CHECK(pf16[8 * 16 + 8] >= 210);
    CHECK(pf16[1 * 16 + 1] <= 45);

    CHECK(runner.end_run().ok());
    CHECK(runner.shutdown().ok());
  }

  // 2. Multi-class semantic segmentation argmax mode (U8 & I32 + nearest-neighbor resize).
  {
    lmflow::KernelRunner runner("OnnxSegment", 1, 1);
    const std::string opts =
        std::string(R"({"model_path":")") + multiclass_path +
        R"(","output_mode":"argmax","output_dtype":"u8","mean":[0,0,0],"std":[1,1,1],"resize_to_input":true})";
    CHECK(runner.set_options_json(opts.c_str()).ok());
    CHECK(runner.initialize().ok());
    CHECK(runner.begin_run().ok());

    CHECK(runner.add_input(0, MakeMulticlassColorImage(64, 96)).ok());
    CHECK(runner.process(0).ok());
    auto out = runner.try_next(0);
    CHECK(out.has_value());
    LMFlowBuffer buf{};
    CHECK(out->AsBuffer(&buf));
    CHECK(buf.ndim == 2 && buf.dtype == LMFLOW_DTYPE_U8);
    CHECK(buf.shape[0] == 64 && buf.shape[1] == 96);

    const auto* cls = static_cast<const uint8_t*>(buf.data);
    // Corner = class 0, left block center = class 1 (red), right block center = class 2 (blue)
    CHECK(cls[2 * 96 + 2] == 0);
    CHECK(cls[32 * 96 + 24] == 1);
    CHECK(cls[32 * 96 + 72] == 2);
    for (int i = 0; i < 64 * 96; ++i) {
      CHECK(cls[i] <= 2);  // nearest-neighbor never produces invalid blended IDs
    }
    int64_t num_classes = 0;
    const char* mode = nullptr;
    CHECK(out->Metadata("num_classes", &num_classes) && num_classes == 3);
    CHECK(out->Metadata("output_mode", &mode) && std::string(mode) == "argmax");
    CHECK(runner.end_run().ok());
    CHECK(runner.shutdown().ok());
  }

  // 3. Argmax I32 output + invalid mode/dtype fail-fast checks.
  {
    lmflow::KernelRunner runner("OnnxSegment", 1, 1);
    const std::string opts =
        std::string(R"({"model_path":")") + multiclass_path +
        R"(","output_mode":"argmax","output_dtype":"i32","mean":[0,0,0],"std":[1,1,1],"resize_to_input":false})";
    CHECK(runner.set_options_json(opts.c_str()).ok());
    CHECK(runner.initialize().ok());
    CHECK(runner.begin_run().ok());
    CHECK(runner.add_input(0, MakeMulticlassColorImage(32, 32)).ok());
    CHECK(runner.process(0).ok());
    auto out = runner.try_next(0);
    CHECK(out.has_value());
    LMFlowBuffer buf{};
    CHECK(out->AsBuffer(&buf));
    CHECK(buf.ndim == 2 && buf.dtype == LMFLOW_DTYPE_I32 && buf.shape[0] == 16 && buf.shape[1] == 16);
    const auto* cls = static_cast<const int32_t*>(buf.data);
    CHECK(cls[0] == 0 && cls[8 * 16 + 4] == 1 && cls[8 * 16 + 12] == 2);
    CHECK(runner.end_run().ok());
    CHECK(runner.shutdown().ok());

    lmflow::KernelRunner bad1("OnnxSegment", 1, 1);
    const std::string o_bad1 = std::string(R"({"model_path":")") + multiclass_path +
                               R"(","output_mode":"argmax","output_dtype":"f32"})";
    CHECK(bad1.set_options_json(o_bad1.c_str()).ok());
    CHECK(!bad1.initialize().ok());

    lmflow::KernelRunner bad2("OnnxSegment", 1, 1);
    const std::string o_bad2 = std::string(R"({"model_path":")") + multiclass_path +
                               R"(","output_mode":"probability","output_dtype":"i32"})";
    CHECK(bad2.set_options_json(o_bad2.c_str()).ok());
    CHECK(!bad2.initialize().ok());
  }

  std::cout << "  segment: FP16 I/O + multi-class argmax (u8/i32) OK\n";
}

void TestDetectRgbaNormAndYoloV5(const std::string& grid_model_path,
                                 const std::filesystem::path& asset_dir) {
  const std::string yolov5_path = (asset_dir / "tiny_yolov5_head.onnx").generic_string();

  // 1. RGBA 4-channel input accepted on existing detector + execution_provider metadata attached.
  {
    lmflow::KernelRunner runner("OnnxDetect", 1, 1);
    const std::string opts =
        std::string(R"({"model_path":")") + grid_model_path + R"(","provider":"auto"})";
    CHECK(runner.set_options_json(opts.c_str()).ok());
    CHECK(runner.initialize().ok());
    CHECK(runner.begin_run().ok());
    CHECK(runner.add_input(0, MakeRgbaColorFrame(160, 160, 235, 30, 30, 255)).ok());
    CHECK(runner.process(0).ok());
    auto out = runner.try_next(0);
    CHECK(out.has_value());
    double conf = 0.0;
    const char* ep = nullptr;
    CHECK(out->Metadata("confidence", &conf) && conf >= 0.70);
    CHECK(out->Metadata("execution_provider", &ep) && ep != nullptr);
    CHECK(runner.end_run().ok());
    CHECK(runner.shutdown().ok());
  }

  // 2. YOLOv5 format [1, A, 5+C] + RGBA + swap_rb verification.
  {
    // Red RGBA image -> detects class 0 ("person") with high confidence.
    lmflow::KernelRunner runner("OnnxDetect", 1, 1);
    const std::string opts =
        std::string(R"({"model_path":")") + yolov5_path +
        R"(","output_format":"yolov5","conf_threshold":0.25})";
    CHECK(runner.set_options_json(opts.c_str()).ok());
    CHECK(runner.initialize().ok());
    CHECK(runner.begin_run().ok());

    CHECK(runner.add_input(0, MakeRgbaColorFrame(64, 64, 245, 20, 20)).ok());
    CHECK(runner.process(0).ok());
    auto out_red = runner.try_next(0);
    CHECK(out_red.has_value());
    double conf_red = 0.0;
    int64_t ndet_red = 0;
    const char* cat_red = nullptr;
    CHECK(out_red->Metadata("confidence", &conf_red) && conf_red >= 0.85);
    CHECK(out_red->Metadata("num_detections", &ndet_red) && ndet_red == 1);
    CHECK(out_red->Metadata("category", &cat_red) && std::string(cat_red) == "person");

    // Blue RGBA image without swap_rb -> 0 detections.
    CHECK(runner.add_input(0, MakeRgbaColorFrame(64, 64, 20, 20, 245)).ok());
    CHECK(runner.process(1).ok());
    auto out_blue = runner.try_next(0);
    CHECK(out_blue.has_value());
    int64_t ndet_blue = -1;
    CHECK(out_blue->Metadata("num_detections", &ndet_blue) && ndet_blue == 0);
    CHECK(runner.end_run().ok());
    CHECK(runner.shutdown().ok());

    // Same Blue RGBA image WITH swap_rb=true -> red & blue swapped -> detects "person"!
    lmflow::KernelRunner runner_swap("OnnxDetect", 1, 1);
    const std::string opts_swap =
        std::string(R"({"model_path":")") + yolov5_path +
        R"(","output_format":"yolov5","conf_threshold":0.25,"swap_rb":true})";
    CHECK(runner_swap.set_options_json(opts_swap.c_str()).ok());
    CHECK(runner_swap.initialize().ok());
    CHECK(runner_swap.begin_run().ok());
    CHECK(runner_swap.add_input(0, MakeRgbaColorFrame(64, 64, 20, 20, 245)).ok());
    CHECK(runner_swap.process(0).ok());
    auto out_swapped = runner_swap.try_next(0);
    CHECK(out_swapped.has_value());
    double conf_swap = 0.0;
    int64_t ndet_swap = 0;
    CHECK(out_swapped->Metadata("confidence", &conf_swap) && conf_swap >= 0.85);
    CHECK(out_swapped->Metadata("num_detections", &ndet_swap) && ndet_swap == 1);
    CHECK(runner_swap.end_run().ok());
    CHECK(runner_swap.shutdown().ok());
  }

  std::cout << "  detect: RGBA + YOLOv5 + swap_rb + execution_provider OK\n";
}

int main(int argc, char** argv) {
  if (argc < 2) {
    std::cerr << "usage: onnx_plugin_test <path-to-tiny_vision_detector.onnx> [path-to-tiny_matting_net.onnx]\n";
    return 2;
  }
  const std::string model_path = std::filesystem::path(argv[1]).generic_string();
  const std::filesystem::path asset_dir = std::filesystem::path(model_path).parent_path();
  const std::string matting_model_path =
      argc >= 3 ? std::filesystem::path(argv[2]).generic_string()
                : (asset_dir / "tiny_matting_net.onnx").generic_string();
  TestDetectLifecycleAndConfidenceTiers(model_path);
  TestDrawBoxesAndJsonSink(asset_dir);
  TestSegmentLifecycleAndPreprocessedTensor(matting_model_path);
  TestExecutionProviders((asset_dir / "tiny_multi_io.onnx").generic_string());
  TestOnnxInferMultiIOAndDtypes(asset_dir);
  TestSegmentFp16AndArgmax(asset_dir);
  TestDetectRgbaNormAndYoloV5(model_path, asset_dir);
#if LMFLOW_ONNX_HAS_GPU_BUFFER
  TestGpuBufferZeroCopyInference(model_path, asset_dir);
#endif
  std::cout << "onnx_plugin_test: all assertions passed\n";
  return 0;
}
