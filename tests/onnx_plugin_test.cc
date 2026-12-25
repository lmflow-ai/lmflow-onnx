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
#include "onnx_json_sink.hpp"
#include "onnx_segment.hpp"

namespace lmflow_onnx {
LMFLOW_REGISTER_KERNEL(OnnxDetect);
LMFLOW_REGISTER_KERNEL(OnnxDrawBoxes);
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
  std::cout << "  gpu_buffer: tensor(conf=" << conf_t << ", src=" << src_t_str
            << ") + raw_rgb(conf=" << conf_i << ", src=" << src_i << ") OK\n";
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
#if LMFLOW_ONNX_HAS_GPU_BUFFER
  TestGpuBufferZeroCopyInference(model_path, asset_dir);
#endif
  std::cout << "onnx_plugin_test: all assertions passed\n";
  return 0;
}
