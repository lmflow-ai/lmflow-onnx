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

namespace lmflow_onnx {
LMFLOW_REGISTER_KERNEL(OnnxDetect);
LMFLOW_REGISTER_KERNEL(OnnxDrawBoxes);
LMFLOW_REGISTER_KERNEL(OnnxJsonSink);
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
      std::string(R"({"branch":"high_conf","output_path":")") + jsonl.string() + R"("})";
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

}  // namespace

int main(int argc, char** argv) {
  if (argc < 2) {
    std::cerr << "usage: onnx_plugin_test <path-to-tiny_vision_detector.onnx>\n";
    return 2;
  }
  const std::string model_path = argv[1];
  TestDetectLifecycleAndConfidenceTiers(model_path);
  TestDrawBoxesAndJsonSink(std::filesystem::path(model_path).parent_path());
  std::cout << "onnx_plugin_test: all assertions passed\n";
  return 0;
}
