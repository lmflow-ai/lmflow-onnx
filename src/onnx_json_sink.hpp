#ifndef LMFLOW_ONNX_JSON_SINK_HPP_
#define LMFLOW_ONNX_JSON_SINK_HPP_

#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <sstream>
#include <string>

#include <lmflow/flow.hpp>

namespace lmflow_onnx {

class OnnxJsonSink : public lmflow::Kernel {
 public:
  static void GetContract(lmflow::Contract& c) {
    // Reads packet metadata only; accepts both Buffer and lmflow.gpu.Buffer.
    c.InputSetAny(0);
  }

  lmflow::Status Initialize(lmflow::Context& cc) override {
    branch_ = cc.OptionStr("branch", "default");
    output_path_ = cc.OptionStr("output_path", "");
    return lmflow::Status::Ok();
  }

  lmflow::Status BeginRun(lmflow::Context& cc) override {
    frames_ = 0;
    detections_ = 0;
    total_infer_ms_ = 0.0;
    if (!output_path_.empty()) {
      const std::filesystem::path p(output_path_);
      if (!p.parent_path().empty()) {
        std::error_code ec;
        std::filesystem::create_directories(p.parent_path(), ec);
        if (ec) {
          return cc.Fail(("OnnxJsonSink: cannot create parent dir: " + ec.message()).c_str());
        }
      }
      ofs_.open(output_path_, std::ios::out | std::ios::trunc);
      if (!ofs_.is_open()) {
        return cc.Fail(("OnnxJsonSink: cannot open output_path: " + output_path_).c_str());
      }
    }
    return lmflow::Status::Ok();
  }

  lmflow::Status Process(lmflow::Context& cc) override {
    const lmflow::Packet pkt = cc.Input(0);
    double confidence = 0.0;
    std::string category = "none";
    std::string input_source;
    const char* category_ptr = nullptr;
    const char* input_source_ptr = nullptr;
    int64_t num_det = 0;
    double infer_ms = 0.0;
    (void)pkt.Metadata("confidence", &confidence);
    if (pkt.Metadata("category", &category_ptr) && category_ptr) {
      category = category_ptr;
    }
    (void)pkt.Metadata("num_detections", &num_det);
    (void)pkt.Metadata("inference_ms", &infer_ms);
    if (pkt.Metadata("input_source", &input_source_ptr) && input_source_ptr) {
      input_source = input_source_ptr;
    }

    ++frames_;
    detections_ += num_det;
    total_infer_ms_ += infer_ms;
    cc.CounterAdd("sink.frames", 1);
    if (num_det > 0) cc.CounterAdd("sink.detections", num_det);

    if (ofs_.is_open()) {
      ofs_ << std::fixed << std::setprecision(4)
           << "{\"ts\":" << cc.InputTimestamp()
           << ",\"branch\":\"" << branch_
           << "\",\"confidence\":" << confidence
           << ",\"category\":\"" << category
           << "\",\"num_detections\":" << num_det
           << ",\"inference_ms\":" << infer_ms;
      if (!input_source.empty()) {
        ofs_ << ",\"input_source\":\"" << input_source << "\"";
      }
      ofs_ << "}\n";
    }
    return lmflow::Status::Ok();
  }

  lmflow::Status EndRun(lmflow::Context& cc) override {
    if (ofs_.is_open()) {
      ofs_.flush();
      ofs_.close();
    }
    const double avg_ms = frames_ > 0 ? (total_infer_ms_ / static_cast<double>(frames_)) : 0.0;
    std::ostringstream os;
    os << std::fixed << std::setprecision(2)
       << "OnnxJsonSink[" << branch_ << "] complete: frames=" << frames_
       << ", detections=" << detections_
       << ", avg_infer_ms=" << avg_ms;
    cc.LogInfo(os.str().c_str());
    return lmflow::Status::Ok();
  }

 private:
  std::string branch_ = "default";
  std::string output_path_;
  std::ofstream ofs_;
  int64_t frames_ = 0;
  int64_t detections_ = 0;
  double total_infer_ms_ = 0.0;
};

}  // namespace lmflow_onnx

#endif  // LMFLOW_ONNX_JSON_SINK_HPP_
