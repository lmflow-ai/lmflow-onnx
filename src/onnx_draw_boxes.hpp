#ifndef LMFLOW_ONNX_DRAW_BOXES_HPP_
#define LMFLOW_ONNX_DRAW_BOXES_HPP_

#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <string>
#include <utility>
#include <vector>

#include <lmflow/flow.hpp>
#include <lmflow/mat.hpp>

namespace lmflow_onnx {

namespace draw_detail {

struct Box {
  float x1 = 0.0f;
  float y1 = 0.0f;
  float x2 = 0.0f;
  float y2 = 0.0f;
};

inline bool ParseField(const std::string& obj, const char* key, float* out) {
  const std::string needle = std::string("\"") + key + "\":";
  const size_t pos = obj.find(needle);
  if (pos == std::string::npos) return false;
  char* end = nullptr;
  *out = std::strtof(obj.c_str() + pos + needle.size(), &end);
  return end != obj.c_str() + pos + needle.size();
}

inline std::vector<Box> ParseBoxesJson(const std::string& json) {
  std::vector<Box> boxes;
  size_t pos = 0;
  while ((pos = json.find('{', pos)) != std::string::npos) {
    const size_t close = json.find('}', pos);
    if (close == std::string::npos) break;
    const std::string obj = json.substr(pos, close - pos + 1);
    Box b;
    if (ParseField(obj, "x1", &b.x1) && ParseField(obj, "y1", &b.y1) &&
        ParseField(obj, "x2", &b.x2) && ParseField(obj, "y2", &b.y2)) {
      boxes.push_back(b);
    }
    pos = close + 1;
  }
  return boxes;
}

inline void CopyMetadata(const lmflow::Packet& src, lmflow::Packet* dst) {
  for (const auto& key : src.MetadataKeys()) {
    int64_t iv = 0;
    double dv = 0.0;
    bool bv = false;
    const char* sv = nullptr;
    if (src.Metadata(key.c_str(), &iv)) {
      (void)dst->SetMetadata(key.c_str(), iv);
    } else if (src.Metadata(key.c_str(), &dv)) {
      (void)dst->SetMetadata(key.c_str(), dv);
    } else if (src.Metadata(key.c_str(), &bv)) {
      (void)dst->SetMetadata(key.c_str(), bv);
    } else if (src.Metadata(key.c_str(), &sv) && sv) {
      (void)dst->SetMetadata(key.c_str(), sv);
    }
  }
}

}  // namespace draw_detail

class OnnxDrawBoxes : public lmflow::Kernel {
 public:
  static void GetContract(lmflow::Contract& c) {
    c.InputSetBuiltin(0, LMFLOW_TYPE_BUFFER);
    c.OutputSetBuiltin(0, LMFLOW_TYPE_BUFFER);
  }

  lmflow::Status Initialize(lmflow::Context& cc) override {
    color_r_ = static_cast<uint8_t>(std::max<int64_t>(0, std::min<int64_t>(255, cc.OptionI64("color_r", 32))));
    color_g_ = static_cast<uint8_t>(std::max<int64_t>(0, std::min<int64_t>(255, cc.OptionI64("color_g", 220))));
    color_b_ = static_cast<uint8_t>(std::max<int64_t>(0, std::min<int64_t>(255, cc.OptionI64("color_b", 96))));
    thickness_ = static_cast<int>(std::max<int64_t>(1, cc.OptionI64("thickness", 2)));
    return lmflow::Status::Ok();
  }

  lmflow::Status Process(lmflow::Context& cc) override {
    lmflow::Packet input = cc.TakeInput(0);
    const char* det_json_ptr = nullptr;
    std::string det_json;
    if (input.Metadata("detections_json", &det_json_ptr) && det_json_ptr) {
      det_json = det_json_ptr;
    }
    const auto boxes = draw_detail::ParseBoxesJson(det_json);
    if (boxes.empty()) {
      cc.CounterAdd("draw.frames_annotated", 1);
      cc.Emit(0, std::move(input).At(cc.InputTimestamp()));
      return lmflow::Status::Ok();
    }

    // Save metadata before consuming input into Mat (Mat::FromPacket takes buffer only).
    lmflow::Packet meta_snapshot = input.Clone();
    lmflow::Mat mat = lmflow::Mat::FromPacket(std::move(input));
    {
      lmflow::MutableMatView view = mat.MutableView();
      if (view.ndim() == 3 && view.dtype() == LMFLOW_DTYPE_U8 && view.channels() >= 3) {
        const int h = static_cast<int>(view.rows());
        const int w = static_cast<int>(view.cols());
        auto* base = static_cast<uint8_t*>(view.data());
        const int64_t rs = view.stride(0);
        const int64_t cs = view.stride(1);
        const int64_t ks = view.stride(2);

        auto put = [&](int y, int x) {
          if (y < 0 || y >= h || x < 0 || x >= w) return;
          uint8_t* px = base + y * rs + x * cs;
          px[0 * ks] = color_r_;
          px[1 * ks] = color_g_;
          px[2 * ks] = color_b_;
        };

        for (const auto& b : boxes) {
          const int x1 = std::max(0, std::min(w - 1, static_cast<int>(b.x1 * (w - 1))));
          const int y1 = std::max(0, std::min(h - 1, static_cast<int>(b.y1 * (h - 1))));
          const int x2 = std::max(0, std::min(w - 1, static_cast<int>(b.x2 * (w - 1))));
          const int y2 = std::max(0, std::min(h - 1, static_cast<int>(b.y2 * (h - 1))));
          for (int t = 0; t < thickness_; ++t) {
            for (int x = x1; x <= x2; ++x) {
              put(y1 + t, x);
              put(y2 - t, x);
            }
            for (int y = y1; y <= y2; ++y) {
              put(y, x1 + t);
              put(y, x2 - t);
            }
          }
        }
      }
    }

    lmflow::Packet out = mat.ToPacket().At(cc.InputTimestamp());
    draw_detail::CopyMetadata(meta_snapshot, &out);
    cc.CounterAdd("draw.frames_annotated", 1);
    cc.CounterAdd("draw.boxes_drawn", static_cast<int64_t>(boxes.size()));
    cc.Emit(0, std::move(out));
    return lmflow::Status::Ok();
  }

 private:
  uint8_t color_r_ = 32;
  uint8_t color_g_ = 220;
  uint8_t color_b_ = 96;
  int thickness_ = 2;
};

}  // namespace lmflow_onnx

#endif  // LMFLOW_ONNX_DRAW_BOXES_HPP_
