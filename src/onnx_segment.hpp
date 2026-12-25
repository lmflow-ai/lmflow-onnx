#ifndef LMFLOW_ONNX_SEGMENT_HPP_
#define LMFLOW_ONNX_SEGMENT_HPP_

#include <onnxruntime_c_api.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <iomanip>
#include <limits>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

#include <lmflow/flow.hpp>
#include <lmflow/mat.hpp>

#include "ort_common.hpp"

namespace lmflow_onnx {

namespace seg_detail {

struct BilinearTap {
  int i0 = 0;
  int i1 = 0;
  float w0 = 1.0f;
  float w1 = 0.0f;
};

inline std::vector<BilinearTap> BuildBilinearAxis(int src_len, int dst_len) {
  std::vector<BilinearTap> taps(static_cast<size_t>(dst_len));
  const float scale = static_cast<float>(src_len) / static_cast<float>(dst_len);
  const int last = src_len - 1;
  for (int i = 0; i < dst_len; ++i) {
    float src_f = (static_cast<float>(i) + 0.5f) * scale - 0.5f;
    if (src_f < 0.0f) src_f = 0.0f;
    if (src_f > static_cast<float>(last)) src_f = static_cast<float>(last);
    const int i0 = static_cast<int>(std::floor(src_f));
    const int i1 = std::min(i0 + 1, last);
    const float frac = src_f - static_cast<float>(i0);
    taps[static_cast<size_t>(i)] = {i0, i1, 1.0f - frac, frac};
  }
  return taps;
}

inline void ResizeBilinear2D(const float* src, int src_h, int src_w,
                             float* dst, int dst_h, int dst_w) {
  if (src_h == dst_h && src_w == dst_w) {
    std::memcpy(dst, src, static_cast<size_t>(dst_h) * static_cast<size_t>(dst_w) * sizeof(float));
    return;
  }
  const auto ytaps = BuildBilinearAxis(src_h, dst_h);
  const auto xtaps = BuildBilinearAxis(src_w, dst_w);
  for (int y = 0; y < dst_h; ++y) {
    const auto& yt = ytaps[static_cast<size_t>(y)];
    const float* r0 = src + static_cast<size_t>(yt.i0) * static_cast<size_t>(src_w);
    const float* r1 = src + static_cast<size_t>(yt.i1) * static_cast<size_t>(src_w);
    float* out_row = dst + static_cast<size_t>(y) * static_cast<size_t>(dst_w);
    for (int x = 0; x < dst_w; ++x) {
      const auto& xt = xtaps[static_cast<size_t>(x)];
      const float top = r0[xt.i0] * xt.w0 + r0[xt.i1] * xt.w1;
      const float bot = r1[xt.i0] * xt.w0 + r1[xt.i1] * xt.w1;
      out_row[x] = top * yt.w0 + bot * yt.w1;
    }
  }
}

inline void ResizeNearest2DI32(const int32_t* src, int src_h, int src_w,
                               int32_t* dst, int dst_h, int dst_w) {
  if (src_h == dst_h && src_w == dst_w) {
    std::memcpy(dst, src, static_cast<size_t>(dst_h) * static_cast<size_t>(dst_w) * sizeof(int32_t));
    return;
  }
  for (int y = 0; y < dst_h; ++y) {
    const int sy = std::min(src_h - 1, (y * src_h) / dst_h);
    const int32_t* srow = src + static_cast<size_t>(sy) * static_cast<size_t>(src_w);
    int32_t* drow = dst + static_cast<size_t>(y) * static_cast<size_t>(dst_w);
    for (int x = 0; x < dst_w; ++x) {
      const int sx = std::min(src_w - 1, (x * src_w) / dst_w);
      drow[x] = srow[sx];
    }
  }
}

inline bool IsAllZeroHwcU8(const LMFlowBuffer& buf, int h, int w, int c) {
  const auto* base = static_cast<const uint8_t*>(buf.data);
  const int64_t s0 = buf.strides[0];
  const int64_t s1 = buf.strides[1];
  const int64_t s2 = buf.strides[2];
  const int step_y = std::max(1, h / 16);
  const int step_x = std::max(1, w / 16);
  const int check_c = std::min(3, c);
  for (int y = 0; y < h; y += step_y) {
    for (int x = 0; x < w; x += step_x) {
      const uint8_t* px = base + y * s0 + x * s1;
      for (int ch = 0; ch < check_c; ++ch) {
        if (px[ch * s2] != 0) return false;
      }
    }
  }
  return true;
}

}  // namespace seg_detail

// General-purpose dense ONNX segmentation / alpha matting kernel.
//
// Accepts:
//   - HWC U8 RGB [H, W, 3] or RGBA [H, W, 4] image Buffer (bilinearly resized & normalized
//     to model input shape, supporting both F32 and F16 ONNX models).
//   - Pre-normalized 3D/4D F32 or F16 NCHW/NHWC tensor Buffer (e.g. from ImageToTensor).
//
// Emits:
//   - output_mode="probability" (default): 2D [H, W] foreground probability/alpha mask
//     Buffer (U8 0..255 or F32 0..1), bilinearly resized back to input image size when
//     resize_to_input=true.
//   - output_mode="argmax": 2D [H, W] multi-class integer class-ID map Buffer (U8 or I32),
//     nearest-neighbor resized back to input image size when resize_to_input=true.
//
// Supports Execution Provider selection via provider/device_id/graph_opt_level/provider_options.
class OnnxSegment final : public lmflow::Kernel {
 public:
  enum class Activation { kNone, kSigmoid, kSoftmax };
  enum class OutputMode { kProbability, kArgmax };
  enum class OutputDtype { kU8, kF32, kI32 };
  enum class OutputLayout { kAuto, kNchw, kNhwc };

  static void GetContract(lmflow::Contract& c) {
    c.InputSetBuiltin(0, LMFLOW_TYPE_BUFFER);
    c.OutputSetBuiltin(0, LMFLOW_TYPE_BUFFER);
  }

  ~OnnxSegment() override { ReleaseSession(); }

  lmflow::Status Initialize(lmflow::Context& cc) override {
    ReleaseSession();

    api_ = detail::GetOrtApi();
    if (!api_) return cc.Fail("OnnxSegment: failed to initialize ONNX Runtime C API");

    const char* model_path = nullptr;
    if (cc.RequireOption("model_path", &model_path) != LMFLOW_OK || !model_path ||
        !*model_path) {
      return cc.Fail("OnnxSegment: required option 'model_path' is missing");
    }
    model_path_ = model_path;

    req_input_width_ = static_cast<int>(cc.OptionI64("input_width", 0));
    req_input_height_ = static_cast<int>(cc.OptionI64("input_height", 0));
    output_name_opt_ = cc.OptionStr("output_name", "");
    output_index_ = static_cast<int>(cc.OptionI64("output_index", 0));
    foreground_class_ = static_cast<int>(cc.OptionI64("foreground_class", 0));
    max_normalize_ = cc.OptionBool("max_normalize", false);
    normalize_minmax_ = cc.OptionBool("normalize_minmax", false);
    swap_rb_ = cc.OptionBool("swap_rb", false);
    resize_to_input_ = cc.OptionBool("resize_to_input", true);
    fail_on_corrupt_frame_ = cc.OptionBool("fail_on_corrupt_frame", false);

    std::string err;
    if (!detail::ParseSessionConfig(cc, &session_cfg_, &err)) {
      return cc.Fail(("OnnxSegment: " + err).c_str());
    }

    const double scale_d = cc.OptionF64("scale", 1.0 / 255.0);
    if (!std::isfinite(scale_d) || scale_d <= 0.0) {
      return cc.Fail("OnnxSegment: 'scale' must be finite and > 0");
    }
    scale_ = static_cast<float>(scale_d);

    if (req_input_width_ < 0 || req_input_height_ < 0) {
      return cc.Fail("OnnxSegment: input_width and input_height must be >= 0");
    }
    if (output_index_ < 0) {
      return cc.Fail("OnnxSegment: output_index must be >= 0");
    }
    if (foreground_class_ < 0) {
      return cc.Fail("OnnxSegment: foreground_class must be >= 0");
    }

    const std::string mode = detail::ToLowerAscii(detail::TrimAscii(
        cc.OptionStr("output_mode", "probability")));
    if (mode == "probability") {
      output_mode_ = OutputMode::kProbability;
    } else if (mode == "argmax") {
      output_mode_ = OutputMode::kArgmax;
    } else {
      return cc.Fail(("OnnxSegment: unsupported output_mode '" + mode +
                      "' (expected probability or argmax)")
                         .c_str());
    }

    const std::string layout = detail::ToLowerAscii(detail::TrimAscii(
        cc.OptionStr("output_layout", "auto")));
    if (layout == "auto") {
      output_layout_ = OutputLayout::kAuto;
    } else if (layout == "nchw") {
      output_layout_ = OutputLayout::kNchw;
    } else if (layout == "nhwc") {
      output_layout_ = OutputLayout::kNhwc;
    } else {
      return cc.Fail(("OnnxSegment: unsupported output_layout '" + layout +
                      "' (expected auto, nchw, or nhwc)")
                         .c_str());
    }

    const std::string act = detail::ToLowerAscii(detail::TrimAscii(
        cc.OptionStr("activation", "none")));
    if (act == "none") {
      activation_ = Activation::kNone;
    } else if (act == "sigmoid") {
      activation_ = Activation::kSigmoid;
    } else if (act == "softmax") {
      activation_ = Activation::kSoftmax;
    } else {
      return cc.Fail(("OnnxSegment: unsupported activation '" + act +
                      "' (expected none, sigmoid, or softmax)")
                         .c_str());
    }

    const std::string dtype = detail::ToLowerAscii(detail::TrimAscii(
        cc.OptionStr("output_dtype", "u8")));
    if (dtype == "u8") {
      output_dtype_ = OutputDtype::kU8;
    } else if (dtype == "f32") {
      output_dtype_ = OutputDtype::kF32;
    } else if (dtype == "i32") {
      output_dtype_ = OutputDtype::kI32;
    } else {
      return cc.Fail(("OnnxSegment: unsupported output_dtype '" + dtype +
                      "' (expected u8, f32, or i32)")
                         .c_str());
    }

    if (output_mode_ == OutputMode::kProbability && output_dtype_ == OutputDtype::kI32) {
      return cc.Fail("OnnxSegment: output_dtype 'i32' is only valid when output_mode='argmax'");
    }
    if (output_mode_ == OutputMode::kArgmax && output_dtype_ == OutputDtype::kF32) {
      return cc.Fail("OnnxSegment: output_mode='argmax' requires integer output_dtype ('u8' or 'i32')");
    }

    // Default to ImageNet RGB mean/std (matches U2Net / ISNet / BiRefNet).
    mean_[0] = 0.485f;
    mean_[1] = 0.456f;
    mean_[2] = 0.406f;
    std_[0] = 0.229f;
    std_[1] = 0.224f;
    std_[2] = 0.225f;

    std::string parse_err;
    bool has_mean_arr = false;
    bool has_std_arr = false;
    const char* raw_json = cc.OptionsJson();
    if (!detail::ParseJsonFloatArray3(raw_json, "mean", mean_, &has_mean_arr, &parse_err) ||
        !detail::ParseJsonFloatArray3(raw_json, "std", std_, &has_std_arr, &parse_err)) {
      return cc.Fail(("OnnxSegment: " + parse_err).c_str());
    }
    if (!has_mean_arr) {
      mean_[0] = static_cast<float>(cc.OptionF64("mean_r", mean_[0]));
      mean_[1] = static_cast<float>(cc.OptionF64("mean_g", mean_[1]));
      mean_[2] = static_cast<float>(cc.OptionF64("mean_b", mean_[2]));
    }
    if (!has_std_arr) {
      std_[0] = static_cast<float>(cc.OptionF64("std_r", std_[0]));
      std_[1] = static_cast<float>(cc.OptionF64("std_g", std_[1]));
      std_[2] = static_cast<float>(cc.OptionF64("std_b", std_[2]));
    }
    for (int c = 0; c < 3; ++c) {
      if (!std::isfinite(mean_[c])) {
        return cc.Fail("OnnxSegment: mean values must be finite");
      }
      if (!std::isfinite(std_[c]) || std_[c] <= 0.0f) {
        return cc.Fail("OnnxSegment: std values must be finite and > 0");
      }
    }

    if (!detail::CreateOrtSession(api_, model_path_, session_cfg_, &session_opts_, &session_,
                                  &mem_info_, &active_provider_, &err)) {
      ReleaseSession();
      return cc.Fail(("OnnxSegment: " + err).c_str());
    }

    if (!InspectModelMetadata(&err)) {
      ReleaseSession();
      return cc.Fail(("OnnxSegment: " + err).c_str());
    }

    const std::string init_msg =
        "OnnxSegment initialized model=" + model_path_ +
        " provider=" + active_provider_ +
        " input=" + input_name_ +
        " (" + (input_is_f16_ ? "float16" : "float32") + ", " +
        (input_is_nhwc_ ? "NHWC" : "NCHW") + ", " +
        std::to_string(model_width_) + "x" + std::to_string(model_height_) + ")" +
        " output=" + selected_output_name_ +
        " mode=" + (output_mode_ == OutputMode::kArgmax ? "argmax" : "probability");
    cc.LogInfo(init_msg.c_str());
    return lmflow::Status::Ok();
  }

  lmflow::Status BeginRun(lmflow::Context& /*cc*/) override {
    frames_inferred_.store(0, std::memory_order_relaxed);
    total_infer_us_.store(0, std::memory_order_relaxed);
    return lmflow::Status::Ok();
  }

  lmflow::Status Process(lmflow::Context& cc) override {
    if (!session_) return cc.Fail("OnnxSegment: session is not initialized");

    lmflow::Packet packet = cc.TakeInput(0);
    LMFlowBuffer buf{};
    if (!packet.AsBuffer(&buf)) {
      return cc.Fail("OnnxSegment: input 0 is not a CPU Buffer");
    }
    if (!buf.data) {
      return cc.Fail("OnnxSegment: input buffer data pointer is null");
    }

    // Per-call storage keeps Process() thread-safe under concurrency > 1.
    std::vector<float> f32_tensor;
    std::vector<uint16_t> f16_tensor;
    std::vector<int64_t> input_shape;
    int orig_h = 0;
    int orig_w = 0;
    bool input_was_hwc_image = false;

    if (buf.ndim == 3 && buf.dtype == LMFLOW_DTYPE_U8 &&
        (buf.shape[2] == 3 || buf.shape[2] == 4)) {
      input_was_hwc_image = true;
      orig_h = static_cast<int>(buf.shape[0]);
      orig_w = static_cast<int>(buf.shape[1]);
      const int src_c = static_cast<int>(buf.shape[2]);
      if (orig_h <= 0 || orig_w <= 0) {
        return cc.Fail("OnnxSegment: input image dimensions must be positive");
      }
      if (fail_on_corrupt_frame_ && seg_detail::IsAllZeroHwcU8(buf, orig_h, orig_w, src_c)) {
        return cc.Fail("OnnxSegment: corrupt all-zero dropout frame rejected");
      }
      const int dst_w = model_width_ > 0 ? model_width_ : orig_w;
      const int dst_h = model_height_ > 0 ? model_height_ : orig_h;
      if (dst_w <= 0 || dst_h <= 0) {
        return cc.Fail("OnnxSegment: cannot determine model input spatial dimensions");
      }
      if (input_is_nhwc_) {
        input_shape = {1, dst_h, dst_w, 3};
        PrepareImageTensor(buf, orig_h, orig_w, dst_h, dst_w, true, &f32_tensor);
      } else {
        input_shape = {1, 3, dst_h, dst_w};
        PrepareImageTensor(buf, orig_h, orig_w, dst_h, dst_w, false, &f32_tensor);
      }
    } else if ((buf.dtype == LMFLOW_DTYPE_F32 || buf.dtype == LMFLOW_DTYPE_F16) &&
               (buf.ndim == 4 || buf.ndim == 3)) {
      if (!ExtractPreprocessedFloatTensor(buf, &input_shape, &f32_tensor, &orig_h, &orig_w)) {
        return cc.Fail("OnnxSegment: invalid F32/F16 tensor shape or layout for model input");
      }
    } else {
      return cc.Fail(
          "OnnxSegment: expected HWC U8 RGB/RGBA Mat [H,W,3|4] or F32/F16 3D/4D tensor");
    }

    OrtValue* input_value = nullptr;
    std::string err;
    if (input_is_f16_) {
      f16_tensor.resize(f32_tensor.size());
      for (size_t i = 0; i < f32_tensor.size(); ++i) {
        f16_tensor[i] = detail::Float32ToFloat16Bits(f32_tensor[i]);
      }
      if (!detail::CheckOrt(
              api_,
              api_->CreateTensorWithDataAsOrtValue(
                  mem_info_, f16_tensor.data(), f16_tensor.size() * sizeof(uint16_t),
                  input_shape.data(), input_shape.size(),
                  ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT16, &input_value),
              &err)) {
        return cc.Fail(("OnnxSegment: CreateTensor(f16) failed: " + err).c_str());
      }
    } else {
      if (!detail::CheckOrt(
              api_,
              api_->CreateTensorWithDataAsOrtValue(
                  mem_info_, f32_tensor.data(), f32_tensor.size() * sizeof(float),
                  input_shape.data(), input_shape.size(),
                  ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT, &input_value),
              &err)) {
        return cc.Fail(("OnnxSegment: CreateTensor(f32) failed: " + err).c_str());
      }
    }

    const char* in_names[1] = {input_name_.c_str()};
    const char* out_names[1] = {selected_output_name_.c_str()};
    OrtValue* out_value = nullptr;

    const auto t0 = std::chrono::steady_clock::now();
    OrtStatus* run_st = api_->Run(session_, nullptr, in_names, &input_value, 1,
                                  out_names, 1, &out_value);
    const auto t1 = std::chrono::steady_clock::now();
    api_->ReleaseValue(input_value);

    if (!detail::CheckOrt(api_, run_st, &err)) {
      if (out_value) api_->ReleaseValue(out_value);
      return cc.Fail(("OnnxSegment: OrtApi::Run failed: " + err).c_str());
    }

    const int64_t infer_us =
        std::chrono::duration_cast<std::chrono::microseconds>(t1 - t0).count();
    const double infer_ms = static_cast<double>(infer_us) / 1000.0;

    lmflow::Packet out_pkt;
    int out_h = 0;
    int out_w = 0;
    double fg_ratio = 0.0;
    double mask_mean = 0.0;
    double min_v = 0.0;
    double max_v = 0.0;
    int num_classes = 1;

    if (output_mode_ == OutputMode::kArgmax) {
      std::vector<int32_t> raw_ids;
      int mask_h = 0;
      int mask_w = 0;
      const bool decoded =
          DecodeArgmaxOutput(out_value, &raw_ids, &mask_h, &mask_w, &num_classes, &err);
      api_->ReleaseValue(out_value);
      if (!decoded) {
        return cc.Fail(("OnnxSegment: " + err).c_str());
      }
      if (output_dtype_ == OutputDtype::kU8 && num_classes > 256) {
        return cc.Fail(
            "OnnxSegment: model has > 256 classes; set output_dtype='i32' for argmax mode");
      }

      out_h = (resize_to_input_ && input_was_hwc_image) ? orig_h : mask_h;
      out_w = (resize_to_input_ && input_was_hwc_image) ? orig_w : mask_w;
      const size_t total_px = static_cast<size_t>(out_h) * static_cast<size_t>(out_w);
      std::vector<int32_t> final_ids(total_px);
      seg_detail::ResizeNearest2DI32(raw_ids.data(), mask_h, mask_w,
                                     final_ids.data(), out_h, out_w);

      int64_t fg_pixels = 0;
      double sum_ids = 0.0;
      min_v = total_px > 0 ? static_cast<double>(final_ids[0]) : 0.0;
      max_v = min_v;
      for (int32_t cid : final_ids) {
        const double dv = static_cast<double>(cid);
        sum_ids += dv;
        if (dv < min_v) min_v = dv;
        if (dv > max_v) max_v = dv;
        if (foreground_class_ > 0 ? (cid == foreground_class_) : (cid != 0)) {
          ++fg_pixels;
        }
      }
      mask_mean = total_px > 0 ? (sum_ids / static_cast<double>(total_px)) : 0.0;
      fg_ratio = total_px > 0 ? (static_cast<double>(fg_pixels) / static_cast<double>(total_px))
                              : 0.0;

      const int64_t out_shape[2] = {out_h, out_w};
      if (output_dtype_ == OutputDtype::kI32) {
        lmflow::Mat m = lmflow::Mat::New(2, out_shape, LMFLOW_DTYPE_I32);
        {
          lmflow::MutableMatView mv = m.MutableView();
          std::memcpy(mv.data(), final_ids.data(), total_px * sizeof(int32_t));
        }
        out_pkt = m.ToPacket();
      } else {
        lmflow::Mat m = lmflow::Mat::New(2, out_shape, LMFLOW_DTYPE_U8);
        {
          lmflow::MutableMatView mv = m.MutableView();
          auto* dst = static_cast<uint8_t*>(mv.data());
          for (size_t i = 0; i < total_px; ++i) {
            dst[i] = static_cast<uint8_t>(std::max<int32_t>(0, std::min<int32_t>(255, final_ids[i])));
          }
        }
        out_pkt = m.ToPacket();
      }
    } else {
      std::vector<float> raw_mask;
      int mask_h = 0;
      int mask_w = 0;
      const bool decoded =
          DecodeMaskOutput(out_value, &raw_mask, &mask_h, &mask_w, &num_classes, &err);
      api_->ReleaseValue(out_value);
      if (!decoded) {
        return cc.Fail(("OnnxSegment: " + err).c_str());
      }

      out_h = (resize_to_input_ && input_was_hwc_image) ? orig_h : mask_h;
      out_w = (resize_to_input_ && input_was_hwc_image) ? orig_w : mask_w;
      const size_t total_px = static_cast<size_t>(out_h) * static_cast<size_t>(out_w);
      std::vector<float> final_mask(total_px);
      seg_detail::ResizeBilinear2D(raw_mask.data(), mask_h, mask_w,
                                   final_mask.data(), out_h, out_w);

      double sum = 0.0;
      min_v = 1.0;
      max_v = 0.0;
      int64_t fg_pixels = 0;
      for (float& v : final_mask) {
        v = detail::Clamp01(v);
        sum += static_cast<double>(v);
        if (static_cast<double>(v) < min_v) min_v = static_cast<double>(v);
        if (static_cast<double>(v) > max_v) max_v = static_cast<double>(v);
        if (v >= 0.5f) ++fg_pixels;
      }
      mask_mean = total_px > 0 ? (sum / static_cast<double>(total_px)) : 0.0;
      fg_ratio = total_px > 0 ? (static_cast<double>(fg_pixels) / static_cast<double>(total_px))
                              : 0.0;

      const int64_t out_shape[2] = {out_h, out_w};
      if (output_dtype_ == OutputDtype::kF32) {
        lmflow::Mat m = lmflow::Mat::New(2, out_shape, LMFLOW_DTYPE_F32);
        {
          lmflow::MutableMatView mv = m.MutableView();
          std::memcpy(mv.data(), final_mask.data(), total_px * sizeof(float));
        }
        out_pkt = m.ToPacket();
      } else {
        lmflow::Mat m = lmflow::Mat::New(2, out_shape, LMFLOW_DTYPE_U8);
        {
          lmflow::MutableMatView mv = m.MutableView();
          auto* dst = static_cast<uint8_t*>(mv.data());
          for (size_t i = 0; i < total_px; ++i) {
            dst[i] = static_cast<uint8_t>(std::lround(final_mask[i] * 255.0f));
          }
        }
        out_pkt = m.ToPacket();
      }
    }

    detail::ForwardPacketMetadata(packet, out_pkt);
    if (out_pkt.SetMetadata("inference_ms", infer_ms) != LMFLOW_OK ||
        out_pkt.SetMetadata("execution_provider", active_provider_.c_str()) != LMFLOW_OK ||
        out_pkt.SetMetadata("output_mode",
                            output_mode_ == OutputMode::kArgmax ? "argmax" : "probability") !=
            LMFLOW_OK ||
        out_pkt.SetMetadata("num_classes", static_cast<int64_t>(num_classes)) != LMFLOW_OK ||
        out_pkt.SetMetadata("mask_mean", mask_mean) != LMFLOW_OK ||
        out_pkt.SetMetadata("mask_min", min_v) != LMFLOW_OK ||
        out_pkt.SetMetadata("mask_max", max_v) != LMFLOW_OK ||
        out_pkt.SetMetadata("foreground_ratio", fg_ratio) != LMFLOW_OK ||
        out_pkt.SetMetadata("model_input_width",
                            static_cast<int64_t>(input_is_nhwc_ ? input_shape[2] : input_shape[3])) !=
            LMFLOW_OK ||
        out_pkt.SetMetadata("model_input_height",
                            static_cast<int64_t>(input_is_nhwc_ ? input_shape[1] : input_shape[2])) !=
            LMFLOW_OK ||
        out_pkt.SetMetadata("output_width", static_cast<int64_t>(out_w)) != LMFLOW_OK ||
        out_pkt.SetMetadata("output_height", static_cast<int64_t>(out_h)) != LMFLOW_OK) {
      return cc.Fail("OnnxSegment: failed to attach segmentation metadata");
    }

    frames_inferred_.fetch_add(1, std::memory_order_relaxed);
    total_infer_us_.fetch_add(infer_us, std::memory_order_relaxed);
    cc.CounterAdd("onnx.segment.frames_inferred", 1);

    cc.Emit(0, std::move(out_pkt).At(cc.InputTimestamp()));
    return lmflow::Status::Ok();
  }

  lmflow::Status EndRun(lmflow::Context& cc) override {
    const int64_t frames = frames_inferred_.load(std::memory_order_relaxed);
    const int64_t total_us = total_infer_us_.load(std::memory_order_relaxed);
    const double avg_ms = frames > 0 ? (static_cast<double>(total_us) / 1000.0 / frames) : 0.0;
    std::ostringstream os;
    os << std::fixed << std::setprecision(2)
       << "OnnxSegment run complete: frames=" << frames
       << ", provider=" << active_provider_
       << ", avg_infer_ms=" << avg_ms;
    cc.LogInfo(os.str().c_str());
    return lmflow::Status::Ok();
  }

  lmflow::Status Shutdown(lmflow::Context& /*cc*/) override {
    ReleaseSession();
    return lmflow::Status::Ok();
  }

 private:
  void ReleaseSession() {
    if (!api_) return;
    if (session_) {
      api_->ReleaseSession(session_);
      session_ = nullptr;
    }
    if (session_opts_) {
      api_->ReleaseSessionOptions(session_opts_);
      session_opts_ = nullptr;
    }
    if (mem_info_) {
      api_->ReleaseMemoryInfo(mem_info_);
      mem_info_ = nullptr;
    }
  }

  bool InspectModelMetadata(std::string* err) {
    OrtAllocator* allocator = nullptr;
    if (!detail::CheckOrt(api_, api_->GetAllocatorWithDefaultOptions(&allocator), err)) {
      return false;
    }

    size_t num_inputs = 0;
    size_t num_outputs = 0;
    if (!detail::CheckOrt(api_, api_->SessionGetInputCount(session_, &num_inputs), err) ||
        !detail::CheckOrt(api_, api_->SessionGetOutputCount(session_, &num_outputs), err)) {
      return false;
    }
    if (num_inputs < 1 || num_outputs < 1) {
      *err = "ONNX model must have at least 1 input and 1 output";
      return false;
    }

    char* in_name_raw = nullptr;
    if (!detail::CheckOrt(api_, api_->SessionGetInputName(session_, 0, allocator, &in_name_raw), err)) {
      return false;
    }
    input_name_ = in_name_raw;
    if (OrtStatus* st = api_->AllocatorFree(allocator, in_name_raw)) api_->ReleaseStatus(st);

    OrtTypeInfo* in_type_info = nullptr;
    if (!detail::CheckOrt(api_, api_->SessionGetInputTypeInfo(session_, 0, &in_type_info), err)) {
      return false;
    }
    const OrtTensorTypeAndShapeInfo* tensor_info = nullptr;
    if (!detail::CheckOrt(api_, api_->CastTypeInfoToTensorInfo(in_type_info, &tensor_info), err)) {
      api_->ReleaseTypeInfo(in_type_info);
      return false;
    }

    ONNXTensorElementDataType elem_type = ONNX_TENSOR_ELEMENT_DATA_TYPE_UNDEFINED;
    size_t ndim = 0;
    if (!detail::CheckOrt(api_, api_->GetTensorElementType(tensor_info, &elem_type), err) ||
        !detail::CheckOrt(api_, api_->GetDimensionsCount(tensor_info, &ndim), err)) {
      api_->ReleaseTypeInfo(in_type_info);
      return false;
    }
    std::vector<int64_t> dims(ndim, -1);
    if (ndim > 0 &&
        !detail::CheckOrt(api_, api_->GetDimensions(tensor_info, dims.data(), ndim), err)) {
      api_->ReleaseTypeInfo(in_type_info);
      return false;
    }
    api_->ReleaseTypeInfo(in_type_info);

    if (elem_type == ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT) {
      input_is_f16_ = false;
    } else if (elem_type == ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT16) {
      input_is_f16_ = true;
    } else {
      *err = "OnnxSegment requires a FLOAT32 or FLOAT16 ONNX input tensor";
      return false;
    }
    if (ndim != 4) {
      *err = "OnnxSegment expects a 4D ONNX input tensor ([1,3,H,W] or [1,H,W,3])";
      return false;
    }
    if (dims[3] == 3) {
      input_is_nhwc_ = true;
      model_height_ = req_input_height_ > 0 ? req_input_height_
                                            : (dims[1] > 0 ? static_cast<int>(dims[1]) : 0);
      model_width_ = req_input_width_ > 0 ? req_input_width_
                                          : (dims[2] > 0 ? static_cast<int>(dims[2]) : 0);
    } else if (dims[1] == 3) {
      input_is_nhwc_ = false;
      model_height_ = req_input_height_ > 0 ? req_input_height_
                                            : (dims[2] > 0 ? static_cast<int>(dims[2]) : 0);
      model_width_ = req_input_width_ > 0 ? req_input_width_
                                          : (dims[3] > 0 ? static_cast<int>(dims[3]) : 0);
    } else {
      *err = "OnnxSegment expects 3-channel input tensor (C=3 at axis 1 or 3)";
      return false;
    }

    output_names_.clear();
    output_names_.reserve(num_outputs);
    for (size_t i = 0; i < num_outputs; ++i) {
      char* out_name_raw = nullptr;
      if (!detail::CheckOrt(api_, api_->SessionGetOutputName(session_, i, allocator, &out_name_raw), err)) {
        return false;
      }
      output_names_.emplace_back(out_name_raw);
      if (OrtStatus* st = api_->AllocatorFree(allocator, out_name_raw)) api_->ReleaseStatus(st);
    }

    if (!output_name_opt_.empty()) {
      auto it = std::find(output_names_.begin(), output_names_.end(), output_name_opt_);
      if (it == output_names_.end()) {
        *err = "output_name '" + output_name_opt_ + "' not found in ONNX model outputs";
        return false;
      }
      selected_output_name_ = *it;
    } else {
      if (static_cast<size_t>(output_index_) >= output_names_.size()) {
        *err = "output_index " + std::to_string(output_index_) +
               " out of range (model has " + std::to_string(output_names_.size()) + " outputs)";
        return false;
      }
      selected_output_name_ = output_names_[static_cast<size_t>(output_index_)];
    }
    return true;
  }

  void PrepareImageTensor(const LMFlowBuffer& buf, int src_h, int src_w,
                          int dst_h, int dst_w, bool nhwc,
                          std::vector<float>* out) const {
    const auto* base = static_cast<const uint8_t*>(buf.data);
    const int64_t s0 = buf.strides[0];
    const int64_t s1 = buf.strides[1];
    const int64_t s2 = buf.strides[2];

    const auto ytaps = seg_detail::BuildBilinearAxis(src_h, dst_h);
    const auto xtaps = seg_detail::BuildBilinearAxis(src_w, dst_w);

    const size_t plane = static_cast<size_t>(dst_h) * static_cast<size_t>(dst_w);
    std::vector<float> resized(plane * 3);
    float max_val = 0.0f;

    for (int y = 0; y < dst_h; ++y) {
      const auto& yt = ytaps[static_cast<size_t>(y)];
      const uint8_t* r0 = base + yt.i0 * s0;
      const uint8_t* r1 = base + yt.i1 * s0;
      for (int x = 0; x < dst_w; ++x) {
        const auto& xt = xtaps[static_cast<size_t>(x)];
        const uint8_t* p00 = r0 + xt.i0 * s1;
        const uint8_t* p01 = r0 + xt.i1 * s1;
        const uint8_t* p10 = r1 + xt.i0 * s1;
        const uint8_t* p11 = r1 + xt.i1 * s1;
        const size_t idx = (static_cast<size_t>(y) * static_cast<size_t>(dst_w) +
                            static_cast<size_t>(x)) * 3;
        for (int c = 0; c < 3; ++c) {
          const int sc = swap_rb_ ? (2 - c) : c;
          const float top = static_cast<float>(p00[sc * s2]) * xt.w0 +
                            static_cast<float>(p01[sc * s2]) * xt.w1;
          const float bot = static_cast<float>(p10[sc * s2]) * xt.w0 +
                            static_cast<float>(p11[sc * s2]) * xt.w1;
          const float v = top * yt.w0 + bot * yt.w1;
          resized[idx + static_cast<size_t>(c)] = v;
          if (v > max_val) max_val = v;
        }
      }
    }

    const float inv_denom =
        max_normalize_ ? (max_val > 1e-6f ? (1.0f / max_val) : 0.0f) : scale_;

    out->resize(plane * 3);
    float* dst = out->data();
    if (nhwc) {
      for (size_t i = 0; i < plane; ++i) {
        const size_t o = i * 3;
        dst[o + 0] = (resized[o + 0] * inv_denom - mean_[0]) / std_[0];
        dst[o + 1] = (resized[o + 1] * inv_denom - mean_[1]) / std_[1];
        dst[o + 2] = (resized[o + 2] * inv_denom - mean_[2]) / std_[2];
      }
    } else {
      for (size_t i = 0; i < plane; ++i) {
        const size_t o = i * 3;
        dst[i] = (resized[o + 0] * inv_denom - mean_[0]) / std_[0];
        dst[plane + i] = (resized[o + 1] * inv_denom - mean_[1]) / std_[1];
        dst[2 * plane + i] = (resized[o + 2] * inv_denom - mean_[2]) / std_[2];
      }
    }
  }

  static float ReadFloatElement(const uint8_t* ptr, int32_t dtype) {
    if (dtype == LMFLOW_DTYPE_F32) {
      float v = 0.0f;
      std::memcpy(&v, ptr, sizeof(float));
      return v;
    }
    uint16_t bits = 0;
    std::memcpy(&bits, ptr, sizeof(uint16_t));
    return detail::Float16BitsToFloat32(bits);
  }

  bool ExtractPreprocessedFloatTensor(const LMFlowBuffer& buf,
                                      std::vector<int64_t>* input_shape,
                                      std::vector<float>* f32_tensor,
                                      int* out_h, int* out_w) const {
    int th = 0;
    int tw = 0;
    bool tensor_nhwc = false;
    int64_t sc = 0;
    int64_t sh = 0;
    int64_t sw = 0;

    if (buf.ndim == 4) {
      if (buf.shape[0] != 1) return false;
      if (buf.shape[1] == 3) {
        tensor_nhwc = false;
        th = static_cast<int>(buf.shape[2]);
        tw = static_cast<int>(buf.shape[3]);
        sc = buf.strides[1];
        sh = buf.strides[2];
        sw = buf.strides[3];
      } else if (buf.shape[3] == 3) {
        tensor_nhwc = true;
        th = static_cast<int>(buf.shape[1]);
        tw = static_cast<int>(buf.shape[2]);
        sh = buf.strides[1];
        sw = buf.strides[2];
        sc = buf.strides[3];
      } else {
        return false;
      }
    } else if (buf.ndim == 3) {
      if (buf.shape[0] == 3) {
        tensor_nhwc = false;
        th = static_cast<int>(buf.shape[1]);
        tw = static_cast<int>(buf.shape[2]);
        sc = buf.strides[0];
        sh = buf.strides[1];
        sw = buf.strides[2];
      } else if (buf.shape[2] == 3) {
        tensor_nhwc = true;
        th = static_cast<int>(buf.shape[0]);
        tw = static_cast<int>(buf.shape[1]);
        sh = buf.strides[0];
        sw = buf.strides[1];
        sc = buf.strides[2];
      } else {
        return false;
      }
    } else {
      return false;
    }

    if (tensor_nhwc != input_is_nhwc_ || th <= 0 || tw <= 0) return false;
    if ((model_height_ > 0 && th != model_height_) ||
        (model_width_ > 0 && tw != model_width_)) {
      return false;
    }

    *out_h = th;
    *out_w = tw;
    const size_t plane = static_cast<size_t>(th) * static_cast<size_t>(tw);
    f32_tensor->resize(plane * 3);
    const auto* base = static_cast<const uint8_t*>(buf.data);
    float* dst = f32_tensor->data();

    if (input_is_nhwc_) {
      *input_shape = {1, th, tw, 3};
      for (int y = 0; y < th; ++y) {
        for (int x = 0; x < tw; ++x) {
          const size_t o = (static_cast<size_t>(y) * static_cast<size_t>(tw) +
                            static_cast<size_t>(x)) * 3;
          for (int c = 0; c < 3; ++c) {
            const float v = ReadFloatElement(base + y * sh + x * sw + c * sc, buf.dtype);
            if (!std::isfinite(v)) return false;
            dst[o + static_cast<size_t>(c)] = v;
          }
        }
      }
    } else {
      *input_shape = {1, 3, th, tw};
      for (int c = 0; c < 3; ++c) {
        for (int y = 0; y < th; ++y) {
          for (int x = 0; x < tw; ++x) {
            const float v = ReadFloatElement(base + c * sc + y * sh + x * sw, buf.dtype);
            if (!std::isfinite(v)) return false;
            dst[static_cast<size_t>(c) * plane +
                static_cast<size_t>(y) * static_cast<size_t>(tw) +
                static_cast<size_t>(x)] = v;
          }
        }
      }
    }
    return true;
  }

  bool ExtractOutputAsFloat(OrtValue* out_val, std::vector<float>* values_out,
                            int* channels_out, int* h_out, int* w_out,
                            bool* nhwc_out, std::string* err) const {
    OrtTensorTypeAndShapeInfo* info = nullptr;
    if (!detail::CheckOrt(api_, api_->GetTensorTypeAndShape(out_val, &info), err)) {
      return false;
    }
    ONNXTensorElementDataType elem_type = ONNX_TENSOR_ELEMENT_DATA_TYPE_UNDEFINED;
    size_t ndim = 0;
    if (!detail::CheckOrt(api_, api_->GetTensorElementType(info, &elem_type), err) ||
        !detail::CheckOrt(api_, api_->GetDimensionsCount(info, &ndim), err)) {
      api_->ReleaseTensorTypeAndShapeInfo(info);
      return false;
    }
    std::vector<int64_t> dims(ndim, 0);
    if (ndim > 0 &&
        !detail::CheckOrt(api_, api_->GetDimensions(info, dims.data(), ndim), err)) {
      api_->ReleaseTensorTypeAndShapeInfo(info);
      return false;
    }
    api_->ReleaseTensorTypeAndShapeInfo(info);

    if (elem_type != ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT &&
        elem_type != ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT16) {
      *err = "ONNX output tensor must be FLOAT32 or FLOAT16";
      return false;
    }

    int channels = 1;
    int h = 0;
    int w = 0;
    bool nhwc = false;
    if (ndim == 4) {
      if (dims[0] != 1) {
        *err = "ONNX output batch size must be 1";
        return false;
      }
      if (output_layout_ == OutputLayout::kNhwc) {
        nhwc = true;
        h = static_cast<int>(dims[1]);
        w = static_cast<int>(dims[2]);
        channels = static_cast<int>(dims[3]);
      } else if (output_layout_ == OutputLayout::kNchw) {
        nhwc = false;
        channels = static_cast<int>(dims[1]);
        h = static_cast<int>(dims[2]);
        w = static_cast<int>(dims[3]);
      } else if (dims[3] == 1 && dims[1] > 1 && dims[2] > 1) {
        nhwc = true;
        h = static_cast<int>(dims[1]);
        w = static_cast<int>(dims[2]);
        channels = 1;
      } else if (dims[3] < dims[1] && dims[3] < dims[2] && dims[1] > 4 && dims[2] > 4 &&
                 dims[1] >= dims[3] * 2) {
        nhwc = true;
        h = static_cast<int>(dims[1]);
        w = static_cast<int>(dims[2]);
        channels = static_cast<int>(dims[3]);
      } else {
        nhwc = false;
        channels = static_cast<int>(dims[1]);
        h = static_cast<int>(dims[2]);
        w = static_cast<int>(dims[3]);
      }
    } else if (ndim == 3) {
      if (output_layout_ == OutputLayout::kNhwc) {
        nhwc = true;
        h = static_cast<int>(dims[0]);
        w = static_cast<int>(dims[1]);
        channels = static_cast<int>(dims[2]);
      } else if (dims[0] == 1) {
        channels = 1;
        h = static_cast<int>(dims[1]);
        w = static_cast<int>(dims[2]);
      } else {
        channels = static_cast<int>(dims[0]);
        h = static_cast<int>(dims[1]);
        w = static_cast<int>(dims[2]);
      }
    } else if (ndim == 2) {
      channels = 1;
      h = static_cast<int>(dims[0]);
      w = static_cast<int>(dims[1]);
    } else {
      *err = "unsupported ONNX output rank (expected 2D, 3D, or 4D)";
      return false;
    }

    if (h <= 0 || w <= 0 || channels <= 0) {
      *err = "ONNX output tensor has non-positive dimensions";
      return false;
    }

    void* raw_data = nullptr;
    if (!detail::CheckOrt(api_, api_->GetTensorMutableData(out_val, &raw_data), err) ||
        !raw_data) {
      *err = "failed to access ONNX output tensor data";
      return false;
    }

    const size_t total =
        static_cast<size_t>(channels) * static_cast<size_t>(h) * static_cast<size_t>(w);
    values_out->resize(total);
    if (elem_type == ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT) {
      std::memcpy(values_out->data(), raw_data, total * sizeof(float));
    } else {
      const auto* src16 = static_cast<const uint16_t*>(raw_data);
      for (size_t i = 0; i < total; ++i) {
        (*values_out)[i] = detail::Float16BitsToFloat32(src16[i]);
      }
    }

    *channels_out = channels;
    *h_out = h;
    *w_out = w;
    *nhwc_out = nhwc;
    return true;
  }

  bool DecodeArgmaxOutput(OrtValue* out_val, std::vector<int32_t>* ids_out,
                          int* mask_h, int* mask_w, int* num_classes_out,
                          std::string* err) const {
    std::vector<float> vals;
    int channels = 0;
    int h = 0;
    int w = 0;
    bool nhwc = false;
    if (!ExtractOutputAsFloat(out_val, &vals, &channels, &h, &w, &nhwc, err)) {
      return false;
    }

    const size_t plane = static_cast<size_t>(h) * static_cast<size_t>(w);
    ids_out->resize(plane);
    int32_t* dst = ids_out->data();

    if (channels == 1) {
      for (size_t i = 0; i < plane; ++i) {
        float v = vals[i];
        if (!std::isfinite(v)) {
          *err = "ONNX output contains non-finite value";
          return false;
        }
        if (activation_ == Activation::kSigmoid) {
          v = (v >= 0.0f) ? (1.0f / (1.0f + std::exp(-v)))
                          : (std::exp(v) / (1.0f + std::exp(v)));
        }
        dst[i] = (v >= 0.5f) ? 1 : 0;
      }
      *num_classes_out = 2;
    } else {
      for (size_t i = 0; i < plane; ++i) {
        int best_c = 0;
        float best_v = -std::numeric_limits<float>::infinity();
        for (int c = 0; c < channels; ++c) {
          const float v = nhwc ? vals[i * static_cast<size_t>(channels) + static_cast<size_t>(c)]
                               : vals[static_cast<size_t>(c) * plane + i];
          if (!std::isfinite(v)) {
            *err = "ONNX output contains non-finite value";
            return false;
          }
          if (v > best_v) {
            best_v = v;
            best_c = c;
          }
        }
        dst[i] = best_c;
      }
      *num_classes_out = channels;
    }

    *mask_h = h;
    *mask_w = w;
    return true;
  }

  bool DecodeMaskOutput(OrtValue* out_val, std::vector<float>* mask_out,
                        int* mask_h, int* mask_w, int* num_classes_out,
                        std::string* err) const {
    std::vector<float> vals;
    int channels = 0;
    int h = 0;
    int w = 0;
    bool nhwc_out = false;
    if (!ExtractOutputAsFloat(out_val, &vals, &channels, &h, &w, &nhwc_out, err)) {
      return false;
    }

    if (foreground_class_ >= channels) {
      *err = "foreground_class " + std::to_string(foreground_class_) +
             " out of range for output channels=" + std::to_string(channels);
      return false;
    }

    const size_t plane = static_cast<size_t>(h) * static_cast<size_t>(w);
    mask_out->resize(plane);
    float* dst = mask_out->data();

    auto at = [&](int c, size_t px) -> float {
      return nhwc_out ? vals[px * static_cast<size_t>(channels) + static_cast<size_t>(c)]
                      : vals[static_cast<size_t>(c) * plane + px];
    };

    if (activation_ == Activation::kSoftmax && channels > 1) {
      for (size_t i = 0; i < plane; ++i) {
        float max_logit = -std::numeric_limits<float>::infinity();
        for (int c = 0; c < channels; ++c) {
          const float v = at(c, i);
          if (!std::isfinite(v)) {
            *err = "ONNX output contains non-finite value";
            return false;
          }
          if (v > max_logit) max_logit = v;
        }
        double denom = 0.0;
        double fg_exp = 0.0;
        for (int c = 0; c < channels; ++c) {
          const double e = std::exp(static_cast<double>(at(c, i) - max_logit));
          denom += e;
          if (c == foreground_class_) fg_exp = e;
        }
        dst[i] = denom > 0.0 ? static_cast<float>(fg_exp / denom) : 0.0f;
      }
    } else {
      for (size_t i = 0; i < plane; ++i) {
        const float v = at(foreground_class_, i);
        if (!std::isfinite(v)) {
          *err = "ONNX output contains non-finite value";
          return false;
        }
        if (activation_ == Activation::kSigmoid) {
          if (v >= 0.0f) {
            const float z = std::exp(-v);
            dst[i] = 1.0f / (1.0f + z);
          } else {
            const float z = std::exp(v);
            dst[i] = z / (1.0f + z);
          }
        } else {
          dst[i] = v;
        }
      }
    }

    if (normalize_minmax_) {
      float mn = dst[0];
      float mx = dst[0];
      for (size_t i = 1; i < plane; ++i) {
        if (dst[i] < mn) mn = dst[i];
        if (dst[i] > mx) mx = dst[i];
      }
      const float span = mx - mn;
      if (span > 1e-6f) {
        const float inv = 1.0f / span;
        for (size_t i = 0; i < plane; ++i) {
          dst[i] = (dst[i] - mn) * inv;
        }
      } else {
        for (size_t i = 0; i < plane; ++i) {
          dst[i] = detail::Clamp01(dst[i]);
        }
      }
    } else {
      for (size_t i = 0; i < plane; ++i) {
        dst[i] = detail::Clamp01(dst[i]);
      }
    }

    *mask_h = h;
    *mask_w = w;
    *num_classes_out = channels;
    return true;
  }

  const OrtApi* api_ = nullptr;
  OrtSessionOptions* session_opts_ = nullptr;
  OrtSession* session_ = nullptr;
  OrtMemoryInfo* mem_info_ = nullptr;

  std::string model_path_;
  detail::SessionConfig session_cfg_;
  std::string active_provider_ = "CPUExecutionProvider";
  std::string input_name_;
  std::vector<std::string> output_names_;
  std::string output_name_opt_;
  std::string selected_output_name_;
  int output_index_ = 0;
  int foreground_class_ = 0;
  int req_input_width_ = 0;
  int req_input_height_ = 0;
  int model_width_ = 0;
  int model_height_ = 0;
  bool input_is_nhwc_ = false;
  bool input_is_f16_ = false;

  float scale_ = 1.0f / 255.0f;
  float mean_[3] = {0.485f, 0.456f, 0.406f};
  float std_[3] = {0.229f, 0.224f, 0.225f};
  bool max_normalize_ = false;
  bool normalize_minmax_ = false;
  bool swap_rb_ = false;
  bool resize_to_input_ = true;
  bool fail_on_corrupt_frame_ = false;
  Activation activation_ = Activation::kNone;
  OutputMode output_mode_ = OutputMode::kProbability;
  OutputDtype output_dtype_ = OutputDtype::kU8;
  OutputLayout output_layout_ = OutputLayout::kAuto;

  std::atomic<int64_t> frames_inferred_{0};
  std::atomic<int64_t> total_infer_us_{0};
};

}  // namespace lmflow_onnx

#endif  // LMFLOW_ONNX_SEGMENT_HPP_
