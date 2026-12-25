#ifndef LMFLOW_ONNX_DETECT_HPP_
#define LMFLOW_ONNX_DETECT_HPP_

#include <onnxruntime_c_api.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <mutex>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

#include <lmflow/flow.hpp>
#include <lmflow/mat.hpp>
#if defined(__has_include)
#if __has_include(<lmflow/gpu_buffer.hpp>)
#include <lmflow/gpu_buffer.hpp>
#define LMFLOW_ONNX_HAS_GPU_BUFFER 1
#endif
#endif
#ifndef LMFLOW_ONNX_HAS_GPU_BUFFER
#define LMFLOW_ONNX_HAS_GPU_BUFFER 0
#endif

#include "coco_labels.hpp"
#include "ort_common.hpp"

namespace lmflow_onnx {

struct Detection {
  float x1 = 0.0f;  // normalized [0, 1]
  float y1 = 0.0f;
  float x2 = 0.0f;
  float y2 = 0.0f;
  float score = 0.0f;
  int class_id = 0;
  std::string label;
};

namespace detail {

inline float ComputeIoU(const Detection& a, const Detection& b) {
  const float xx1 = std::max(a.x1, b.x1);
  const float yy1 = std::max(a.y1, b.y1);
  const float xx2 = std::min(a.x2, b.x2);
  const float yy2 = std::min(a.y2, b.y2);
  const float inter_w = std::max(0.0f, xx2 - xx1);
  const float inter_h = std::max(0.0f, yy2 - yy1);
  const float inter = inter_w * inter_h;
  const float area_a = std::max(0.0f, a.x2 - a.x1) * std::max(0.0f, a.y2 - a.y1);
  const float area_b = std::max(0.0f, b.x2 - b.x1) * std::max(0.0f, b.y2 - b.y1);
  const float denom = area_a + area_b - inter;
  return denom > 1e-6f ? (inter / denom) : 0.0f;
}

inline std::vector<Detection> ApplyNms(std::vector<Detection> dets,
                                       float iou_threshold,
                                       int max_detections) {
  std::sort(dets.begin(), dets.end(), [](const Detection& a, const Detection& b) {
    return a.score > b.score;
  });
  std::vector<Detection> kept;
  kept.reserve(std::min<size_t>(dets.size(), static_cast<size_t>(max_detections)));
  for (const auto& cand : dets) {
    bool suppressed = false;
    for (const auto& existing : kept) {
      if (existing.class_id == cand.class_id &&
          ComputeIoU(existing, cand) > iou_threshold) {
        suppressed = true;
        break;
      }
    }
    if (!suppressed) {
      kept.push_back(cand);
      if (static_cast<int>(kept.size()) >= max_detections) break;
    }
  }
  return kept;
}

inline std::string EscapeJson(const std::string& s) {
  std::string out;
  out.reserve(s.size() + 8);
  for (char c : s) {
    if (c == '"' || c == '\\') {
      out.push_back('\\');
      out.push_back(c);
    } else if (static_cast<unsigned char>(c) >= 0x20) {
      out.push_back(c);
    }
  }
  return out;
}

inline std::string SerializeDetectionsJson(const std::vector<Detection>& dets) {
  std::ostringstream os;
  os << std::fixed << std::setprecision(4) << "[";
  for (size_t i = 0; i < dets.size(); ++i) {
    if (i > 0) os << ",";
    const auto& d = dets[i];
    os << "{\"x1\":" << d.x1 << ",\"y1\":" << d.y1 << ",\"x2\":" << d.x2
       << ",\"y2\":" << d.y2 << ",\"score\":" << d.score
       << ",\"class_id\":" << d.class_id << ",\"label\":\""
       << EscapeJson(d.label) << "\"}";
  }
  os << "]";
  return os.str();
}

}  // namespace detail

class OnnxDetect : public lmflow::Kernel {
 public:
  enum class OutputFormat { kAuto, kSsdMobilenet, kYoloV8, kYoloV5, kGridScores };

  static void GetContract(lmflow::Contract& c) {
#if LMFLOW_ONNX_HAS_GPU_BUFFER
    // Accepts both built-in CPU Buffer and cross-plugin lmflow.gpu.Buffer;
    // forwards the incoming packet with detection metadata attached.
    c.InputSetAny(0);
    c.OutputSetAny(0);
    lmflow::gpu::RegisterType();
#else
    c.InputSetBuiltin(0, LMFLOW_TYPE_BUFFER);
    c.OutputSetBuiltin(0, LMFLOW_TYPE_BUFFER);
#endif
  }

  ~OnnxDetect() override { ReleaseSession(); }

  lmflow::Status Initialize(lmflow::Context& cc) override {
#if LMFLOW_ONNX_HAS_GPU_BUFFER
    lmflow::gpu::RegisterType();
#endif
    api_ = detail::GetOrtApi();
    if (!api_) return cc.Fail("OnnxDetect: failed to initialize ONNX Runtime C API");

    const char* model_path = nullptr;
    if (cc.RequireOption("model_path", &model_path) != LMFLOW_OK || !model_path ||
        !*model_path) {
      return cc.Fail("OnnxDetect: required option 'model_path' is missing");
    }
    model_path_ = model_path;

    ReleaseSession();
    custom_labels_.clear();

    conf_threshold_ = static_cast<float>(cc.OptionF64("conf_threshold", 0.25));
    iou_threshold_ = static_cast<float>(cc.OptionF64("iou_threshold", 0.45));
    max_detections_ = static_cast<int>(cc.OptionI64("max_detections", 50));
    req_input_width_ = static_cast<int>(cc.OptionI64("input_width", 0));
    req_input_height_ = static_cast<int>(cc.OptionI64("input_height", 0));
    fail_on_corrupt_frame_ = cc.OptionBool("fail_on_corrupt_frame", false);
    swap_rb_ = cc.OptionBool("swap_rb", false);

    const double scale_d = cc.OptionF64("scale", 1.0 / 255.0);
    if (!std::isfinite(scale_d) || scale_d <= 0.0) {
      return cc.Fail("OnnxDetect: 'scale' must be finite and > 0");
    }
    scale_ = static_cast<float>(scale_d);

    mean_[0] = 0.0f;
    mean_[1] = 0.0f;
    mean_[2] = 0.0f;
    std_[0] = 1.0f;
    std_[1] = 1.0f;
    std_[2] = 1.0f;
    std::string parse_err;
    bool has_mean_arr = false;
    bool has_std_arr = false;
    const char* raw_json = cc.OptionsJson();
    if (!detail::ParseJsonFloatArray3(raw_json, "mean", mean_, &has_mean_arr, &parse_err) ||
        !detail::ParseJsonFloatArray3(raw_json, "std", std_, &has_std_arr, &parse_err)) {
      return cc.Fail(("OnnxDetect: " + parse_err).c_str());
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
        return cc.Fail("OnnxDetect: mean values must be finite");
      }
      if (!std::isfinite(std_[c]) || std_[c] <= 0.0f) {
        return cc.Fail("OnnxDetect: std values must be finite and > 0");
      }
    }

    if (!std::isfinite(conf_threshold_) || conf_threshold_ < 0.0f || conf_threshold_ > 1.0f) {
      return cc.Fail("OnnxDetect: conf_threshold must be in [0, 1]");
    }
    if (!std::isfinite(iou_threshold_) || iou_threshold_ <= 0.0f || iou_threshold_ > 1.0f) {
      return cc.Fail("OnnxDetect: iou_threshold must be in (0, 1]");
    }
    if (max_detections_ <= 0) {
      return cc.Fail("OnnxDetect: max_detections must be positive");
    }

    std::string err;
    if (!detail::ParseSessionConfig(cc, &session_cfg_, &err)) {
      return cc.Fail(("OnnxDetect: " + err).c_str());
    }

    const std::string fmt = detail::ToLowerAscii(detail::TrimAscii(
        cc.OptionStr("output_format", "auto")));
    if (fmt == "auto") {
      output_format_ = OutputFormat::kAuto;
    } else if (fmt == "ssd_mobilenet") {
      output_format_ = OutputFormat::kSsdMobilenet;
    } else if (fmt == "yolov8") {
      output_format_ = OutputFormat::kYoloV8;
    } else if (fmt == "yolov5") {
      output_format_ = OutputFormat::kYoloV5;
    } else if (fmt == "grid_scores") {
      output_format_ = OutputFormat::kGridScores;
    } else {
      return cc.Fail(("OnnxDetect: unsupported output_format '" + fmt +
                      "' (expected auto, ssd_mobilenet, yolov8, yolov5, or grid_scores)")
                         .c_str());
    }

    const std::string labels_path = cc.OptionStr("labels_path", "");
    if (!labels_path.empty()) {
      std::ifstream ifs(labels_path);
      if (!ifs.is_open()) {
        return cc.Fail(("OnnxDetect: cannot open labels_path: " + labels_path).c_str());
      }
      std::string line;
      while (std::getline(ifs, line)) {
        if (!line.empty() && line.back() == '\r') line.pop_back();
        custom_labels_.push_back(line);
      }
    }

    if (!detail::CreateOrtSession(api_, model_path_, session_cfg_, &session_opts_, &session_,
                                  &mem_info_, &active_provider_, &err)) {
      ReleaseSession();
      return cc.Fail(("OnnxDetect: " + err).c_str());
    }

    if (!InspectModelMetadata(&err)) {
      ReleaseSession();
      return cc.Fail(("OnnxDetect: " + err).c_str());
    }

    const std::string init_msg =
        "OnnxDetect initialized model=" + model_path_ +
        " provider=" + active_provider_ +
        " input=" + input_name_ +
        " (" + (input_is_uint8_ ? "uint8" : "float32") + ", " +
        (input_is_nhwc_ ? "NHWC" : "NCHW") + ", " +
        std::to_string(model_width_) + "x" + std::to_string(model_height_) + ")" +
        " outputs=" + std::to_string(output_names_.size());
    cc.LogInfo(init_msg.c_str());
    return lmflow::Status::Ok();
  }

  lmflow::Status BeginRun(lmflow::Context& /*cc*/) override {
    frames_inferred_.store(0, std::memory_order_relaxed);
    detections_total_.store(0, std::memory_order_relaxed);
    total_infer_us_.store(0, std::memory_order_relaxed);
    return lmflow::Status::Ok();
  }

  lmflow::Status Process(lmflow::Context& cc) override {
    if (!session_) return cc.Fail("OnnxDetect: session is not initialized");

    lmflow::Packet packet = cc.TakeInput(0);

    // Per-invocation tensor storage makes Process() safe for max_in_flight > 1.
    std::vector<uint8_t> u8_tensor;
    std::vector<float> f32_tensor;
    std::vector<int64_t> input_shape;
    OrtValue* input_value = nullptr;
    std::string err;
    int dst_w = model_width_;
    int dst_h = model_height_;
    const char* input_source = "cpu_buffer";

#if LMFLOW_ONNX_HAS_GPU_BUFFER
    // Kept alive across OrtApi::Run when input_value wraps mapped GPU memory.
    std::unique_ptr<lmflow::gpu::HostMapGuard> gpu_map;
    if (const LMFlowGpuBuffer* gpu = lmflow::gpu::TryGet(packet)) {
      try {
        gpu_map = std::make_unique<lmflow::gpu::HostMapGuard>(*gpu);
      } catch (const std::exception& e) {
        return cc.Fail(
            (std::string("OnnxDetect: GpuBuffer sync/host_map failed: ") +
             e.what())
                .c_str());
      }
      if (!gpu_map->data()) {
        return cc.Fail("OnnxDetect: GpuBuffer mapped pointer is null");
      }

      const bool is_preprocessed_tensor =
          (gpu->format == LMFLOW_GPU_FORMAT_TENSOR) ||
          (gpu->ndim == 4 && gpu->tensor_shape[0] == 1);
      if (is_preprocessed_tensor) {
        const bool is_u8 = (gpu->dtype == LMFLOW_DTYPE_U8);
        const bool is_f32 = (gpu->dtype == LMFLOW_DTYPE_F32);
        if ((input_is_uint8_ && !is_u8) || (!input_is_uint8_ && !is_f32)) {
          return cc.Fail(
              "OnnxDetect: GpuBuffer tensor dtype does not match ONNX model "
              "input dtype");
        }
        int th = 0;
        int tw = 0;
        int tc = 0;
        bool tensor_nhwc = false;
        if (gpu->ndim == 4) {
          if (gpu->tensor_shape[0] != 1) {
            return cc.Fail("OnnxDetect: GpuBuffer tensor batch size must be 1");
          }
          if (gpu->tensor_shape[1] == 3) {
            tensor_nhwc = false;
            tc = 3;
            th = static_cast<int>(gpu->tensor_shape[2]);
            tw = static_cast<int>(gpu->tensor_shape[3]);
          } else if (gpu->tensor_shape[3] == 3) {
            tensor_nhwc = true;
            th = static_cast<int>(gpu->tensor_shape[1]);
            tw = static_cast<int>(gpu->tensor_shape[2]);
            tc = 3;
          } else {
            return cc.Fail(
                "OnnxDetect: GpuBuffer 4D tensor must be [1,3,H,W] or [1,H,W,3]");
          }
        } else if (gpu->ndim == 3) {
          if (gpu->tensor_shape[0] == 3) {
            tensor_nhwc = false;
            tc = 3;
            th = static_cast<int>(gpu->tensor_shape[1]);
            tw = static_cast<int>(gpu->tensor_shape[2]);
          } else if (gpu->tensor_shape[2] == 3) {
            tensor_nhwc = true;
            th = static_cast<int>(gpu->tensor_shape[0]);
            tw = static_cast<int>(gpu->tensor_shape[1]);
            tc = 3;
          } else {
            return cc.Fail(
                "OnnxDetect: GpuBuffer 3D tensor must be [3,H,W] or [H,W,3]");
          }
        } else {
          return cc.Fail("OnnxDetect: GpuBuffer tensor must have rank 3 or 4");
        }
        if (tensor_nhwc != input_is_nhwc_) {
          return cc.Fail(
              "OnnxDetect: GpuBuffer tensor layout (NCHW/NHWC) does not match "
              "ONNX model");
        }
        if (th < 4 || tw < 4 || tc != 3) {
          return cc.Fail("OnnxDetect: GpuBuffer tensor spatial dims must be >= 4");
        }
        if ((model_height_ > 0 && th != model_height_) ||
            (model_width_ > 0 && tw != model_width_)) {
          return cc.Fail(
              "OnnxDetect: GpuBuffer tensor HxW does not match model input HxW");
        }
        dst_h = th;
        dst_w = tw;
        const size_t elem_size = is_u8 ? sizeof(uint8_t) : sizeof(float);
        const size_t tensor_bytes =
            static_cast<size_t>(tc) * static_cast<size_t>(th) *
            static_cast<size_t>(tw) * elem_size;
        if (gpu_map->byte_size() < tensor_bytes) {
          return cc.Fail("OnnxDetect: mapped GpuBuffer smaller than tensor shape");
        }
        if (fail_on_corrupt_frame_ &&
            IsAllZeroTensor(gpu_map->data(), static_cast<size_t>(tc) * th * tw,
                            is_u8)) {
          return cc.Fail("OnnxDetect: corrupt all-zero GPU tensor rejected");
        }
        input_shape = tensor_nhwc ? std::vector<int64_t>{1, th, tw, 3}
                                  : std::vector<int64_t>{1, 3, th, tw};
        const ONNXTensorElementDataType ort_type =
            is_u8 ? ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT8
                  : ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT;
        if (!detail::CheckOrt(
                api_,
                api_->CreateTensorWithDataAsOrtValue(
                    mem_info_, const_cast<void*>(gpu_map->data()), tensor_bytes,
                    input_shape.data(), input_shape.size(), ort_type,
                    &input_value),
                &err)) {
          return cc.Fail(
              ("OnnxDetect: CreateTensor(gpu zero-copy) failed: " + err)
                  .c_str());
        }
        input_source = "gpu_tensor_zero_copy";
        cc.CounterAdd("onnx.gpu_tensor_zero_copy", 1);
      } else {
        const bool is_rgb8 = (gpu->format == LMFLOW_GPU_FORMAT_RGB8);
        const bool is_rgba8 = (gpu->format == LMFLOW_GPU_FORMAT_RGBA8);
        const bool is_bgr8 = (gpu->format == LMFLOW_GPU_FORMAT_BGR8);
        const bool is_bgra8 = (gpu->format == LMFLOW_GPU_FORMAT_BGRA8);
        if (!is_rgb8 && !is_rgba8 && !is_bgr8 && !is_bgra8) {
          return cc.Fail(
              "OnnxDetect: unsupported GpuBuffer image format (expected TENSOR, "
              "RGB8, RGBA8, BGR8, or BGRA8; use VkToTensor/OclToTensor first)");
        }
        const int src_h = static_cast<int>(gpu->height);
        const int src_w = static_cast<int>(gpu->width);
        if (src_h < 4 || src_w < 4) {
          return cc.Fail("OnnxDetect: GpuBuffer image H and W must be >= 4");
        }
        const int64_t bpp = (is_rgba8 || is_bgra8) ? 4 : 3;
        const int64_t row_stride =
            (gpu->plane_count > 0 && gpu->planes[0].stride > 0)
                ? static_cast<int64_t>(gpu->planes[0].stride)
                : static_cast<int64_t>(src_w) * bpp;
        if (gpu_map->byte_size() <
            static_cast<size_t>(row_stride) * static_cast<size_t>(src_h)) {
          return cc.Fail("OnnxDetect: mapped GpuBuffer image truncated");
        }
        LMFlowBuffer view{};
        view.data = const_cast<void*>(gpu_map->data());
        view.ndim = 3;
        view.dtype = LMFLOW_DTYPE_U8;
        view.device = LMFLOW_DEVICE_CPU;
        view.shape[0] = src_h;
        view.shape[1] = src_w;
        view.shape[2] = 3;
        view.strides[0] = row_stride;
        view.strides[1] = bpp;
        view.strides[2] = 1;
        if (is_bgr8 || is_bgra8) {
          view.data = static_cast<uint8_t*>(view.data) + 2;
          view.strides[2] = -1;
        }
        dst_w = model_width_ > 0 ? model_width_ : src_w;
        dst_h = model_height_ > 0 ? model_height_ : src_h;
        if (fail_on_corrupt_frame_ && IsAllZeroFrame(view, src_h, src_w)) {
          return cc.Fail("OnnxDetect: corrupt all-zero GPU image rejected");
        }
        if (input_is_uint8_) {
          if (input_is_nhwc_) {
            input_shape = {1, dst_h, dst_w, 3};
            PrepareU8Nhwc(view, src_h, src_w, dst_h, dst_w, &u8_tensor);
          } else {
            input_shape = {1, 3, dst_h, dst_w};
            PrepareU8Nchw(view, src_h, src_w, dst_h, dst_w, &u8_tensor);
          }
          if (!detail::CheckOrt(
                  api_,
                  api_->CreateTensorWithDataAsOrtValue(
                      mem_info_, u8_tensor.data(),
                      u8_tensor.size() * sizeof(uint8_t), input_shape.data(),
                      input_shape.size(), ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT8,
                      &input_value),
                  &err)) {
            return cc.Fail(("OnnxDetect: CreateTensor(u8) failed: " + err).c_str());
          }
        } else {
          if (input_is_nhwc_) {
            input_shape = {1, dst_h, dst_w, 3};
            PrepareF32Nhwc(view, src_h, src_w, dst_h, dst_w, &f32_tensor);
          } else {
            input_shape = {1, 3, dst_h, dst_w};
            PrepareF32Nchw(view, src_h, src_w, dst_h, dst_w, &f32_tensor);
          }
          if (!detail::CheckOrt(
                  api_,
                  api_->CreateTensorWithDataAsOrtValue(
                      mem_info_, f32_tensor.data(),
                      f32_tensor.size() * sizeof(float), input_shape.data(),
                      input_shape.size(), ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT,
                      &input_value),
                  &err)) {
            return cc.Fail(("OnnxDetect: CreateTensor(f32) failed: " + err).c_str());
          }
        }
        input_source = "gpu_image_mapped";
        cc.CounterAdd("onnx.gpu_image_mapped", 1);
      }
    } else
#endif  // LMFLOW_ONNX_HAS_GPU_BUFFER
    {
      LMFlowBuffer buf{};
      if (!packet.AsBuffer(&buf)) {
        return cc.Fail("OnnxDetect: input 0 must be a BUFFER (Mat) or GpuBuffer packet");
      }
      if (buf.device != LMFLOW_DEVICE_CPU) {
        return cc.Fail("OnnxDetect: CPU Mat buffer required");
      }
      if (buf.ndim != 3 || buf.shape[0] < 4 || buf.shape[1] < 4 ||
          (buf.shape[2] != 3 && buf.shape[2] != 4)) {
        return cc.Fail("OnnxDetect: expected 3D HxWx3 or HxWx4 image Mat with H>=4, W>=4");
      }
      if (buf.dtype != LMFLOW_DTYPE_U8 && buf.dtype != LMFLOW_DTYPE_F32) {
        return cc.Fail("OnnxDetect: expected U8 or F32 image Mat");
      }
      if (!buf.data) {
        return cc.Fail("OnnxDetect: buffer data pointer is null");
      }

      const int src_h = static_cast<int>(buf.shape[0]);
      const int src_w = static_cast<int>(buf.shape[1]);
      dst_w = model_width_ > 0 ? model_width_ : src_w;
      dst_h = model_height_ > 0 ? model_height_ : src_h;

      if (fail_on_corrupt_frame_ && IsAllZeroFrame(buf, src_h, src_w)) {
        return cc.Fail("OnnxDetect: corrupt all-zero dropout frame rejected");
      }

      if (input_is_uint8_) {
        if (input_is_nhwc_) {
          input_shape = {1, dst_h, dst_w, 3};
          PrepareU8Nhwc(buf, src_h, src_w, dst_h, dst_w, &u8_tensor);
        } else {
          input_shape = {1, 3, dst_h, dst_w};
          PrepareU8Nchw(buf, src_h, src_w, dst_h, dst_w, &u8_tensor);
        }
        if (!detail::CheckOrt(
                api_,
                api_->CreateTensorWithDataAsOrtValue(
                    mem_info_, u8_tensor.data(), u8_tensor.size() * sizeof(uint8_t),
                    input_shape.data(), input_shape.size(),
                    ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT8, &input_value),
                &err)) {
          return cc.Fail(("OnnxDetect: CreateTensor(u8) failed: " + err).c_str());
        }
      } else {
        if (input_is_nhwc_) {
          input_shape = {1, dst_h, dst_w, 3};
          PrepareF32Nhwc(buf, src_h, src_w, dst_h, dst_w, &f32_tensor);
        } else {
          input_shape = {1, 3, dst_h, dst_w};
          PrepareF32Nchw(buf, src_h, src_w, dst_h, dst_w, &f32_tensor);
        }
        if (!detail::CheckOrt(
                api_,
                api_->CreateTensorWithDataAsOrtValue(
                    mem_info_, f32_tensor.data(), f32_tensor.size() * sizeof(float),
                    input_shape.data(), input_shape.size(),
                    ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT, &input_value),
                &err)) {
          return cc.Fail(("OnnxDetect: CreateTensor(f32) failed: " + err).c_str());
        }
      }
    }

    const char* in_names[1] = {input_name_.c_str()};
    std::vector<const char*> out_names;
    out_names.reserve(output_names_.size());
    for (const auto& name : output_names_) out_names.push_back(name.c_str());
    std::vector<OrtValue*> out_values(output_names_.size(), nullptr);

    const auto t0 = std::chrono::steady_clock::now();
    OrtStatus* run_st = api_->Run(
        session_, nullptr, in_names, &input_value, 1,
        out_names.data(), out_names.size(), out_values.data());
    const auto t1 = std::chrono::steady_clock::now();
    api_->ReleaseValue(input_value);

    if (!detail::CheckOrt(api_, run_st, &err)) {
      for (OrtValue* v : out_values) {
        if (v) api_->ReleaseValue(v);
      }
      return cc.Fail(("OnnxDetect: OrtApi::Run failed: " + err).c_str());
    }

    const int64_t infer_us =
        std::chrono::duration_cast<std::chrono::microseconds>(t1 - t0).count();
    const double infer_ms = static_cast<double>(infer_us) / 1000.0;

    std::vector<Detection> detections;
    const bool decoded = DecodeOutputs(out_values, dst_w, dst_h, &detections, &err);
    for (OrtValue* v : out_values) {
      if (v) api_->ReleaseValue(v);
    }
    if (!decoded) {
      return cc.Fail(("OnnxDetect: " + err).c_str());
    }

    detections = detail::ApplyNms(std::move(detections), iou_threshold_, max_detections_);

    double top_conf = 0.0;
    std::string top_category = "none";
    if (!detections.empty()) {
      top_conf = static_cast<double>(detections[0].score);
      top_category = detections[0].label;
    }
    const std::string det_json = detail::SerializeDetectionsJson(detections);

    // Attach metadata to the forwarded zero-copy Mat packet.
    if (packet.SetMetadata("confidence", top_conf) != LMFLOW_OK ||
        packet.SetMetadata("category", top_category.c_str()) != LMFLOW_OK ||
        packet.SetMetadata("num_detections", static_cast<int64_t>(detections.size())) != LMFLOW_OK ||
        packet.SetMetadata("inference_ms", infer_ms) != LMFLOW_OK ||
        packet.SetMetadata("execution_provider", active_provider_.c_str()) != LMFLOW_OK ||
        packet.SetMetadata("detections_json", det_json.c_str()) != LMFLOW_OK ||
        packet.SetMetadata("input_source", input_source) != LMFLOW_OK) {
      return cc.Fail("OnnxDetect: failed to attach detection metadata");
    }

    frames_inferred_.fetch_add(1, std::memory_order_relaxed);
    detections_total_.fetch_add(static_cast<int64_t>(detections.size()), std::memory_order_relaxed);
    total_infer_us_.fetch_add(infer_us, std::memory_order_relaxed);
    cc.CounterAdd("onnx.frames_inferred", 1);
    if (!detections.empty()) {
      cc.CounterAdd("onnx.detections_total", static_cast<int64_t>(detections.size()));
    }

    cc.Emit(0, std::move(packet).At(cc.InputTimestamp()));
    return lmflow::Status::Ok();
  }

  lmflow::Status EndRun(lmflow::Context& cc) override {
    const int64_t frames = frames_inferred_.load(std::memory_order_relaxed);
    const int64_t dets = detections_total_.load(std::memory_order_relaxed);
    const int64_t total_us = total_infer_us_.load(std::memory_order_relaxed);
    const double avg_ms = frames > 0 ? (static_cast<double>(total_us) / 1000.0 / frames) : 0.0;
    std::ostringstream os;
    os << std::fixed << std::setprecision(2)
       << "OnnxDetect run complete: frames=" << frames
       << ", detections=" << dets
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
    if (OrtStatus* free_st = api_->AllocatorFree(allocator, in_name_raw)) api_->ReleaseStatus(free_st);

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

    if (elem_type == ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT8) {
      input_is_uint8_ = true;
    } else if (elem_type == ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT) {
      input_is_uint8_ = false;
    } else {
      *err = "unsupported ONNX input element type (expected UINT8 or FLOAT)";
      return false;
    }

    if (ndim != 4) {
      *err = "expected 4D image input tensor (NCHW or NHWC)";
      return false;
    }
    if (dims[3] == 3) {
      input_is_nhwc_ = true;
      model_height_ = dims[1] > 0 ? static_cast<int>(dims[1]) : req_input_height_;
      model_width_ = dims[2] > 0 ? static_cast<int>(dims[2]) : req_input_width_;
    } else if (dims[1] == 3) {
      input_is_nhwc_ = false;
      model_height_ = dims[2] > 0 ? static_cast<int>(dims[2]) : req_input_height_;
      model_width_ = dims[3] > 0 ? static_cast<int>(dims[3]) : req_input_width_;
    } else {
      // Dynamic channel axis: default to NHWC for uint8 (SSD) and NCHW for float32 (YOLO/CNN).
      input_is_nhwc_ = input_is_uint8_;
      model_height_ = req_input_height_;
      model_width_ = req_input_width_;
    }

    output_names_.clear();
    for (size_t i = 0; i < num_outputs; ++i) {
      char* out_name = nullptr;
      if (!detail::CheckOrt(api_, api_->SessionGetOutputName(session_, i, allocator, &out_name), err)) {
        return false;
      }
      output_names_.emplace_back(out_name);
      if (OrtStatus* free_st = api_->AllocatorFree(allocator, out_name)) api_->ReleaseStatus(free_st);
    }

    if (output_format_ == OutputFormat::kAuto) {
      if (num_outputs >= 4) {
        output_format_ = OutputFormat::kSsdMobilenet;
      } else {
        output_format_ = OutputFormat::kAuto;  // resolved dynamically from output tensor rank/shape
      }
    }
    return true;
  }

  static bool IsAllZeroTensor(const void* data, size_t count, bool is_u8) {
    if (!data || count == 0) return true;
    const size_t step = std::max<size_t>(1, count / 256);
    if (is_u8) {
      const auto* p = static_cast<const uint8_t*>(data);
      for (size_t i = 0; i < count; i += step) {
        if (p[i] != 0) return false;
      }
      return true;
    }
    const auto* p = static_cast<const float*>(data);
    for (size_t i = 0; i < count; i += step) {
      if (p[i] != 0.0f) return false;
    }
    return true;
  }

  static bool IsAllZeroFrame(const LMFlowBuffer& buf, int h, int w) {
    const auto* base = static_cast<const uint8_t*>(buf.data);
    const int64_t row_stride = buf.strides[0];
    const int64_t col_stride = buf.strides[1];
    const int64_t ch_stride = buf.strides[2];
    const int step_y = std::max(1, h / 16);
    const int step_x = std::max(1, w / 16);
    for (int y = 0; y < h; y += step_y) {
      for (int x = 0; x < w; x += step_x) {
        const uint8_t* px = base + y * row_stride + x * col_stride;
        for (int c = 0; c < 3; ++c) {
          if (buf.dtype == LMFLOW_DTYPE_U8) {
            if (px[c * ch_stride] != 0) return false;
          } else {
            float v = 0.0f;
            std::memcpy(&v, px + c * ch_stride, sizeof(float));
            if (v != 0.0f) return false;
          }
        }
      }
    }
    return true;
  }

  static uint8_t SampleU8(const LMFlowBuffer& buf, int y, int x, int c) {
    const auto* ptr =
        static_cast<const uint8_t*>(buf.data) + y * buf.strides[0] + x * buf.strides[1] + c * buf.strides[2];
    if (buf.dtype == LMFLOW_DTYPE_U8) return *ptr;
    float v = 0.0f;
    std::memcpy(&v, ptr, sizeof(float));
    const float scaled = v <= 1.0f ? v * 255.0f : v;
    return static_cast<uint8_t>(std::max(0.0f, std::min(255.0f, scaled)));
  }

  float SampleF32Norm(const LMFlowBuffer& buf, int y, int x, int c) const {
    const int sc = swap_rb_ ? (2 - c) : c;
    const auto* ptr =
        static_cast<const uint8_t*>(buf.data) + y * buf.strides[0] + x * buf.strides[1] + sc * buf.strides[2];
    float v = 0.0f;
    if (buf.dtype == LMFLOW_DTYPE_U8) {
      v = static_cast<float>(*ptr) * scale_;
    } else {
      std::memcpy(&v, ptr, sizeof(float));
      if (v > 1.0f) v *= scale_;
    }
    return (v - mean_[c]) / std_[c];
  }

  void PrepareU8Nhwc(const LMFlowBuffer& buf, int sh, int sw, int dh, int dw,
                     std::vector<uint8_t>* out) const {
    out->resize(static_cast<size_t>(dh) * static_cast<size_t>(dw) * 3);
    uint8_t* dst = out->data();
    const bool same_size = (sh == dh && sw == dw);
    const bool contiguous_u8 =
        !swap_rb_ && same_size && buf.dtype == LMFLOW_DTYPE_U8 && buf.strides[2] == 1 &&
        buf.strides[1] == 3 && buf.strides[0] == static_cast<int64_t>(sw) * 3;
    if (contiguous_u8) {
      std::memcpy(dst, buf.data, out->size());
      return;
    }
    const int c0 = swap_rb_ ? 2 : 0;
    const int c2 = swap_rb_ ? 0 : 2;
    for (int y = 0; y < dh; ++y) {
      const int sy = same_size ? y : (y * sh) / dh;
      for (int x = 0; x < dw; ++x) {
        const int sx = same_size ? x : (x * sw) / dw;
        const size_t idx = (static_cast<size_t>(y) * dw + x) * 3;
        dst[idx + 0] = SampleU8(buf, sy, sx, c0);
        dst[idx + 1] = SampleU8(buf, sy, sx, 1);
        dst[idx + 2] = SampleU8(buf, sy, sx, c2);
      }
    }
  }

  void PrepareU8Nchw(const LMFlowBuffer& buf, int sh, int sw, int dh, int dw,
                     std::vector<uint8_t>* out) const {
    const size_t plane = static_cast<size_t>(dh) * static_cast<size_t>(dw);
    out->resize(plane * 3);
    uint8_t* dst = out->data();
    const bool same_size = (sh == dh && sw == dw);
    const int c0 = swap_rb_ ? 2 : 0;
    const int c2 = swap_rb_ ? 0 : 2;
    for (int y = 0; y < dh; ++y) {
      const int sy = same_size ? y : (y * sh) / dh;
      for (int x = 0; x < dw; ++x) {
        const int sx = same_size ? x : (x * sw) / dw;
        const size_t off = static_cast<size_t>(y) * dw + x;
        dst[off] = SampleU8(buf, sy, sx, c0);
        dst[plane + off] = SampleU8(buf, sy, sx, 1);
        dst[2 * plane + off] = SampleU8(buf, sy, sx, c2);
      }
    }
  }

  void PrepareF32Nchw(const LMFlowBuffer& buf, int sh, int sw, int dh, int dw,
                      std::vector<float>* out) const {
    const size_t plane = static_cast<size_t>(dh) * static_cast<size_t>(dw);
    out->resize(plane * 3);
    float* dst = out->data();
    const bool same_size = (sh == dh && sw == dw);
    for (int y = 0; y < dh; ++y) {
      const int sy = same_size ? y : (y * sh) / dh;
      for (int x = 0; x < dw; ++x) {
        const int sx = same_size ? x : (x * sw) / dw;
        const size_t off = static_cast<size_t>(y) * dw + x;
        dst[off] = SampleF32Norm(buf, sy, sx, 0);
        dst[plane + off] = SampleF32Norm(buf, sy, sx, 1);
        dst[2 * plane + off] = SampleF32Norm(buf, sy, sx, 2);
      }
    }
  }

  void PrepareF32Nhwc(const LMFlowBuffer& buf, int sh, int sw, int dh, int dw,
                      std::vector<float>* out) const {
    out->resize(static_cast<size_t>(dh) * static_cast<size_t>(dw) * 3);
    float* dst = out->data();
    const bool same_size = (sh == dh && sw == dw);
    for (int y = 0; y < dh; ++y) {
      const int sy = same_size ? y : (y * sh) / dh;
      for (int x = 0; x < dw; ++x) {
        const int sx = same_size ? x : (x * sw) / dw;
        const size_t idx = (static_cast<size_t>(y) * dw + x) * 3;
        dst[idx + 0] = SampleF32Norm(buf, sy, sx, 0);
        dst[idx + 1] = SampleF32Norm(buf, sy, sx, 1);
        dst[idx + 2] = SampleF32Norm(buf, sy, sx, 2);
      }
    }
  }

  std::string LabelFor(OutputFormat fmt, int class_id) const {
    if (!custom_labels_.empty() && class_id >= 0 &&
        static_cast<size_t>(class_id) < custom_labels_.size()) {
      return custom_labels_[static_cast<size_t>(class_id)];
    }
    if (fmt == OutputFormat::kSsdMobilenet) return Coco91Label(class_id);
    if (fmt == OutputFormat::kYoloV8 || fmt == OutputFormat::kYoloV5) {
      return Coco80Label(class_id);
    }
    return GridDemoLabel(class_id);
  }

  bool GetOutputTensorInfo(OrtValue* value, std::vector<int64_t>* dims,
                           const float** data, std::string* err) const {
    OrtTensorTypeAndShapeInfo* info = nullptr;
    if (!detail::CheckOrt(api_, api_->GetTensorTypeAndShape(value, &info), err)) {
      return false;
    }
    ONNXTensorElementDataType dtype = ONNX_TENSOR_ELEMENT_DATA_TYPE_UNDEFINED;
    size_t ndim = 0;
    if (!detail::CheckOrt(api_, api_->GetTensorElementType(info, &dtype), err) ||
        !detail::CheckOrt(api_, api_->GetDimensionsCount(info, &ndim), err)) {
      api_->ReleaseTensorTypeAndShapeInfo(info);
      return false;
    }
    dims->assign(ndim, 0);
    if (ndim > 0 &&
        !detail::CheckOrt(api_, api_->GetDimensions(info, dims->data(), ndim), err)) {
      api_->ReleaseTensorTypeAndShapeInfo(info);
      return false;
    }
    api_->ReleaseTensorTypeAndShapeInfo(info);
    if (dtype != ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT) {
      *err = "expected FLOAT output tensor";
      return false;
    }
    float* mutable_data = nullptr;
    if (!detail::CheckOrt(
            api_,
            api_->GetTensorMutableData(value, reinterpret_cast<void**>(&mutable_data)),
            err)) {
      return false;
    }
    *data = mutable_data;
    return true;
  }

  bool DecodeOutputs(const std::vector<OrtValue*>& outs, int img_w, int img_h,
                     std::vector<Detection>* dets, std::string* err) const {
    OutputFormat fmt = output_format_;
    if (fmt == OutputFormat::kAuto) {
      if (outs.size() >= 4) {
        fmt = OutputFormat::kSsdMobilenet;
      } else {
        std::vector<int64_t> dims;
        const float* data = nullptr;
        if (!GetOutputTensorInfo(outs[0], &dims, &data, err)) return false;
        if (dims.size() == 4) {
          fmt = OutputFormat::kGridScores;
        } else if (dims.size() == 3) {
          fmt = OutputFormat::kYoloV8;
        } else {
          *err = "could not auto-detect output format from output rank " +
                 std::to_string(dims.size());
          return false;
        }
      }
    }

    if (fmt == OutputFormat::kSsdMobilenet) {
      if (outs.size() < 4) {
        *err = "ssd_mobilenet format requires 4 outputs (boxes, classes, scores, num_detections)";
        return false;
      }
      // Map outputs by canonical SSD names when available; fall back to [0,1,2,3].
      size_t idx_boxes = 0, idx_classes = 1, idx_scores = 2, idx_num = 3;
      for (size_t i = 0; i < output_names_.size(); ++i) {
        if (output_names_[i].find("box") != std::string::npos) idx_boxes = i;
        else if (output_names_[i].find("class") != std::string::npos) idx_classes = i;
        else if (output_names_[i].find("score") != std::string::npos) idx_scores = i;
        else if (output_names_[i].find("num") != std::string::npos) idx_num = i;
      }
      std::vector<int64_t> box_dims, cls_dims, scr_dims, num_dims;
      const float *boxes = nullptr, *classes = nullptr, *scores = nullptr, *num_det = nullptr;
      if (!GetOutputTensorInfo(outs[idx_boxes], &box_dims, &boxes, err) ||
          !GetOutputTensorInfo(outs[idx_classes], &cls_dims, &classes, err) ||
          !GetOutputTensorInfo(outs[idx_scores], &scr_dims, &scores, err) ||
          !GetOutputTensorInfo(outs[idx_num], &num_dims, &num_det, err)) {
        return false;
      }
      const int max_n = box_dims.size() >= 2 ? static_cast<int>(box_dims[1]) : 0;
      const int reported = num_det ? static_cast<int>(std::lround(num_det[0])) : max_n;
      const int count = std::max(0, std::min(max_n, reported));
      for (int i = 0; i < count; ++i) {
        const float score = scores[i];
        if (score < conf_threshold_) continue;
        const int cid = static_cast<int>(std::lround(classes[i]));
        Detection d;
        // SSD-MobileNet outputs normalized [ymin, xmin, ymax, xmax].
        d.y1 = detail::Clamp01(boxes[i * 4 + 0]);
        d.x1 = detail::Clamp01(boxes[i * 4 + 1]);
        d.y2 = detail::Clamp01(boxes[i * 4 + 2]);
        d.x2 = detail::Clamp01(boxes[i * 4 + 3]);
        d.score = score;
        d.class_id = cid;
        d.label = LabelFor(fmt, cid);
        dets->push_back(std::move(d));
      }
      return true;
    }

    if (fmt == OutputFormat::kGridScores) {
      std::vector<int64_t> dims;
      const float* data = nullptr;
      if (!GetOutputTensorInfo(outs[0], &dims, &data, err)) return false;
      if (dims.size() != 4 || dims[0] != 1 || dims[1] <= 0 || dims[2] <= 0 || dims[3] <= 0) {
        *err = "grid_scores expects [1, C, Gy, Gx] output tensor";
        return false;
      }
      const int num_classes = static_cast<int>(dims[1]);
      const int gy = static_cast<int>(dims[2]);
      const int gx = static_cast<int>(dims[3]);
      const float cell_w = 1.0f / static_cast<float>(gx);
      const float cell_h = 1.0f / static_cast<float>(gy);
      const size_t plane = static_cast<size_t>(gy) * static_cast<size_t>(gx);
      for (int c = 0; c < num_classes; ++c) {
        const float* scores = data + static_cast<size_t>(c) * plane;
        for (int y = 0; y < gy; ++y) {
          for (int x = 0; x < gx; ++x) {
            const float s = scores[static_cast<size_t>(y) * gx + x];
            if (s < conf_threshold_) continue;
            Detection d;
            // Anchor box centered at grid cell covering 2.2x2.2 cells.
            const float cx = (static_cast<float>(x) + 0.5f) * cell_w;
            const float cy = (static_cast<float>(y) + 0.5f) * cell_h;
            d.x1 = detail::Clamp01(cx - 1.1f * cell_w);
            d.y1 = detail::Clamp01(cy - 1.1f * cell_h);
            d.x2 = detail::Clamp01(cx + 1.1f * cell_w);
            d.y2 = detail::Clamp01(cy + 1.1f * cell_h);
            d.score = s;
            d.class_id = c;
            d.label = LabelFor(fmt, c);
            dets->push_back(std::move(d));
          }
        }
      }
      return true;
    }

    if (fmt == OutputFormat::kYoloV5) {
      // YOLOv5 / YOLOX: [1, A, 5+C] (or [1, 5+C, A]) where attr 4 is objectness.
      std::vector<int64_t> dims;
      const float* data = nullptr;
      if (!GetOutputTensorInfo(outs[0], &dims, &data, err)) return false;
      if (dims.size() != 3 || dims[0] != 1) {
        *err = "yolov5 format expects [1, A, 5+C] or [1, 5+C, A] output tensor";
        return false;
      }
      // Prefer [1, A, 5+C] when last dim >= 6; only transpose if dims[1] >= 6 and dims[2] > dims[1]*4.
      const bool channels_first = (dims[1] >= 6 && dims[2] > dims[1] * 4);
      const int num_attrs = static_cast<int>(channels_first ? dims[1] : dims[2]);
      const int num_anchors = static_cast<int>(channels_first ? dims[2] : dims[1]);
      if (num_attrs < 6) {
        *err = "yolov5 output must have at least 6 channels (cx,cy,w,h,obj,class...)";
        return false;
      }
      const int num_classes = num_attrs - 5;
      const float inv_w = img_w > 0 ? (1.0f / static_cast<float>(img_w)) : 1.0f;
      const float inv_h = img_h > 0 ? (1.0f / static_cast<float>(img_h)) : 1.0f;

      auto at = [&](int attr, int anchor) -> float {
        return channels_first ? data[static_cast<size_t>(attr) * num_anchors + anchor]
                              : data[static_cast<size_t>(anchor) * num_attrs + attr];
      };

      for (int a = 0; a < num_anchors; ++a) {
        const float obj = at(4, a);
        if (obj < conf_threshold_) continue;
        int best_cls = -1;
        float best_score = conf_threshold_;
        for (int c = 0; c < num_classes; ++c) {
          const float s = obj * at(5 + c, a);
          if (s >= best_score) {
            best_score = s;
            best_cls = c;
          }
        }
        if (best_cls < 0) continue;
        float cx = at(0, a);
        float cy = at(1, a);
        float bw = at(2, a);
        float bh = at(3, a);
        if (bw > 1.5f || bh > 1.5f || cx > 1.5f || cy > 1.5f) {
          cx *= inv_w;
          cy *= inv_h;
          bw *= inv_w;
          bh *= inv_h;
        }
        Detection d;
        d.x1 = detail::Clamp01(cx - 0.5f * bw);
        d.y1 = detail::Clamp01(cy - 0.5f * bh);
        d.x2 = detail::Clamp01(cx + 0.5f * bw);
        d.y2 = detail::Clamp01(cy + 0.5f * bh);
        d.score = best_score;
        d.class_id = best_cls;
        d.label = LabelFor(fmt, best_cls);
        dets->push_back(std::move(d));
      }
      return true;
    }

    // YOLOv8/v11: [1, 4+C, A] or [1, A, 4+C]
    std::vector<int64_t> dims;
    const float* data = nullptr;
    if (!GetOutputTensorInfo(outs[0], &dims, &data, err)) return false;
    if (dims.size() != 3 || dims[0] != 1) {
      *err = "yolov8 format expects [1, 4+C, A] or [1, A, 4+C] output tensor";
      return false;
    }
    const bool channels_first = dims[1] < dims[2];
    const int num_attrs = static_cast<int>(channels_first ? dims[1] : dims[2]);
    const int num_anchors = static_cast<int>(channels_first ? dims[2] : dims[1]);
    if (num_attrs < 5) {
      *err = "yolov8 output must have at least 5 channels (cx,cy,w,h,class...)";
      return false;
    }
    const int num_classes = num_attrs - 4;
    const float inv_w = img_w > 0 ? (1.0f / static_cast<float>(img_w)) : 1.0f;
    const float inv_h = img_h > 0 ? (1.0f / static_cast<float>(img_h)) : 1.0f;

    auto at = [&](int attr, int anchor) -> float {
      return channels_first ? data[static_cast<size_t>(attr) * num_anchors + anchor]
                            : data[static_cast<size_t>(anchor) * num_attrs + attr];
    };

    for (int a = 0; a < num_anchors; ++a) {
      int best_cls = -1;
      float best_score = conf_threshold_;
      for (int c = 0; c < num_classes; ++c) {
        const float s = at(4 + c, a);
        if (s >= best_score) {
          best_score = s;
          best_cls = c;
        }
      }
      if (best_cls < 0) continue;
      float cx = at(0, a);
      float cy = at(1, a);
      float bw = at(2, a);
      float bh = at(3, a);
      // Normalize pixel-space YOLO coords to [0, 1] when > 1.5.
      if (bw > 1.5f || bh > 1.5f || cx > 1.5f || cy > 1.5f) {
        cx *= inv_w;
        cy *= inv_h;
        bw *= inv_w;
        bh *= inv_h;
      }
      Detection d;
      d.x1 = detail::Clamp01(cx - 0.5f * bw);
      d.y1 = detail::Clamp01(cy - 0.5f * bh);
      d.x2 = detail::Clamp01(cx + 0.5f * bw);
      d.y2 = detail::Clamp01(cy + 0.5f * bh);
      d.score = best_score;
      d.class_id = best_cls;
      d.label = LabelFor(fmt, best_cls);
      dets->push_back(std::move(d));
    }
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
  std::vector<std::string> custom_labels_;
  OutputFormat output_format_ = OutputFormat::kAuto;

  bool input_is_uint8_ = false;
  bool input_is_nhwc_ = false;
  bool fail_on_corrupt_frame_ = false;
  bool swap_rb_ = false;
  int req_input_width_ = 0;
  int req_input_height_ = 0;
  int model_width_ = 0;
  int model_height_ = 0;
  int max_detections_ = 50;
  float scale_ = 1.0f / 255.0f;
  float mean_[3] = {0.0f, 0.0f, 0.0f};
  float std_[3] = {1.0f, 1.0f, 1.0f};
  float conf_threshold_ = 0.25f;
  float iou_threshold_ = 0.45f;

  std::atomic<int64_t> frames_inferred_{0};
  std::atomic<int64_t> detections_total_{0};
  std::atomic<int64_t> total_infer_us_{0};
};

}  // namespace lmflow_onnx

#endif  // LMFLOW_ONNX_DETECT_HPP_
