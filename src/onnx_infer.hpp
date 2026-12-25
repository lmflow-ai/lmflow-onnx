#ifndef LMFLOW_ONNX_INFER_HPP_
#define LMFLOW_ONNX_INFER_HPP_

#include <onnxruntime_c_api.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstring>
#include <iomanip>
#include <memory>
#include <sstream>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

#include <lmflow/flow.hpp>
#if defined(__has_include)
#if __has_include(<lmflow/gpu_buffer.hpp>)
#include <lmflow/gpu_buffer.hpp>
#define LMFLOW_ONNX_INFER_HAS_GPU_BUFFER 1
#endif
#endif

#include "ort_common.hpp"

namespace lmflow_onnx {

// General-purpose, model-agnostic, multi-input / multi-output ONNX Runtime
// pure-tensor inference kernel.
//
// Capabilities:
// - Arbitrary number of connected input ports (>= 1) and output ports (>= 1).
// - All 9 LMFlow tensor dtypes (U8, I8, U16, I16, I32, I64, F16, F32, F64)
//   plus ONNX BOOL <-> LMFLOW_DTYPE_U8.
// - Arbitrary tensor rank 1..LMFLOW_MAX_DIMS (8), dynamic batch/spatial dims,
//   and 0D ONNX scalar outputs (wrapped as 1D [1] with metadata onnx_scalar=true).
// - Zero-copy input wrapping when incoming CPU Buffer (or mapped LMFlowGpuBuffer)
//   is contiguous and matches the model dtype; automatic strided fallback otherwise.
// - Optional auto_batch=true to prepend batch dim [1, ...] when incoming rank is
//   model_rank - 1 (e.g. wiring directly after ImageToTensor [C, H, W]).
// - Flexible port <-> ONNX tensor name binding via input_names/output_names,
//   input_map/output_map, exact LMFlow port name match, or positional order.
// - Full Execution Provider selection via provider ("cpu", "auto", "cuda",
//   "tensorrt", "coreml", "dml", "rocm", "openvino", "dnnl", "xnnpack", or
//   comma-separated fallback lists like "cuda,cpu"), device_id, provider_options.
// - Thread-safe Process() for concurrent max_in_flight > 1 workers.
class OnnxInfer final : public lmflow::Kernel {
 public:
  struct TensorSpec {
    std::string name;
    ONNXTensorElementDataType dtype = ONNX_TENSOR_ELEMENT_DATA_TYPE_UNDEFINED;
    std::vector<int64_t> dims;  // negative / 0 dims indicate dynamic axes
  };

  static void GetContract(lmflow::Contract& c) {
    const size_t n_in = c.NumInputs();
    const size_t n_out = c.NumOutputs();
    if (n_in == 0 || n_out == 0) {
      throw std::invalid_argument(
          "OnnxInfer requires at least 1 input port and 1 output port");
    }
#if defined(LMFLOW_ONNX_INFER_HAS_GPU_BUFFER)
    lmflow::gpu::RegisterType();
    for (size_t i = 0; i < n_in; ++i) c.InputSetAny(i);
#else
    for (size_t i = 0; i < n_in; ++i) c.InputSetBuiltin(i, LMFLOW_TYPE_BUFFER);
#endif
    for (size_t j = 0; j < n_out; ++j) c.OutputSetBuiltin(j, LMFLOW_TYPE_BUFFER);
  }

  ~OnnxInfer() override { ReleaseSession(); }

  lmflow::Status Initialize(lmflow::Context& cc) override {
#if defined(LMFLOW_ONNX_INFER_HAS_GPU_BUFFER)
    lmflow::gpu::RegisterType();
#endif
    ReleaseSession();

    api_ = detail::GetOrtApi();
    if (!api_) return cc.Fail("OnnxInfer: failed to initialize ONNX Runtime C API");

    const char* model_path = nullptr;
    if (cc.RequireOption("model_path", &model_path) != LMFLOW_OK || !model_path ||
        !*model_path) {
      return cc.Fail("OnnxInfer: required option 'model_path' is missing");
    }
    model_path_ = model_path;

    auto_batch_ = cc.OptionBool("auto_batch", false);
    forward_metadata_ = cc.OptionBool("forward_metadata", true);

    std::string err;
    if (!detail::ParseSessionConfig(cc, &session_cfg_, &err)) {
      return cc.Fail(("OnnxInfer: " + err).c_str());
    }

    bool has_in_names = false;
    bool has_out_names = false;
    bool has_in_map = false;
    bool has_out_map = false;
    std::vector<std::string> opt_in_names;
    std::vector<std::string> opt_out_names;
    std::vector<std::pair<std::string, std::string>> opt_in_map;
    std::vector<std::pair<std::string, std::string>> opt_out_map;
    const char* raw_json = cc.OptionsJson();

    if (!detail::ParseJsonStringArray(raw_json, "input_names", &opt_in_names, &has_in_names, &err) ||
        !detail::ParseJsonStringArray(raw_json, "output_names", &opt_out_names, &has_out_names, &err) ||
        !detail::ParseJsonStringMap(raw_json, "input_map", &opt_in_map, &has_in_map, &err) ||
        !detail::ParseJsonStringMap(raw_json, "output_map", &opt_out_map, &has_out_map, &err)) {
      return cc.Fail(("OnnxInfer: " + err).c_str());
    }
    if (has_in_names && has_in_map) {
      return cc.Fail("OnnxInfer: specify either 'input_names' or 'input_map', not both");
    }
    if (has_out_names && has_out_map) {
      return cc.Fail("OnnxInfer: specify either 'output_names' or 'output_map', not both");
    }

    if (!detail::CreateOrtSession(api_, model_path_, session_cfg_, &session_opts_, &session_,
                                  &mem_info_, &active_provider_, &err)) {
      ReleaseSession();
      return cc.Fail(("OnnxInfer: " + err).c_str());
    }

    if (!InspectModelMetadata(&err)) {
      ReleaseSession();
      return cc.Fail(("OnnxInfer: " + err).c_str());
    }

    if (!BindPorts(cc, has_in_names, opt_in_names, has_in_map, opt_in_map,
                   has_out_names, opt_out_names, has_out_map, opt_out_map, &err)) {
      ReleaseSession();
      return cc.Fail(("OnnxInfer: " + err).c_str());
    }

    std::ostringstream msg;
    msg << "OnnxInfer initialized model=" << model_path_
        << " provider=" << active_provider_
        << " inputs=[";
    for (size_t i = 0; i < bound_inputs_.size(); ++i) {
      if (i > 0) msg << ", ";
      msg << bound_inputs_[i].name << ":" << detail::OrtDTypeName(bound_inputs_[i].dtype);
    }
    msg << "] outputs=[";
    for (size_t j = 0; j < bound_outputs_.size(); ++j) {
      if (j > 0) msg << ", ";
      msg << bound_outputs_[j].name << ":" << detail::OrtDTypeName(bound_outputs_[j].dtype);
    }
    msg << "]";
    cc.LogInfo(msg.str().c_str());
    return lmflow::Status::Ok();
  }

  lmflow::Status BeginRun(lmflow::Context& /*cc*/) override {
    frames_inferred_.store(0, std::memory_order_relaxed);
    total_infer_us_.store(0, std::memory_order_relaxed);
    return lmflow::Status::Ok();
  }

  lmflow::Status Process(lmflow::Context& cc) override {
    if (!session_) return cc.Fail("OnnxInfer: session is not initialized");

    const size_t n_in = bound_inputs_.size();
    const size_t n_out = bound_outputs_.size();
    if (cc.NumInputs() != n_in || cc.NumOutputs() != n_out) {
      return cc.Fail("OnnxInfer: runtime port count mismatch");
    }

    // All scratch storage is local so Process() is thread-safe for max_in_flight > 1.
    std::vector<lmflow::Packet> in_packets(n_in);
    std::vector<std::vector<uint8_t>> scratch_buffers(n_in);
    std::vector<std::vector<int64_t>> feed_shapes(n_in);
    std::vector<OrtValue*> in_values(n_in, nullptr);
    std::vector<OrtValue*> out_values(n_out, nullptr);
#if defined(LMFLOW_ONNX_INFER_HAS_GPU_BUFFER)
    std::vector<std::unique_ptr<lmflow::gpu::HostMapGuard>> gpu_maps(n_in);
#endif

    // RAII guard ensures zero OrtValue leaks on any early error return.
    struct OrtValueCleanup {
      const OrtApi* api;
      std::vector<OrtValue*>* ins;
      std::vector<OrtValue*>* outs;
      ~OrtValueCleanup() {
        for (OrtValue* v : *ins) {
          if (v) api->ReleaseValue(v);
        }
        for (OrtValue* v : *outs) {
          if (v) api->ReleaseValue(v);
        }
      }
    } cleanup_guard{api_, &in_values, &out_values};

    std::string err;
    int64_t zero_copy_count = 0;

    for (size_t i = 0; i < n_in; ++i) {
      if (cc.InputIsEmpty(i)) {
        return cc.Fail(("OnnxInfer: input port " + std::to_string(i) + " ('" +
                        bound_inputs_[i].name + "') is empty")
                           .c_str());
      }
      in_packets[i] = cc.TakeInput(i);
      const TensorSpec& spec = bound_inputs_[i];

      bool wrapped = false;
#if defined(LMFLOW_ONNX_INFER_HAS_GPU_BUFFER)
      if (const LMFlowGpuBuffer* gpu = lmflow::gpu::TryGet(in_packets[i])) {
        try {
          gpu_maps[i] = std::make_unique<lmflow::gpu::HostMapGuard>(*gpu);
        } catch (const std::exception& e) {
          return cc.Fail(("OnnxInfer: input " + std::to_string(i) +
                          " GpuBuffer sync/host_map failed: " + e.what())
                             .c_str());
        }
        if (!gpu_maps[i]->data()) {
          return cc.Fail(("OnnxInfer: input " + std::to_string(i) +
                          " mapped GpuBuffer pointer is null")
                             .c_str());
        }
        if (gpu->ndim <= 0 || gpu->ndim > LMFLOW_MAX_DIMS) {
          return cc.Fail(("OnnxInfer: input " + std::to_string(i) +
                          " GpuBuffer must declare tensor shape (ndim 1..8)")
                             .c_str());
        }
        const ONNXTensorElementDataType got_ort = detail::LmflowToOrtDType(gpu->dtype);
        if (got_ort == ONNX_TENSOR_ELEMENT_DATA_TYPE_UNDEFINED || got_ort != spec.dtype) {
          return cc.Fail(("OnnxInfer: input " + std::to_string(i) + " ('" + spec.name +
                          "') GpuBuffer dtype mismatch: got " +
                          detail::LmflowDTypeName(gpu->dtype) + ", expected " +
                          detail::OrtDTypeName(spec.dtype))
                             .c_str());
        }
        if (!ResolveFeedShape(gpu->tensor_shape, static_cast<size_t>(gpu->ndim), spec,
                              &feed_shapes[i], &err)) {
          return cc.Fail(("OnnxInfer: input " + std::to_string(i) + " ('" + spec.name +
                          "') " + err)
                             .c_str());
        }
        const size_t elem_size = lmflow_dtype_size(gpu->dtype);
        size_t elem_count = 0;
        size_t byte_size = 0;
        if (!detail::TryComputeShapeByteSize(feed_shapes[i].data(), feed_shapes[i].size(),
                                             elem_size, &elem_count, &byte_size)) {
          return cc.Fail("OnnxInfer: GpuBuffer tensor size overflow");
        }
        if (gpu_maps[i]->byte_size() < byte_size) {
          return cc.Fail("OnnxInfer: mapped GpuBuffer smaller than tensor byte size");
        }
        if (!detail::CheckOrt(
                api_,
                api_->CreateTensorWithDataAsOrtValue(
                    mem_info_, const_cast<void*>(gpu_maps[i]->data()), byte_size,
                    feed_shapes[i].data(), feed_shapes[i].size(), spec.dtype,
                    &in_values[i]),
                &err)) {
          return cc.Fail(("OnnxInfer: CreateTensor(gpu) failed: " + err).c_str());
        }
        ++zero_copy_count;
        wrapped = true;
      }
#endif
      if (!wrapped) {
        LMFlowBuffer buf{};
        if (!in_packets[i].AsBuffer(&buf)) {
          return cc.Fail(("OnnxInfer: input port " + std::to_string(i) + " ('" + spec.name +
                          "') is not a Buffer packet")
                             .c_str());
        }
        if (buf.device != LMFLOW_DEVICE_CPU) {
          return cc.Fail(("OnnxInfer: input port " + std::to_string(i) +
                          " must be a CPU Buffer")
                             .c_str());
        }
        if (buf.ndim <= 0 || buf.ndim > LMFLOW_MAX_DIMS) {
          return cc.Fail(("OnnxInfer: input port " + std::to_string(i) +
                          " has invalid ndim")
                             .c_str());
        }

        const ONNXTensorElementDataType got_ort = detail::LmflowToOrtDType(buf.dtype);
        const bool bool_from_u8 =
            (spec.dtype == ONNX_TENSOR_ELEMENT_DATA_TYPE_BOOL &&
             buf.dtype == LMFLOW_DTYPE_U8);
        if (!bool_from_u8 &&
            (got_ort == ONNX_TENSOR_ELEMENT_DATA_TYPE_UNDEFINED || got_ort != spec.dtype)) {
          return cc.Fail(("OnnxInfer: input port " + std::to_string(i) + " ('" + spec.name +
                          "') dtype mismatch: got " + detail::LmflowDTypeName(buf.dtype) +
                          ", expected " + detail::OrtDTypeName(spec.dtype))
                             .c_str());
        }

        if (!ResolveFeedShape(buf.shape, static_cast<size_t>(buf.ndim), spec,
                              &feed_shapes[i], &err)) {
          return cc.Fail(("OnnxInfer: input port " + std::to_string(i) + " ('" + spec.name +
                          "') " + err)
                             .c_str());
        }

        const size_t elem_size = lmflow_dtype_size(buf.dtype);
        size_t elem_count = 0;
        size_t byte_size = 0;
        if (!detail::TryComputeShapeByteSize(feed_shapes[i].data(), feed_shapes[i].size(),
                                             elem_size, &elem_count, &byte_size)) {
          return cc.Fail("OnnxInfer: input tensor size overflow");
        }

        void* data_ptr = nullptr;
        if (byte_size == 0) {
          // Provide a valid non-null dummy address for 0-element tensors.
          scratch_buffers[i].resize(1, 0);
          data_ptr = scratch_buffers[i].data();
        } else if (!bool_from_u8 && detail::IsContiguousCpuBuffer(buf)) {
          if (!buf.data) {
            return cc.Fail(("OnnxInfer: input port " + std::to_string(i) +
                            " buffer data pointer is null")
                               .c_str());
          }
          data_ptr = buf.data;
          ++zero_copy_count;
        } else {
          if (!detail::CopyStridedBufferToContiguous(buf, &scratch_buffers[i], &err)) {
            return cc.Fail(("OnnxInfer: input port " + std::to_string(i) + ": " + err).c_str());
          }
          if (bool_from_u8) {
            for (uint8_t& b : scratch_buffers[i]) b = b ? 1u : 0u;
          }
          data_ptr = scratch_buffers[i].data();
        }

        if (!detail::CheckOrt(
                api_,
                api_->CreateTensorWithDataAsOrtValue(
                    mem_info_, data_ptr, byte_size, feed_shapes[i].data(),
                    feed_shapes[i].size(), spec.dtype, &in_values[i]),
                &err)) {
          return cc.Fail(("OnnxInfer: CreateTensor failed for input '" + spec.name +
                          "': " + err)
                             .c_str());
        }
      }
    }

    const auto t0 = std::chrono::steady_clock::now();
    OrtStatus* run_st = api_->Run(
        session_, nullptr, input_name_ptrs_.data(), in_values.data(), n_in,
        output_name_ptrs_.data(), n_out, out_values.data());
    const auto t1 = std::chrono::steady_clock::now();

    if (!detail::CheckOrt(api_, run_st, &err)) {
      return cc.Fail(("OnnxInfer: OrtApi::Run failed: " + err).c_str());
    }

    const int64_t infer_us =
        std::chrono::duration_cast<std::chrono::microseconds>(t1 - t0).count();
    const double infer_ms = static_cast<double>(infer_us) / 1000.0;

    std::vector<lmflow::Packet> out_packets;
    out_packets.reserve(n_out);

    for (size_t j = 0; j < n_out; ++j) {
      OrtValue* ov = out_values[j];
      if (!ov) {
        return cc.Fail(("OnnxInfer: ONNX output '" + bound_outputs_[j].name +
                        "' returned null OrtValue")
                           .c_str());
      }
      int is_tensor = 0;
      if (!detail::CheckOrt(api_, api_->IsTensor(ov, &is_tensor), &err) || !is_tensor) {
        return cc.Fail(("OnnxInfer: ONNX output '" + bound_outputs_[j].name +
                        "' is not a dense tensor")
                           .c_str());
      }

      OrtTensorTypeAndShapeInfo* info = nullptr;
      if (!detail::CheckOrt(api_, api_->GetTensorTypeAndShape(ov, &info), &err)) {
        return cc.Fail(("OnnxInfer: GetTensorTypeAndShape failed: " + err).c_str());
      }
      ONNXTensorElementDataType ort_dtype = ONNX_TENSOR_ELEMENT_DATA_TYPE_UNDEFINED;
      size_t ndim = 0;
      const bool info_ok =
          detail::CheckOrt(api_, api_->GetTensorElementType(info, &ort_dtype), &err) &&
          detail::CheckOrt(api_, api_->GetDimensionsCount(info, &ndim), &err);
      std::vector<int64_t> dims(ndim, 0);
      const bool dims_ok =
          info_ok &&
          (ndim == 0 ||
           detail::CheckOrt(api_, api_->GetDimensions(info, dims.data(), ndim), &err));
      api_->ReleaseTensorTypeAndShapeInfo(info);
      if (!dims_ok) {
        return cc.Fail(("OnnxInfer: output shape query failed: " + err).c_str());
      }

      bool is_bool = false;
      const int32_t lmflow_dtype = detail::OrtToLmflowDType(ort_dtype, &is_bool);
      if (lmflow_dtype < 0) {
        return cc.Fail(("OnnxInfer: unsupported ONNX output dtype '" +
                        std::string(detail::OrtDTypeName(ort_dtype)) + "' on output '" +
                        bound_outputs_[j].name + "'")
                           .c_str());
      }

      bool is_scalar = false;
      std::vector<int64_t> out_shape = dims;
      if (out_shape.empty()) {
        // LMFlowBuffer requires ndim >= 1; wrap 0D scalar as [1] with metadata flag.
        out_shape.push_back(1);
        is_scalar = true;
      }
      if (out_shape.size() > static_cast<size_t>(LMFLOW_MAX_DIMS)) {
        return cc.Fail(("OnnxInfer: output '" + bound_outputs_[j].name + "' rank " +
                        std::to_string(out_shape.size()) + " exceeds LMFLOW_MAX_DIMS (" +
                        std::to_string(LMFLOW_MAX_DIMS) + ")")
                           .c_str());
      }

      const size_t elem_size = lmflow_dtype_size(lmflow_dtype);
      size_t elem_count = 0;
      size_t byte_size = 0;
      if (!detail::TryComputeShapeByteSize(out_shape.data(), out_shape.size(), elem_size,
                                           &elem_count, &byte_size)) {
        return cc.Fail("OnnxInfer: output tensor size overflow");
      }

      void* ort_data = nullptr;
      if (byte_size > 0) {
        if (!detail::CheckOrt(api_, api_->GetTensorMutableData(ov, &ort_data), &err) ||
            !ort_data) {
          return cc.Fail(("OnnxInfer: GetTensorMutableData failed: " + err).c_str());
        }
      }

      LMFlowBuffer out_buf{};
      lmflow::Packet out_pkt =
          byte_size > 0
              ? lmflow::Packet::NewBufferUninitialized(static_cast<int32_t>(out_shape.size()),
                                                       out_shape.data(), lmflow_dtype, &out_buf)
              : lmflow::Packet::NewBuffer(static_cast<int32_t>(out_shape.size()),
                                          out_shape.data(), lmflow_dtype, &out_buf);
      if (out_pkt.IsEmpty() || (byte_size > 0 && !out_buf.data)) {
        return cc.Fail("OnnxInfer: failed to allocate output Buffer packet");
      }

      if (byte_size > 0) {
        if (is_bool) {
          const auto* src = static_cast<const uint8_t*>(ort_data);
          auto* dst = static_cast<uint8_t*>(out_buf.data);
          for (size_t k = 0; k < elem_count; ++k) dst[k] = src[k] ? 1u : 0u;
        } else {
          std::memcpy(out_buf.data, ort_data, byte_size);
        }
      }

      if (forward_metadata_ && n_in > 0) {
        detail::ForwardPacketMetadata(in_packets[0], out_pkt);
      }
      if (out_pkt.SetMetadata("inference_ms", infer_ms) != LMFLOW_OK ||
          out_pkt.SetMetadata("execution_provider", active_provider_.c_str()) != LMFLOW_OK ||
          out_pkt.SetMetadata("onnx_output_name", bound_outputs_[j].name.c_str()) != LMFLOW_OK ||
          (is_scalar && out_pkt.SetMetadata("onnx_scalar", true) != LMFLOW_OK)) {
        return cc.Fail("OnnxInfer: failed to attach output metadata");
      }

      out_packets.push_back(std::move(out_pkt));
    }

    frames_inferred_.fetch_add(1, std::memory_order_relaxed);
    total_infer_us_.fetch_add(infer_us, std::memory_order_relaxed);
    cc.CounterAdd("onnx.infer.frames_inferred", 1);
    if (zero_copy_count > 0) {
      cc.CounterAdd("onnx.infer.zero_copy_inputs", zero_copy_count);
    }

    const int64_t ts = cc.InputTimestamp();
    for (size_t j = 0; j < n_out; ++j) {
      cc.Emit(j, std::move(out_packets[j]).At(ts));
    }
    return lmflow::Status::Ok();
  }

  lmflow::Status EndRun(lmflow::Context& cc) override {
    const int64_t frames = frames_inferred_.load(std::memory_order_relaxed);
    const int64_t total_us = total_infer_us_.load(std::memory_order_relaxed);
    const double avg_ms = frames > 0 ? (static_cast<double>(total_us) / 1000.0 / frames) : 0.0;
    std::ostringstream os;
    os << std::fixed << std::setprecision(2)
       << "OnnxInfer run complete: frames=" << frames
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
    if (num_inputs == 0 || num_outputs == 0) {
      *err = "ONNX model must have at least 1 input and 1 output";
      return false;
    }

    auto read_spec = [&](bool is_input, size_t idx, TensorSpec* spec) -> bool {
      char* raw_name = nullptr;
      OrtStatus* name_st =
          is_input ? api_->SessionGetInputName(session_, idx, allocator, &raw_name)
                   : api_->SessionGetOutputName(session_, idx, allocator, &raw_name);
      if (!detail::CheckOrt(api_, name_st, err)) return false;
      spec->name = raw_name ? raw_name : "";
      if (OrtStatus* free_st = api_->AllocatorFree(allocator, raw_name)) {
        api_->ReleaseStatus(free_st);
      }

      OrtTypeInfo* type_info = nullptr;
      OrtStatus* ti_st =
          is_input ? api_->SessionGetInputTypeInfo(session_, idx, &type_info)
                   : api_->SessionGetOutputTypeInfo(session_, idx, &type_info);
      if (!detail::CheckOrt(api_, ti_st, err)) return false;

      const OrtTensorTypeAndShapeInfo* tensor_info = nullptr;
      if (!detail::CheckOrt(api_, api_->CastTypeInfoToTensorInfo(type_info, &tensor_info), err) ||
          !tensor_info) {
        api_->ReleaseTypeInfo(type_info);
        *err = std::string("model ") + (is_input ? "input" : "output") + " '" + spec->name +
               "' is not a dense tensor";
        return false;
      }

      size_t ndim = 0;
      const bool ok =
          detail::CheckOrt(api_, api_->GetTensorElementType(tensor_info, &spec->dtype), err) &&
          detail::CheckOrt(api_, api_->GetDimensionsCount(tensor_info, &ndim), err);
      if (!ok) {
        api_->ReleaseTypeInfo(type_info);
        return false;
      }
      spec->dims.assign(ndim, -1);
      if (ndim > 0 &&
          !detail::CheckOrt(api_, api_->GetDimensions(tensor_info, spec->dims.data(), ndim), err)) {
        api_->ReleaseTypeInfo(type_info);
        return false;
      }
      api_->ReleaseTypeInfo(type_info);
      return true;
    };

    model_inputs_.clear();
    model_inputs_.resize(num_inputs);
    for (size_t i = 0; i < num_inputs; ++i) {
      if (!read_spec(true, i, &model_inputs_[i])) return false;
    }

    model_outputs_.clear();
    model_outputs_.resize(num_outputs);
    for (size_t j = 0; j < num_outputs; ++j) {
      if (!read_spec(false, j, &model_outputs_[j])) return false;
    }
    return true;
  }

  bool BindPorts(
      const lmflow::Context& cc,
      bool has_in_names, const std::vector<std::string>& opt_in_names,
      bool has_in_map, const std::vector<std::pair<std::string, std::string>>& opt_in_map,
      bool has_out_names, const std::vector<std::string>& opt_out_names,
      bool has_out_map, const std::vector<std::pair<std::string, std::string>>& opt_out_map,
      std::string* err) {
    const size_t n_in = cc.NumInputs();
    const size_t n_out = cc.NumOutputs();
    if (n_in == 0 || n_out == 0) {
      *err = "requires at least 1 connected input and 1 connected output port";
      return false;
    }

    auto build_lookup = [](const std::vector<TensorSpec>& specs) {
      std::unordered_map<std::string, size_t> lut;
      for (size_t i = 0; i < specs.size(); ++i) lut[specs[i].name] = i;
      return lut;
    };
    const auto in_lut = build_lookup(model_inputs_);
    const auto out_lut = build_lookup(model_outputs_);

    auto resolve_side = [&](bool is_input, size_t n_ports,
                            const std::vector<TensorSpec>& specs,
                            const std::unordered_map<std::string, size_t>& lut,
                            bool has_names, const std::vector<std::string>& names_opt,
                            bool has_map,
                            const std::vector<std::pair<std::string, std::string>>& map_opt,
                            std::vector<TensorSpec>* bound_out) -> bool {
      const char* side = is_input ? "input" : "output";
      bound_out->clear();
      bound_out->reserve(n_ports);

      std::vector<std::string> resolved_names(n_ports);
      if (has_names) {
        if (names_opt.size() != n_ports) {
          *err = std::string(side) + "_names length (" + std::to_string(names_opt.size()) +
                 ") does not match connected " + side + " port count (" +
                 std::to_string(n_ports) + ")";
          return false;
        }
        resolved_names = names_opt;
      } else if (has_map) {
        std::unordered_map<std::string, std::string> mp;
        for (const auto& kv : map_opt) mp[kv.first] = kv.second;
        for (size_t i = 0; i < n_ports; ++i) {
          const char* pname = is_input ? cc.InputName(i) : cc.OutputName(i);
          std::string matched;
          if (pname && *pname) {
            auto it = mp.find(pname);
            if (it != mp.end()) matched = it->second;
          }
          if (matched.empty()) {
            auto it = mp.find(std::to_string(i));
            if (it != mp.end()) matched = it->second;
          }
          if (matched.empty()) {
            *err = std::string(side) + "_map has no entry for " + side + " port " +
                   std::to_string(i) +
                   (pname && *pname ? (std::string(" ('") + pname + "')") : "");
            return false;
          }
          resolved_names[i] = matched;
        }
      } else {
        // Try matching all connected port names directly against ONNX tensor names first.
        bool all_named_match = true;
        std::unordered_set<std::string> seen;
        for (size_t i = 0; i < n_ports; ++i) {
          const char* pname = is_input ? cc.InputName(i) : cc.OutputName(i);
          if (!pname || !*pname || lut.find(pname) == lut.end() || !seen.insert(pname).second) {
            all_named_match = false;
            break;
          }
          resolved_names[i] = pname;
        }
        if (!all_named_match) {
          if (n_ports > specs.size()) {
            *err = std::string("connected ") + side + " port count (" +
                   std::to_string(n_ports) + ") exceeds ONNX model " + side + " count (" +
                   std::to_string(specs.size()) + ")";
            return false;
          }
          for (size_t i = 0; i < n_ports; ++i) {
            resolved_names[i] = specs[i].name;
          }
        }
      }

      std::unordered_set<std::string> used;
      for (size_t i = 0; i < n_ports; ++i) {
        auto it = lut.find(resolved_names[i]);
        if (it == lut.end()) {
          *err = std::string(side) + " tensor '" + resolved_names[i] +
                 "' not found in ONNX model";
          return false;
        }
        if (is_input && !used.insert(resolved_names[i]).second) {
          *err = std::string("duplicate binding for ONNX input tensor '") +
                 resolved_names[i] + "'";
          return false;
        }
        bound_out->push_back(specs[it->second]);
      }

      if (is_input && bound_out->size() != specs.size()) {
        *err = "connected input port count (" + std::to_string(bound_out->size()) +
               ") must match ONNX model input count (" + std::to_string(specs.size()) + ")";
        return false;
      }
      return true;
    };

    if (!resolve_side(true, n_in, model_inputs_, in_lut, has_in_names, opt_in_names,
                      has_in_map, opt_in_map, &bound_inputs_) ||
        !resolve_side(false, n_out, model_outputs_, out_lut, has_out_names, opt_out_names,
                      has_out_map, opt_out_map, &bound_outputs_)) {
      return false;
    }

    input_name_ptrs_.clear();
    input_name_ptrs_.reserve(bound_inputs_.size());
    for (const auto& s : bound_inputs_) input_name_ptrs_.push_back(s.name.c_str());

    output_name_ptrs_.clear();
    output_name_ptrs_.reserve(bound_outputs_.size());
    for (const auto& s : bound_outputs_) output_name_ptrs_.push_back(s.name.c_str());
    return true;
  }

  bool ResolveFeedShape(const int64_t* raw_dims, size_t raw_ndim,
                        const TensorSpec& spec, std::vector<int64_t>* out_shape,
                        std::string* err) const {
    out_shape->clear();
    const size_t model_rank = spec.dims.size();

    if (auto_batch_ && model_rank >= 2 && raw_ndim + 1 == model_rank &&
        (spec.dims[0] <= 0 || spec.dims[0] == 1)) {
      out_shape->reserve(model_rank);
      out_shape->push_back(1);
      for (size_t i = 0; i < raw_ndim; ++i) out_shape->push_back(raw_dims[i]);
    } else {
      out_shape->assign(raw_dims, raw_dims + raw_ndim);
    }

    if (model_rank > 0 && out_shape->size() != model_rank) {
      *err = "rank mismatch: got " + std::to_string(out_shape->size()) + ", model expects " +
             std::to_string(model_rank);
      return false;
    }

    for (size_t d = 0; d < out_shape->size(); ++d) {
      if ((*out_shape)[d] < 0) {
        *err = "negative input dimension at axis " + std::to_string(d);
        return false;
      }
      if (d < model_rank && spec.dims[d] > 0 && (*out_shape)[d] != spec.dims[d]) {
        *err = "shape mismatch at axis " + std::to_string(d) + ": got " +
               std::to_string((*out_shape)[d]) + ", model expects " +
               std::to_string(spec.dims[d]);
        return false;
      }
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
  bool auto_batch_ = false;
  bool forward_metadata_ = true;

  std::vector<TensorSpec> model_inputs_;
  std::vector<TensorSpec> model_outputs_;
  std::vector<TensorSpec> bound_inputs_;
  std::vector<TensorSpec> bound_outputs_;
  std::vector<const char*> input_name_ptrs_;
  std::vector<const char*> output_name_ptrs_;

  std::atomic<int64_t> frames_inferred_{0};
  std::atomic<int64_t> total_infer_us_{0};
};

}  // namespace lmflow_onnx

#endif  // LMFLOW_ONNX_INFER_HPP_
