#ifndef LMFLOW_ONNX_ORT_COMMON_HPP_
#define LMFLOW_ONNX_ORT_COMMON_HPP_

#include <onnxruntime_c_api.h>

#if defined(__has_include)
#if __has_include(<dml_provider_factory.h>)
#include <dml_provider_factory.h>
#define LMFLOW_ONNX_HAS_DML_HEADER 1
#endif
#endif

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <mutex>
#include <string>
#include <utility>
#include <vector>

#include <lmflow/flow.hpp>

namespace lmflow_onnx {
namespace detail {

inline const OrtApi* GetOrtApi() {
  static const OrtApi* kApi = OrtGetApiBase()->GetApi(ORT_API_VERSION);
  return kApi;
}

// Process-wide singleton OrtEnv (ONNX Runtime recommends one OrtEnv per process).
inline OrtEnv* SharedOrtEnv(std::string* error_out) {
  static std::mutex mu;
  static OrtEnv* env = nullptr;
  std::lock_guard<std::mutex> lock(mu);
  if (env) return env;
  const OrtApi* api = GetOrtApi();
  if (!api) {
    if (error_out) *error_out = "failed to resolve ONNX Runtime C API";
    return nullptr;
  }
  OrtStatus* st = api->CreateEnv(ORT_LOGGING_LEVEL_WARNING, "lmflow_onnx", &env);
  if (st) {
    if (error_out) *error_out = api->GetErrorMessage(st);
    api->ReleaseStatus(st);
    env = nullptr;
    return nullptr;
  }
  return env;
}

inline bool CheckOrt(const OrtApi* api, OrtStatus* status, std::string* err) {
  if (!status) return true;
  if (err) *err = api->GetErrorMessage(status);
  api->ReleaseStatus(status);
  return false;
}

inline std::basic_string<ORTCHAR_T> ToOrtPath(const std::string& utf8) {
#if defined(_WIN32)
  std::wstring out;
  out.reserve(utf8.size());
  size_t i = 0;
  while (i < utf8.size()) {
    const unsigned char c = static_cast<unsigned char>(utf8[i]);
    uint32_t cp = 0;
    if (c < 0x80) {
      cp = c;
      ++i;
    } else if ((c & 0xE0) == 0xC0 && i + 1 < utf8.size()) {
      cp = ((c & 0x1Fu) << 6) | (static_cast<unsigned char>(utf8[i + 1]) & 0x3Fu);
      i += 2;
    } else if ((c & 0xF0) == 0xE0 && i + 2 < utf8.size()) {
      cp = ((c & 0x0Fu) << 12) |
           ((static_cast<unsigned char>(utf8[i + 1]) & 0x3Fu) << 6) |
           (static_cast<unsigned char>(utf8[i + 2]) & 0x3Fu);
      i += 3;
    } else if ((c & 0xF8) == 0xF0 && i + 3 < utf8.size()) {
      cp = ((c & 0x07u) << 18) |
           ((static_cast<unsigned char>(utf8[i + 1]) & 0x3Fu) << 12) |
           ((static_cast<unsigned char>(utf8[i + 2]) & 0x3Fu) << 6) |
           (static_cast<unsigned char>(utf8[i + 3]) & 0x3Fu);
      i += 4;
    } else {
      cp = c;
      ++i;
    }
    if (cp <= 0xFFFFu) {
      out.push_back(static_cast<wchar_t>(cp));
    } else {
      cp -= 0x10000u;
      out.push_back(static_cast<wchar_t>(0xD800u + (cp >> 10)));
      out.push_back(static_cast<wchar_t>(0xDC00u + (cp & 0x3FFu)));
    }
  }
  return out;
#else
  return utf8;
#endif
}

inline float Clamp01(float v) { return std::max(0.0f, std::min(1.0f, v)); }

inline std::string ToLowerAscii(const std::string& in) {
  std::string out;
  out.reserve(in.size());
  for (char ch : in) {
    out.push_back(static_cast<char>(std::tolower(static_cast<unsigned char>(ch))));
  }
  return out;
}

inline std::string TrimAscii(const std::string& in) {
  size_t b = 0;
  while (b < in.size() && std::isspace(static_cast<unsigned char>(in[b]))) ++b;
  size_t e = in.size();
  while (e > b && std::isspace(static_cast<unsigned char>(in[e - 1]))) --e;
  return in.substr(b, e - b);
}

// --- IEEE-754 float16 <-> float32 exact conversions (strict-aliasing safe) ---

inline uint16_t Float32ToFloat16Bits(float f) {
  uint32_t x = 0;
  std::memcpy(&x, &f, sizeof(uint32_t));
  const uint16_t sign = static_cast<uint16_t>((x >> 16) & 0x8000u);
  const uint32_t exp = (x >> 23) & 0xFFu;
  const uint32_t mant = x & 0x7FFFFFu;

  if (exp == 0xFFu) {
    // Inf or NaN
    if (mant == 0) return static_cast<uint16_t>(sign | 0x7C00u);
    uint16_t nan_mant = static_cast<uint16_t>(mant >> 13);
    if (nan_mant == 0) nan_mant = 1;
    return static_cast<uint16_t>(sign | 0x7C00u | nan_mant);
  }

  const int32_t unbiased = static_cast<int32_t>(exp) - 127;
  if (unbiased > 15) {
    return static_cast<uint16_t>(sign | 0x7C00u);  // overflow -> inf
  }
  if (unbiased < -24) {
    return sign;  // underflow -> signed zero
  }
  if (unbiased < -14) {
    // Subnormal half-float
    const uint32_t full_mant = mant | 0x800000u;
    const int shift = -14 - unbiased + 13;  // 14..24
    uint32_t sub = full_mant >> shift;
    const uint32_t rem = full_mant & ((1u << shift) - 1u);
    const uint32_t half = 1u << (shift - 1);
    if (rem > half || (rem == half && (sub & 1u) != 0u)) {
      ++sub;
    }
    return static_cast<uint16_t>(sign | sub);
  }

  uint32_t h_exp = static_cast<uint32_t>(unbiased + 15);
  uint32_t h_mant = mant >> 13;
  const uint32_t rem = mant & 0x1FFFu;
  if (rem > 0x1000u || (rem == 0x1000u && (h_mant & 1u) != 0u)) {
    ++h_mant;
    if (h_mant == 0x400u) {
      h_mant = 0;
      ++h_exp;
      if (h_exp >= 31u) return static_cast<uint16_t>(sign | 0x7C00u);
    }
  }
  return static_cast<uint16_t>(sign | (h_exp << 10) | h_mant);
}

inline float Float16BitsToFloat32(uint16_t h) {
  const uint32_t sign = static_cast<uint32_t>(h & 0x8000u) << 16;
  uint32_t exp = (h >> 10) & 0x1Fu;
  uint32_t mant = h & 0x3FFu;
  uint32_t bits = 0;

  if (exp == 0) {
    if (mant == 0) {
      bits = sign;
    } else {
      // Subnormal -> normalize
      exp = 1;
      while ((mant & 0x400u) == 0u) {
        mant <<= 1;
        --exp;
      }
      mant &= 0x3FFu;
      bits = sign | ((exp + (127u - 15u)) << 23) | (mant << 13);
    }
  } else if (exp == 31u) {
    bits = sign | 0x7F800000u | (mant << 13);
    if (mant != 0 && (bits & 0x7FFFFFu) == 0) bits |= 1u;
  } else {
    bits = sign | ((exp + (127u - 15u)) << 23) | (mant << 13);
  }

  float f = 0.0f;
  std::memcpy(&f, &bits, sizeof(float));
  return f;
}

// --- Bidirectional LMFlow <-> ONNX Runtime DType mapping ---

inline ONNXTensorElementDataType LmflowToOrtDType(int32_t dtype) {
  switch (dtype) {
    case LMFLOW_DTYPE_U8:
      return ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT8;
    case LMFLOW_DTYPE_I8:
      return ONNX_TENSOR_ELEMENT_DATA_TYPE_INT8;
    case LMFLOW_DTYPE_U16:
      return ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT16;
    case LMFLOW_DTYPE_I16:
      return ONNX_TENSOR_ELEMENT_DATA_TYPE_INT16;
    case LMFLOW_DTYPE_I32:
      return ONNX_TENSOR_ELEMENT_DATA_TYPE_INT32;
    case LMFLOW_DTYPE_I64:
      return ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64;
    case LMFLOW_DTYPE_F16:
      return ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT16;
    case LMFLOW_DTYPE_F32:
      return ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT;
    case LMFLOW_DTYPE_F64:
      return ONNX_TENSOR_ELEMENT_DATA_TYPE_DOUBLE;
    default:
      return ONNX_TENSOR_ELEMENT_DATA_TYPE_UNDEFINED;
  }
}

inline int32_t OrtToLmflowDType(ONNXTensorElementDataType ort_dtype,
                                bool* is_bool_out = nullptr) {
  if (is_bool_out) *is_bool_out = false;
  switch (ort_dtype) {
    case ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT8:
      return LMFLOW_DTYPE_U8;
    case ONNX_TENSOR_ELEMENT_DATA_TYPE_BOOL:
      if (is_bool_out) *is_bool_out = true;
      return LMFLOW_DTYPE_U8;
    case ONNX_TENSOR_ELEMENT_DATA_TYPE_INT8:
      return LMFLOW_DTYPE_I8;
    case ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT16:
      return LMFLOW_DTYPE_U16;
    case ONNX_TENSOR_ELEMENT_DATA_TYPE_INT16:
      return LMFLOW_DTYPE_I16;
    case ONNX_TENSOR_ELEMENT_DATA_TYPE_INT32:
      return LMFLOW_DTYPE_I32;
    case ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64:
      return LMFLOW_DTYPE_I64;
    case ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT16:
      return LMFLOW_DTYPE_F16;
    case ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT:
      return LMFLOW_DTYPE_F32;
    case ONNX_TENSOR_ELEMENT_DATA_TYPE_DOUBLE:
      return LMFLOW_DTYPE_F64;
    default:
      return -1;
  }
}

inline const char* OrtDTypeName(ONNXTensorElementDataType dtype) {
  switch (dtype) {
    case ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT:
      return "float32";
    case ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT8:
      return "uint8";
    case ONNX_TENSOR_ELEMENT_DATA_TYPE_INT8:
      return "int8";
    case ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT16:
      return "uint16";
    case ONNX_TENSOR_ELEMENT_DATA_TYPE_INT16:
      return "int16";
    case ONNX_TENSOR_ELEMENT_DATA_TYPE_INT32:
      return "int32";
    case ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64:
      return "int64";
    case ONNX_TENSOR_ELEMENT_DATA_TYPE_BOOL:
      return "bool";
    case ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT16:
      return "float16";
    case ONNX_TENSOR_ELEMENT_DATA_TYPE_DOUBLE:
      return "float64";
    case ONNX_TENSOR_ELEMENT_DATA_TYPE_STRING:
      return "string";
    case ONNX_TENSOR_ELEMENT_DATA_TYPE_BFLOAT16:
      return "bfloat16";
    default:
      return "unknown";
  }
}

inline const char* LmflowDTypeName(int32_t dtype) {
  switch (dtype) {
    case LMFLOW_DTYPE_U8:
      return "u8";
    case LMFLOW_DTYPE_I8:
      return "i8";
    case LMFLOW_DTYPE_U16:
      return "u16";
    case LMFLOW_DTYPE_I16:
      return "i16";
    case LMFLOW_DTYPE_I32:
      return "i32";
    case LMFLOW_DTYPE_I64:
      return "i64";
    case LMFLOW_DTYPE_F16:
      return "f16";
    case LMFLOW_DTYPE_F32:
      return "f32";
    case LMFLOW_DTYPE_F64:
      return "f64";
    default:
      return "unknown";
  }
}

// --- Contiguous layout check & generic N-D strided buffer packing ---

inline bool IsContiguousCpuBuffer(const LMFlowBuffer& buf) {
  const size_t elem_size = lmflow_dtype_size(buf.dtype);
  if (elem_size == 0 || buf.ndim <= 0 || buf.ndim > LMFLOW_MAX_DIMS) return false;
  bool has_zero = false;
  for (int i = 0; i < buf.ndim; ++i) {
    if (buf.shape[i] < 0 || buf.strides[i] < 0) return false;
    if (buf.shape[i] == 0) has_zero = true;
  }
  if (has_zero) return true;
  uint64_t expected = static_cast<uint64_t>(elem_size);
  for (int i = buf.ndim - 1; i >= 0; --i) {
    const int64_t extent = buf.shape[i];
    if (extent > 1) {
      if (static_cast<uint64_t>(buf.strides[i]) != expected) return false;
      if (expected > std::numeric_limits<uint64_t>::max() / static_cast<uint64_t>(extent)) {
        return false;
      }
      expected *= static_cast<uint64_t>(extent);
    }
  }
  return true;
}

inline bool TryComputeShapeByteSize(const int64_t* dims, size_t ndim, size_t elem_size,
                                    size_t* elem_count_out, size_t* byte_size_out) {
  if (elem_size == 0) return false;
  size_t count = 1;
  for (size_t i = 0; i < ndim; ++i) {
    if (dims[i] < 0) return false;
    const uint64_t d = static_cast<uint64_t>(dims[i]);
    if (d == 0) {
      count = 0;
      continue;
    }
    if (count > 0 &&
        d > static_cast<uint64_t>(std::numeric_limits<size_t>::max()) / count) {
      return false;
    }
    count *= static_cast<size_t>(d);
  }
  if (count > std::numeric_limits<size_t>::max() / elem_size) return false;
  if (elem_count_out) *elem_count_out = count;
  if (byte_size_out) *byte_size_out = count * elem_size;
  return true;
}

inline bool CopyStridedBufferToContiguous(const LMFlowBuffer& buf,
                                          std::vector<uint8_t>* out,
                                          std::string* err) {
  const size_t elem_size = lmflow_dtype_size(buf.dtype);
  if (elem_size == 0 || buf.ndim <= 0 || buf.ndim > LMFLOW_MAX_DIMS) {
    if (err) *err = "invalid buffer dtype or ndim";
    return false;
  }
  size_t elem_count = 0;
  size_t byte_size = 0;
  if (!TryComputeShapeByteSize(buf.shape, static_cast<size_t>(buf.ndim), elem_size,
                               &elem_count, &byte_size)) {
    if (err) *err = "invalid buffer shape or byte-size overflow";
    return false;
  }
  out->resize(byte_size);
  if (byte_size == 0) return true;
  if (!buf.data) {
    if (err) *err = "buffer data pointer is null";
    return false;
  }
  if (IsContiguousCpuBuffer(buf)) {
    std::memcpy(out->data(), buf.data, byte_size);
    return true;
  }

  // Iterative N-D odometer copy (supports arbitrary rank 1..LMFLOW_MAX_DIMS and any stride).
  const auto* src_base = static_cast<const uint8_t*>(buf.data);
  uint8_t* dst = out->data();
  const int ndim = buf.ndim;
  const int last_axis = ndim - 1;
  const int64_t inner_len = buf.shape[last_axis];
  const int64_t inner_stride = buf.strides[last_axis];
  const bool inner_contiguous = (inner_stride == static_cast<int64_t>(elem_size));

  int64_t coords[LMFLOW_MAX_DIMS] = {};
  for (;;) {
    int64_t byte_off = 0;
    for (int d = 0; d < last_axis; ++d) {
      byte_off += coords[d] * buf.strides[d];
    }
    const uint8_t* row_src = src_base + byte_off;
    if (inner_contiguous) {
      const size_t row_bytes = static_cast<size_t>(inner_len) * elem_size;
      std::memcpy(dst, row_src, row_bytes);
      dst += row_bytes;
    } else {
      for (int64_t k = 0; k < inner_len; ++k) {
        std::memcpy(dst, row_src + k * inner_stride, elem_size);
        dst += elem_size;
      }
    }
    int axis = last_axis - 1;
    while (axis >= 0) {
      ++coords[axis];
      if (coords[axis] < buf.shape[axis]) break;
      coords[axis] = 0;
      --axis;
    }
    if (axis < 0) break;
  }
  return true;
}

inline void ForwardPacketMetadata(const lmflow::Packet& src, lmflow::Packet& dst) {
  for (const std::string& key : src.MetadataKeys()) {
    int64_t iv = 0;
    if (src.Metadata(key.c_str(), &iv)) {
      dst.SetMetadata(key.c_str(), iv);
      continue;
    }
    double dv = 0.0;
    if (src.Metadata(key.c_str(), &dv)) {
      dst.SetMetadata(key.c_str(), dv);
      continue;
    }
    bool bv = false;
    if (src.Metadata(key.c_str(), &bv)) {
      dst.SetMetadata(key.c_str(), bv);
      continue;
    }
    const char* sv = nullptr;
    if (src.Metadata(key.c_str(), &sv) && sv) {
      std::string copy(sv);
      dst.SetMetadata(key.c_str(), copy.c_str());
    }
  }
}

// --- Lightweight strict JSON option parsers (zero external JSON deps) ---

inline bool ParseJsonString(const std::string& s, size_t& pos, std::string* out) {
  if (pos >= s.size() || s[pos] != '"') return false;
  ++pos;
  std::string result;
  while (pos < s.size()) {
    const char ch = s[pos++];
    if (ch == '"') {
      if (out) *out = std::move(result);
      return true;
    }
    if (ch == '\\') {
      if (pos >= s.size()) return false;
      const char esc = s[pos++];
      switch (esc) {
        case '"': result.push_back('"'); break;
        case '\\': result.push_back('\\'); break;
        case '/': result.push_back('/'); break;
        case 'b': result.push_back('\b'); break;
        case 'f': result.push_back('\f'); break;
        case 'n': result.push_back('\n'); break;
        case 'r': result.push_back('\r'); break;
        case 't': result.push_back('\t'); break;
        default: result.push_back(esc); break;
      }
    } else {
      result.push_back(ch);
    }
  }
  return false;
}

inline bool SkipJsonValue(const std::string& s, size_t& pos) {
  const auto skip_ws = [&]() {
    while (pos < s.size() && std::isspace(static_cast<unsigned char>(s[pos]))) ++pos;
  };
  skip_ws();
  if (pos >= s.size()) return false;
  const char ch = s[pos];
  if (ch == '"') {
    return ParseJsonString(s, pos, nullptr);
  }
  if (ch == '{' || ch == '[') {
    const char close = (ch == '{') ? '}' : ']';
    ++pos;
    skip_ws();
    if (pos < s.size() && s[pos] == close) {
      ++pos;
      return true;
    }
    while (pos < s.size()) {
      if (ch == '{') {
        if (!ParseJsonString(s, pos, nullptr)) return false;
        skip_ws();
        if (pos >= s.size() || s[pos] != ':') return false;
        ++pos;
      }
      if (!SkipJsonValue(s, pos)) return false;
      skip_ws();
      if (pos >= s.size()) return false;
      if (s[pos] == ',') {
        ++pos;
        continue;
      }
      if (s[pos] == close) {
        ++pos;
        return true;
      }
      return false;
    }
    return false;
  }
  const size_t start = pos;
  while (pos < s.size() && !std::isspace(static_cast<unsigned char>(s[pos])) &&
         s[pos] != ',' && s[pos] != ']' && s[pos] != '}') {
    ++pos;
  }
  return pos > start;
}

inline bool FindJsonObjectField(const std::string& s, const char* key,
                                size_t* value_pos_out, bool* found_out,
                                std::string* err) {
  *found_out = false;
  const auto skip_ws = [&](size_t& p) {
    while (p < s.size() && std::isspace(static_cast<unsigned char>(s[p]))) ++p;
  };
  size_t pos = 0;
  skip_ws(pos);
  if (pos >= s.size() || s[pos] != '{') return true;
  ++pos;
  while (pos < s.size()) {
    skip_ws(pos);
    if (pos >= s.size() || s[pos] == '}') return true;
    std::string cur_key;
    if (!ParseJsonString(s, pos, &cur_key)) {
      if (err) *err = "malformed key in options_json";
      return false;
    }
    skip_ws(pos);
    if (pos >= s.size() || s[pos] != ':') {
      if (err) *err = "missing ':' in options_json";
      return false;
    }
    ++pos;
    skip_ws(pos);
    if (cur_key == key) {
      *found_out = true;
      *value_pos_out = pos;
      return true;
    }
    if (!SkipJsonValue(s, pos)) {
      if (err) *err = "malformed value in options_json";
      return false;
    }
    skip_ws(pos);
    if (pos < s.size() && s[pos] == ',') ++pos;
  }
  return true;
}

inline bool ParseJsonFloatArray3(const char* raw_json, const char* key,
                                 float out[3], bool* found, std::string* err) {
  *found = false;
  if (!raw_json || !*raw_json) return true;
  const std::string s(raw_json);
  size_t pos = 0;
  if (!FindJsonObjectField(s, key, &pos, found, err)) return false;
  if (!*found) return true;

  const auto skip_ws = [&](size_t& p) {
    while (p < s.size() && std::isspace(static_cast<unsigned char>(s[p]))) ++p;
  };
  if (pos >= s.size() || s[pos] != '[') {
    *err = std::string("option '") + key + "' must be a 3-element numeric array";
    return false;
  }
  ++pos;
  for (int i = 0; i < 3; ++i) {
    skip_ws(pos);
    const char* start = s.c_str() + pos;
    char* end = nullptr;
    const double val = std::strtod(start, &end);
    if (end == start || !std::isfinite(val)) {
      *err = std::string("option '") + key + "' contains non-numeric or non-finite element";
      return false;
    }
    out[i] = static_cast<float>(val);
    pos = static_cast<size_t>(end - s.c_str());
    skip_ws(pos);
    if (i < 2) {
      if (pos >= s.size() || s[pos] != ',') {
        *err = std::string("option '") + key + "' must have exactly 3 elements";
        return false;
      }
      ++pos;
    }
  }
  if (pos >= s.size() || s[pos] != ']') {
    *err = std::string("option '") + key + "' must have exactly 3 elements";
    return false;
  }
  return true;
}

inline bool ParseJsonStringArray(const char* raw_json, const char* key,
                                 std::vector<std::string>* out, bool* found,
                                 std::string* err) {
  *found = false;
  out->clear();
  if (!raw_json || !*raw_json) return true;
  const std::string s(raw_json);
  size_t pos = 0;
  if (!FindJsonObjectField(s, key, &pos, found, err)) return false;
  if (!*found) return true;

  const auto skip_ws = [&](size_t& p) {
    while (p < s.size() && std::isspace(static_cast<unsigned char>(s[p]))) ++p;
  };
  if (pos >= s.size() || s[pos] != '[') {
    *err = std::string("option '") + key + "' must be a JSON string array";
    return false;
  }
  ++pos;
  skip_ws(pos);
  if (pos < s.size() && s[pos] == ']') return true;
  while (pos < s.size()) {
    skip_ws(pos);
    std::string elem;
    if (!ParseJsonString(s, pos, &elem)) {
      *err = std::string("option '") + key + "' must contain only strings";
      return false;
    }
    out->push_back(std::move(elem));
    skip_ws(pos);
    if (pos < s.size() && s[pos] == ',') {
      ++pos;
      continue;
    }
    if (pos < s.size() && s[pos] == ']') return true;
    *err = std::string("malformed array in option '") + key + "'";
    return false;
  }
  *err = std::string("unterminated array in option '") + key + "'";
  return false;
}

inline bool ParseJsonStringMap(
    const char* raw_json, const char* key,
    std::vector<std::pair<std::string, std::string>>* out, bool* found,
    std::string* err, bool allow_scalar_values = false) {
  *found = false;
  out->clear();
  if (!raw_json || !*raw_json) return true;
  const std::string s(raw_json);
  size_t pos = 0;
  if (!FindJsonObjectField(s, key, &pos, found, err)) return false;
  if (!*found) return true;

  const auto skip_ws = [&](size_t& p) {
    while (p < s.size() && std::isspace(static_cast<unsigned char>(s[p]))) ++p;
  };
  if (pos >= s.size() || s[pos] != '{') {
    *err = std::string("option '") + key + "' must be a JSON object";
    return false;
  }
  ++pos;
  skip_ws(pos);
  if (pos < s.size() && s[pos] == '}') return true;
  while (pos < s.size()) {
    skip_ws(pos);
    std::string k;
    if (!ParseJsonString(s, pos, &k)) {
      *err = std::string("option '") + key + "' has invalid object key";
      return false;
    }
    skip_ws(pos);
    if (pos >= s.size() || s[pos] != ':') {
      *err = std::string("option '") + key + "' missing ':'";
      return false;
    }
    ++pos;
    skip_ws(pos);
    std::string v;
    if (pos < s.size() && s[pos] == '"') {
      if (!ParseJsonString(s, pos, &v)) {
        *err = std::string("option '") + key + "' has unterminated string value";
        return false;
      }
    } else if (allow_scalar_values && pos < s.size() && s[pos] != '{' && s[pos] != '[') {
      const size_t vstart = pos;
      while (pos < s.size() && !std::isspace(static_cast<unsigned char>(s[pos])) &&
             s[pos] != ',' && s[pos] != '}') {
        ++pos;
      }
      if (pos == vstart) {
        *err = std::string("option '") + key + "' has empty value";
        return false;
      }
      v = s.substr(vstart, pos - vstart);
      if (v == "true") v = "1";
      else if (v == "false") v = "0";
    } else {
      *err = std::string("option '") + key + "' values must be strings";
      return false;
    }
    out->emplace_back(std::move(k), std::move(v));
    skip_ws(pos);
    if (pos < s.size() && s[pos] == ',') {
      ++pos;
      continue;
    }
    if (pos < s.size() && s[pos] == '}') return true;
    *err = std::string("malformed object in option '") + key + "'";
    return false;
  }
  *err = std::string("unterminated object in option '") + key + "'";
  return false;
}

// --- Shared Execution Provider & SessionOptions configuration ---

struct SessionConfig {
  int intra_op_threads = 1;
  int inter_op_threads = 1;
  int device_id = 0;
  std::string provider = "cpu";
  std::string graph_opt_level = "all";
  std::vector<std::pair<std::string, std::string>> provider_options;
};

inline bool ParseSessionConfig(const lmflow::Context& cc, SessionConfig* cfg,
                               std::string* err) {
  cfg->intra_op_threads = static_cast<int>(cc.OptionI64("intra_op_threads", 1));
  cfg->inter_op_threads = static_cast<int>(cc.OptionI64("inter_op_threads", 1));
  cfg->device_id = static_cast<int>(cc.OptionI64("device_id", 0));
  cfg->provider = TrimAscii(cc.OptionStr("provider", "cpu"));
  cfg->graph_opt_level = ToLowerAscii(TrimAscii(cc.OptionStr("graph_opt_level", "all")));

  if (cfg->intra_op_threads <= 0 || cfg->inter_op_threads <= 0) {
    *err = "intra_op_threads and inter_op_threads must be positive";
    return false;
  }
  if (cfg->device_id < 0) {
    *err = "device_id must be >= 0";
    return false;
  }
  if (cfg->provider.empty()) {
    cfg->provider = "cpu";
  }
  if (cfg->graph_opt_level != "disable" && cfg->graph_opt_level != "basic" &&
      cfg->graph_opt_level != "extended" && cfg->graph_opt_level != "all") {
    *err = "unsupported graph_opt_level '" + cfg->graph_opt_level +
           "' (expected disable, basic, extended, or all)";
    return false;
  }

  bool has_po = false;
  if (!ParseJsonStringMap(cc.OptionsJson(), "provider_options", &cfg->provider_options,
                          &has_po, err, /*allow_scalar_values=*/true)) {
    return false;
  }
  return true;
}

inline std::vector<std::string> GetAvailableProviders(const OrtApi* api) {
  std::vector<std::string> out;
  char** raw = nullptr;
  int count = 0;
  OrtStatus* st = api->GetAvailableProviders(&raw, &count);
  if (st) {
    api->ReleaseStatus(st);
    return out;
  }
  out.reserve(static_cast<size_t>(std::max(0, count)));
  for (int i = 0; i < count; ++i) {
    if (raw[i]) out.emplace_back(raw[i]);
  }
  OrtStatus* rel_st = api->ReleaseAvailableProviders(raw, count);
  if (rel_st) api->ReleaseStatus(rel_st);
  return out;
}

inline std::string FormatStringList(const std::vector<std::string>& items) {
  std::string out = "[";
  for (size_t i = 0; i < items.size(); ++i) {
    if (i > 0) out += ", ";
    out += items[i];
  }
  out += "]";
  return out;
}

inline std::string CanonicalOrtProviderName(const std::string& token) {
  const std::string low = ToLowerAscii(TrimAscii(token));
  if (low == "cpu" || low == "cpuexecutionprovider") return "CPUExecutionProvider";
  if (low == "cuda" || low == "cudaexecutionprovider") return "CUDAExecutionProvider";
  if (low == "tensorrt" || low == "trt" || low == "tensorrtexecutionprovider") {
    return "TensorrtExecutionProvider";
  }
  if (low == "coreml" || low == "coremlexecutionprovider") return "CoreMLExecutionProvider";
  if (low == "dml" || low == "directml" || low == "dmlexecutionprovider") {
    return "DmlExecutionProvider";
  }
  if (low == "rocm" || low == "rocmexecutionprovider") return "ROCMExecutionProvider";
  if (low == "openvino" || low == "openvinoexecutionprovider") {
    return "OpenVINOExecutionProvider";
  }
  if (low == "dnnl" || low == "onednn" || low == "dnnlexecutionprovider") {
    return "DnnlExecutionProvider";
  }
  if (low == "xnnpack" || low == "xnnpackexecutionprovider") {
    return "XnnpackExecutionProvider";
  }
  if (low == "qnn" || low == "qnnexecutionprovider") return "QNNExecutionProvider";
  return TrimAscii(token);
}

inline bool TryAppendProvider(
    const OrtApi* api, OrtSessionOptions* opts, const std::string& canonical_name,
    int device_id,
    const std::vector<std::pair<std::string, std::string>>& extra_opts,
    std::string* err) {
  if (canonical_name == "CPUExecutionProvider") {
    return true;  // Always enabled as default/fallback in ONNX Runtime.
  }

  auto build_kv = [&](bool inject_device_id) {
    std::vector<std::pair<std::string, std::string>> pairs = extra_opts;
    if (inject_device_id) {
      bool has_dev = false;
      for (const auto& kv : pairs) {
        if (kv.first == "device_id") {
          has_dev = true;
          break;
        }
      }
      if (!has_dev) {
        pairs.emplace_back("device_id", std::to_string(device_id));
      }
    }
    return pairs;
  };

  if (canonical_name == "CUDAExecutionProvider") {
    OrtCUDAProviderOptionsV2* cuda_opts = nullptr;
    if (!CheckOrt(api, api->CreateCUDAProviderOptions(&cuda_opts), err)) return false;
    const auto pairs = build_kv(true);
    std::vector<const char*> keys, vals;
    keys.reserve(pairs.size());
    vals.reserve(pairs.size());
    for (const auto& kv : pairs) {
      keys.push_back(kv.first.c_str());
      vals.push_back(kv.second.c_str());
    }
    bool ok = CheckOrt(
        api, api->UpdateCUDAProviderOptions(cuda_opts, keys.data(), vals.data(), keys.size()),
        err);
    if (ok) {
      ok = CheckOrt(api, api->SessionOptionsAppendExecutionProvider_CUDA_V2(opts, cuda_opts),
                    err);
    }
    api->ReleaseCUDAProviderOptions(cuda_opts);
    return ok;
  }

  if (canonical_name == "TensorrtExecutionProvider") {
    OrtTensorRTProviderOptionsV2* trt_opts = nullptr;
    if (!CheckOrt(api, api->CreateTensorRTProviderOptions(&trt_opts), err)) return false;
    const auto pairs = build_kv(true);
    std::vector<const char*> keys, vals;
    keys.reserve(pairs.size());
    vals.reserve(pairs.size());
    for (const auto& kv : pairs) {
      keys.push_back(kv.first.c_str());
      vals.push_back(kv.second.c_str());
    }
    bool ok = CheckOrt(
        api,
        api->UpdateTensorRTProviderOptions(trt_opts, keys.data(), vals.data(), keys.size()),
        err);
    if (ok) {
      ok = CheckOrt(
          api, api->SessionOptionsAppendExecutionProvider_TensorRT_V2(opts, trt_opts), err);
    }
    api->ReleaseTensorRTProviderOptions(trt_opts);
    return ok;
  }

  if (canonical_name == "ROCMExecutionProvider") {
    OrtROCMProviderOptions* rocm_opts = nullptr;
    if (!CheckOrt(api, api->CreateROCMProviderOptions(&rocm_opts), err)) return false;
    const auto pairs = build_kv(true);
    std::vector<const char*> keys, vals;
    keys.reserve(pairs.size());
    vals.reserve(pairs.size());
    for (const auto& kv : pairs) {
      keys.push_back(kv.first.c_str());
      vals.push_back(kv.second.c_str());
    }
    bool ok = CheckOrt(
        api, api->UpdateROCMProviderOptions(rocm_opts, keys.data(), vals.data(), keys.size()),
        err);
    if (ok) {
      ok = CheckOrt(api, api->SessionOptionsAppendExecutionProvider_ROCM(opts, rocm_opts),
                    err);
    }
    api->ReleaseROCMProviderOptions(rocm_opts);
    return ok;
  }

  if (canonical_name == "OpenVINOExecutionProvider") {
    const auto pairs = build_kv(false);
    std::vector<const char*> keys, vals;
    keys.reserve(pairs.size());
    vals.reserve(pairs.size());
    for (const auto& kv : pairs) {
      keys.push_back(kv.first.c_str());
      vals.push_back(kv.second.c_str());
    }
    return CheckOrt(
        api,
        api->SessionOptionsAppendExecutionProvider_OpenVINO_V2(
            opts, keys.data(), vals.data(), keys.size()),
        err);
  }

  if (canonical_name == "DnnlExecutionProvider") {
    OrtDnnlProviderOptions* dnnl_opts = nullptr;
    if (!CheckOrt(api, api->CreateDnnlProviderOptions(&dnnl_opts), err)) return false;
    bool ok = true;
    if (!extra_opts.empty()) {
      std::vector<const char*> keys, vals;
      keys.reserve(extra_opts.size());
      vals.reserve(extra_opts.size());
      for (const auto& kv : extra_opts) {
        keys.push_back(kv.first.c_str());
        vals.push_back(kv.second.c_str());
      }
      ok = CheckOrt(
          api, api->UpdateDnnlProviderOptions(dnnl_opts, keys.data(), vals.data(), keys.size()),
          err);
    }
    if (ok) {
      ok = CheckOrt(api, api->SessionOptionsAppendExecutionProvider_Dnnl(opts, dnnl_opts),
                    err);
    }
    api->ReleaseDnnlProviderOptions(dnnl_opts);
    return ok;
  }

#if defined(LMFLOW_ONNX_HAS_DML_HEADER)
  if (canonical_name == "DmlExecutionProvider") {
    const OrtDmlApi* dml_api = nullptr;
    if (CheckOrt(api,
                 api->GetExecutionProviderApi(
                     "DML", ORT_API_VERSION, reinterpret_cast<const void**>(&dml_api)),
                 err) &&
        dml_api) {
      return CheckOrt(api, dml_api->SessionOptionsAppendExecutionProvider_DML(opts, device_id),
                      err);
    }
    return false;
  }
#endif

  // Generic ORT C API path: supports CoreML, XNNPACK, QNN, WebGPU, etc.
  std::string generic_name = canonical_name;
  if (canonical_name == "CoreMLExecutionProvider") generic_name = "CoreML";
  else if (canonical_name == "XnnpackExecutionProvider") generic_name = "XNNPACK";
  else if (canonical_name == "QNNExecutionProvider") generic_name = "QNN";
  else if (canonical_name == "DmlExecutionProvider") generic_name = "DML";

  std::vector<const char*> keys, vals;
  keys.reserve(extra_opts.size());
  vals.reserve(extra_opts.size());
  for (const auto& kv : extra_opts) {
    keys.push_back(kv.first.c_str());
    vals.push_back(kv.second.c_str());
  }
  return CheckOrt(
      api,
      api->SessionOptionsAppendExecutionProvider(
          opts, generic_name.c_str(), keys.data(), vals.data(), keys.size()),
      err);
}

inline bool CreateOrtSession(const OrtApi* api, const std::string& model_path,
                             const SessionConfig& cfg,
                             OrtSessionOptions** opts_out,
                             OrtSession** session_out,
                             OrtMemoryInfo** mem_info_out,
                             std::string* active_provider_out,
                             std::string* err) {
  *opts_out = nullptr;
  *session_out = nullptr;
  *mem_info_out = nullptr;

  OrtEnv* env = SharedOrtEnv(err);
  if (!env) return false;

  auto cleanup = [&]() {
    if (*session_out) {
      api->ReleaseSession(*session_out);
      *session_out = nullptr;
    }
    if (*opts_out) {
      api->ReleaseSessionOptions(*opts_out);
      *opts_out = nullptr;
    }
    if (*mem_info_out) {
      api->ReleaseMemoryInfo(*mem_info_out);
      *mem_info_out = nullptr;
    }
  };

  GraphOptimizationLevel opt_level = ORT_ENABLE_ALL;
  if (cfg.graph_opt_level == "disable") opt_level = ORT_DISABLE_ALL;
  else if (cfg.graph_opt_level == "basic") opt_level = ORT_ENABLE_BASIC;
  else if (cfg.graph_opt_level == "extended") opt_level = ORT_ENABLE_EXTENDED;

  if (!CheckOrt(api, api->CreateSessionOptions(opts_out), err) ||
      !CheckOrt(api, api->SetIntraOpNumThreads(*opts_out, cfg.intra_op_threads), err) ||
      !CheckOrt(api, api->SetInterOpNumThreads(*opts_out, cfg.inter_op_threads), err) ||
      !CheckOrt(api, api->SetSessionGraphOptimizationLevel(*opts_out, opt_level), err) ||
      !CheckOrt(api,
                api->CreateCpuMemoryInfo(OrtArenaAllocator, OrtMemTypeDefault, mem_info_out),
                err)) {
    cleanup();
    return false;
  }

  const std::vector<std::string> available = GetAvailableProviders(api);
  auto is_available = [&](const std::string& canonical) {
    return std::find(available.begin(), available.end(), canonical) != available.end();
  };

  std::vector<std::string> requested_tokens;
  const std::string low_provider = ToLowerAscii(cfg.provider);
  const bool is_auto = (low_provider == "auto");
  if (is_auto) {
    requested_tokens = {"cuda", "coreml", "dml", "rocm", "openvino", "dnnl", "cpu"};
  } else {
    size_t start = 0;
    while (start <= cfg.provider.size()) {
      const size_t comma = cfg.provider.find(',', start);
      const std::string tok = TrimAscii(
          comma == std::string::npos ? cfg.provider.substr(start)
                                     : cfg.provider.substr(start, comma - start));
      if (!tok.empty()) requested_tokens.push_back(tok);
      if (comma == std::string::npos) break;
      start = comma + 1;
    }
    if (requested_tokens.empty()) requested_tokens.push_back("cpu");
  }

  const bool allow_fallback = is_auto || (requested_tokens.size() > 1);
  std::vector<std::string> attached;
  std::string last_ep_err;

  for (const std::string& tok : requested_tokens) {
    const std::string canonical = CanonicalOrtProviderName(tok);
    if (canonical == "CPUExecutionProvider") {
      if (attached.empty()) attached.push_back("CPUExecutionProvider");
      break;
    }
    if (!is_available(canonical)) {
      last_ep_err = "provider '" + tok + "' (" + canonical + ") is not available";
      if (!allow_fallback) {
        cleanup();
        *err = "requested execution " + last_ep_err +
               " in this ONNX Runtime build; available_providers=" +
               FormatStringList(available);
        return false;
      }
      continue;
    }
    std::string ep_err;
    if (TryAppendProvider(api, *opts_out, canonical, cfg.device_id, cfg.provider_options,
                          &ep_err)) {
      attached.push_back(canonical);
      if (is_auto) break;  // auto picks the highest-priority working accelerator
    } else {
      last_ep_err = "failed to attach '" + canonical + "': " + ep_err;
      if (!allow_fallback) {
        cleanup();
        *err = last_ep_err;
        return false;
      }
    }
  }

  if (attached.empty()) {
    if (is_auto) {
      attached.push_back("CPUExecutionProvider");
    } else {
      cleanup();
      *err = "none of the requested execution providers '" + cfg.provider +
             "' could be enabled (" + last_ep_err + "); available_providers=" +
             FormatStringList(available);
      return false;
    }
  }

  const auto ort_model_path = ToOrtPath(model_path);
  if (!CheckOrt(api, api->CreateSession(env, ort_model_path.c_str(), *opts_out, session_out),
                err)) {
    cleanup();
    *err = "failed to load model '" + model_path + "': " + *err;
    return false;
  }

  if (active_provider_out) {
    active_provider_out->clear();
    for (size_t i = 0; i < attached.size(); ++i) {
      if (i > 0) *active_provider_out += ",";
      *active_provider_out += attached[i];
    }
  }
  return true;
}

}  // namespace detail
}  // namespace lmflow_onnx

#endif  // LMFLOW_ONNX_ORT_COMMON_HPP_
