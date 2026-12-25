#ifndef LMFLOW_ONNX_ORT_COMMON_HPP_
#define LMFLOW_ONNX_ORT_COMMON_HPP_

#include <onnxruntime_c_api.h>

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdlib>
#include <mutex>
#include <string>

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
  for (unsigned char ch : utf8) out.push_back(static_cast<wchar_t>(ch));
  return out;
#else
  return utf8;
#endif
}

inline float Clamp01(float v) { return std::max(0.0f, std::min(1.0f, v)); }

inline bool SkipJsonValue(const std::string& s, size_t& pos) {
  const auto skip_ws = [&]() {
    while (pos < s.size() && std::isspace(static_cast<unsigned char>(s[pos]))) ++pos;
  };
  skip_ws();
  if (pos >= s.size()) return false;
  const char ch = s[pos];
  if (ch == '"') {
    ++pos;
    while (pos < s.size()) {
      if (s[pos] == '\\') {
        pos += 2;
        if (pos > s.size()) return false;
        continue;
      }
      if (s[pos] == '"') {
        ++pos;
        return true;
      }
      ++pos;
    }
    return false;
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
        if (!SkipJsonValue(s, pos)) return false;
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

inline bool ParseJsonFloatArray3(const char* raw_json, const char* key,
                                 float out[3], bool* found, std::string* err) {
  *found = false;
  if (!raw_json || !*raw_json) return true;
  const std::string s(raw_json);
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
    if (s[pos] != '"') {
      *err = "malformed options_json";
      return false;
    }
    ++pos;
    std::string cur_key;
    while (pos < s.size() && s[pos] != '"') {
      if (s[pos] == '\\' && pos + 1 < s.size()) {
        cur_key.push_back(s[pos + 1]);
        pos += 2;
      } else {
        cur_key.push_back(s[pos++]);
      }
    }
    if (pos >= s.size() || s[pos] != '"') {
      *err = "unterminated key in options_json";
      return false;
    }
    ++pos;
    skip_ws(pos);
    if (pos >= s.size() || s[pos] != ':') {
      *err = "missing ':' in options_json";
      return false;
    }
    ++pos;
    skip_ws(pos);
    if (cur_key == key) {
      *found = true;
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
      ++pos;
      return true;
    }
    if (!SkipJsonValue(s, pos)) {
      *err = "malformed value in options_json";
      return false;
    }
    skip_ws(pos);
    if (pos < s.size() && s[pos] == ',') ++pos;
  }
  return true;
}

}  // namespace detail
}  // namespace lmflow_onnx

#endif  // LMFLOW_ONNX_ORT_COMMON_HPP_
