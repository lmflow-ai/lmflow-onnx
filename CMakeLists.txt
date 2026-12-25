cmake_minimum_required(VERSION 3.18)
project(lmflow_onnx VERSION 0.9.0 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

find_package(lmflow CONFIG REQUIRED)

# Locate ONNX Runtime via -DONNXRUNTIME_ROOT=<dir>, CMAKE_PREFIX_PATH, or system paths.
set(ONNXRUNTIME_ROOT "" CACHE PATH "Root directory of extracted ONNX Runtime archive (containing include/ and lib/)")
set(_ort_hints "")
if(ONNXRUNTIME_ROOT)
  list(APPEND _ort_hints "${ONNXRUNTIME_ROOT}")
endif()
if(DEFINED ENV{ONNXRUNTIME_ROOT})
  list(APPEND _ort_hints "$ENV{ONNXRUNTIME_ROOT}")
endif()

find_path(ONNXRUNTIME_INCLUDE_DIR
  NAMES onnxruntime_c_api.h
  HINTS ${_ort_hints}
  PATH_SUFFIXES include include/onnxruntime include/onnxruntime/core/session
)
find_library(ONNXRUNTIME_LIBRARY
  NAMES onnxruntime
  HINTS ${_ort_hints}
  PATH_SUFFIXES lib lib64
)
if(NOT ONNXRUNTIME_INCLUDE_DIR OR NOT ONNXRUNTIME_LIBRARY)
  message(FATAL_ERROR
    "ONNX Runtime not found. Pass -DONNXRUNTIME_ROOT=/path/to/onnxruntime-<platform>-<ver> "
    "containing include/onnxruntime_c_api.h and lib/libonnxruntime.{so,dylib,lib}.")
endif()
get_filename_component(ONNXRUNTIME_LIB_DIR "${ONNXRUNTIME_LIBRARY}" DIRECTORY)
message(STATUS "Found ONNX Runtime: ${ONNXRUNTIME_LIBRARY} (headers: ${ONNXRUNTIME_INCLUDE_DIR})")

# Build out-of-tree plugin binary (.so/.dylib/.dll) usable by both lmflow CLI and Python.
lmflow_add_plugin(lmflow_onnx
  src/plugin.cc
)
target_include_directories(lmflow_onnx PRIVATE
  "${CMAKE_CURRENT_SOURCE_DIR}/src"
  "${ONNXRUNTIME_INCLUDE_DIR}"
)
target_link_libraries(lmflow_onnx PRIVATE "${ONNXRUNTIME_LIBRARY}")
if(MSVC)
  target_compile_definitions(lmflow_onnx PRIVATE NOMINMAX _CRT_SECURE_NO_WARNINGS)
endif()
if(UNIX)
  set_target_properties(lmflow_onnx PROPERTIES
    BUILD_RPATH "${ONNXRUNTIME_LIB_DIR}"
    INSTALL_RPATH "${ONNXRUNTIME_LIB_DIR}"
  )
elseif(WIN32)
  file(GLOB _ort_runtime_dlls "${ONNXRUNTIME_LIB_DIR}/*.dll")
  if(_ort_runtime_dlls)
    add_custom_command(TARGET lmflow_onnx POST_BUILD
      COMMAND "${CMAKE_COMMAND}" -E copy_if_different ${_ort_runtime_dlls} "$<TARGET_FILE_DIR:lmflow_onnx>"
      COMMENT "Copying ONNX Runtime DLLs next to lmflow_onnx plugin"
    )
  endif()
endif()

include(CTest)
if(BUILD_TESTING)
  find_package(Python3 COMPONENTS Interpreter REQUIRED)

  set(_demo_assets_dir "${CMAKE_CURRENT_BINARY_DIR}/test_assets")
  set(_demo_model "${_demo_assets_dir}/tiny_vision_detector.onnx")
  set(_matting_model "${_demo_assets_dir}/tiny_matting_net.onnx")
  set(_multi_io_model "${_demo_assets_dir}/tiny_multi_io.onnx")
  set(_i64_bool_model "${_demo_assets_dir}/tiny_i64_bool.onnx")
  set(_fp16_seg_model "${_demo_assets_dir}/tiny_fp16_seg.onnx")
  set(_multiclass_seg_model "${_demo_assets_dir}/tiny_multiclass_seg.onnx")
  set(_yolov5_model "${_demo_assets_dir}/tiny_yolov5_head.onnx")
  set(_portrait_img "${_demo_assets_dir}/portrait.png")

  add_custom_command(
    OUTPUT "${_demo_model}" "${_matting_model}" "${_multi_io_model}"
           "${_i64_bool_model}" "${_fp16_seg_model}" "${_multiclass_seg_model}"
           "${_yolov5_model}" "${_portrait_img}"
    COMMAND "${Python3_EXECUTABLE}" "${CMAKE_CURRENT_SOURCE_DIR}/scripts/generate_demo_assets.py"
      --out-dir "${_demo_assets_dir}" --frames 30 --width 320 --height 240 --inject-corrupt 2
    DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/scripts/generate_demo_assets.py"
    COMMENT "Generating deterministic ONNX opset-17 models and test frames"
  )
  add_custom_target(lmflow_onnx_test_assets ALL DEPENDS
    "${_demo_model}" "${_matting_model}" "${_multi_io_model}"
    "${_i64_bool_model}" "${_fp16_seg_model}" "${_multiclass_seg_model}"
    "${_yolov5_model}" "${_portrait_img}")

  # 1. Standalone KernelRunner C++ unit test.
  add_executable(onnx_plugin_test tests/onnx_plugin_test.cc)
  target_include_directories(onnx_plugin_test PRIVATE
    "${CMAKE_CURRENT_SOURCE_DIR}/src"
    "${ONNXRUNTIME_INCLUDE_DIR}"
  )
  target_link_libraries(onnx_plugin_test PRIVATE lmflow::core_static "${ONNXRUNTIME_LIBRARY}")
  if(MSVC)
    target_compile_definitions(onnx_plugin_test PRIVATE NOMINMAX _CRT_SECURE_NO_WARNINGS)
  endif()
  if(UNIX)
    set_target_properties(onnx_plugin_test PROPERTIES BUILD_RPATH "${ONNXRUNTIME_LIB_DIR}")
  elseif(WIN32)
    file(GLOB _ort_test_runtime_dlls "${ONNXRUNTIME_LIB_DIR}/*.dll")
    if(_ort_test_runtime_dlls)
      add_custom_command(TARGET onnx_plugin_test POST_BUILD
        COMMAND "${CMAKE_COMMAND}" -E copy_if_different ${_ort_test_runtime_dlls} "$<TARGET_FILE_DIR:onnx_plugin_test>"
        COMMENT "Copying ONNX Runtime DLLs next to onnx_plugin_test"
      )
    endif()
  endif()
  add_dependencies(onnx_plugin_test lmflow_onnx_test_assets)
  add_test(NAME onnx_plugin_test COMMAND onnx_plugin_test "${_demo_model}" "${_matting_model}")

  # 2. CLI contract probing and flagship vision pipeline smoke test.
  if(TARGET lmflow::cli)
    add_test(
      NAME cli_onnx_contracts
      COMMAND "${Python3_EXECUTABLE}" -c
        "import json, os, subprocess, sys; env = dict(os.environ, LMFLOW_KERNEL_PATH=sys.argv[2]); out = subprocess.check_output([sys.argv[1], 'kernels', '--json', '--contracts'], env=env, text=True); by_name = {k['name']: k for k in json.loads(out)['kernels']}; [exec('assert by_name[n][\"contract\"][\"status\"] == \"declared\", by_name[n]') for n in ('OnnxDetect', 'OnnxDrawBoxes', 'OnnxJsonSink', 'OnnxSegment')]; ic = by_name['OnnxInfer']['contract']; assert ic['status'] == 'dynamic' and ic['inputs_dynamic'] and ic['outputs_dynamic'], ic; print('cli_onnx_contracts: OK (OnnxDetect, OnnxDrawBoxes, OnnxInfer[dynamic], OnnxJsonSink, OnnxSegment)')"
        "$<TARGET_FILE:lmflow::cli>"
        "$<TARGET_FILE_DIR:lmflow_onnx>"
    )

    # Optional cross-plugin end-to-end smoke tests when
    # plugins/lmflow-image build directory is supplied via -DLMFLOW_IMAGE_PLUGIN_DIR=<dir>.
    set(LMFLOW_IMAGE_PLUGIN_DIR "" CACHE PATH "Optional build directory containing liblmflow_image for cross-plugin CTests")
    if(LMFLOW_IMAGE_PLUGIN_DIR)
      add_test(
        NAME cli_human_silhouette_smoke
        COMMAND "${Python3_EXECUTABLE}"
          "${CMAKE_CURRENT_SOURCE_DIR}/python/run_silhouette.py"
          --cli "$<TARGET_FILE:lmflow::cli>"
          --plugin-dir "$<TARGET_FILE_DIR:lmflow_onnx>"
          --plugin-dir "${LMFLOW_IMAGE_PLUGIN_DIR}"
          --input "${_portrait_img}"
          --output "${CMAKE_CURRENT_BINARY_DIR}/cli_out/silhouette.png"
          --model "${_matting_model}"
          --preset tiny
          --guided-radius 4
          --guided-eps 0.001
          --feather-sigma 1.0
          --infer-threads 1
      )
      if(WIN32)
        set(_plugin_sep ";")
      else()
        set(_plugin_sep ":")
      endif()
      add_test(
        NAME cli_generic_onnx_infer_smoke
        COMMAND "${CMAKE_COMMAND}" -E env
          "LMFLOW_KERNEL_PATH=$<TARGET_FILE_DIR:lmflow_onnx>${_plugin_sep}${LMFLOW_IMAGE_PLUGIN_DIR}"
          "$<TARGET_FILE:lmflow::cli>" run
          "${CMAKE_CURRENT_SOURCE_DIR}/pipelines/generic_onnx_infer.yaml"
          --
          "input_path=${_portrait_img}"
          "model_path=${_matting_model}"
          "input_width=64"
          "input_height=64"
          "provider=auto"
          "infer_threads=1"
      )
    endif()

    add_test(
      NAME cli_vision_pipeline_smoke
      COMMAND "${CMAKE_COMMAND}" -E env
        "LMFLOW_KERNEL_PATH=$<TARGET_FILE_DIR:lmflow_onnx>"
        "$<TARGET_FILE:lmflow::cli>" run
        "${CMAKE_CURRENT_SOURCE_DIR}/pipelines/vision_detect.yaml"
        --trace "${CMAKE_CURRENT_BINARY_DIR}/vision.trace.json"
        --diag-dot "${CMAKE_CURRENT_BINARY_DIR}/vision.diag.dot"
        --
        "frames_pattern=${_demo_assets_dir}/frames/frame_%04d.png"
        "frame_count=30"
        "queue_capacity=64"
        "input_width=160"
        "input_height=160"
        "infer_threads=2"
        "infer_concurrency=2"
        "model_path=${_demo_model}"
        "fail_on_corrupt_frame=true"
        "high_sink_kernel=OnnxJsonSink"
        "high_sink_executor=post"
        "output_dir=${CMAKE_CURRENT_BINARY_DIR}/cli_out"
    )
  endif()
endif()
