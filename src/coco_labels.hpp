#ifndef LMFLOW_ONNX_COCO_LABELS_HPP_
#define LMFLOW_ONNX_COCO_LABELS_HPP_

#include <cstddef>
#include <string>
#include <vector>

namespace lmflow_onnx {

// 1-based COCO-91 label table used by ONNX Model Zoo SSD-MobileNetV1.
inline std::string Coco91Label(int class_id) {
  static const char* const kLabels[] = {
      "background", "person", "bicycle", "car", "motorcycle", "airplane", "bus",
      "train", "truck", "boat", "traffic light", "fire hydrant", "unused_12",
      "stop sign", "parking meter", "bench", "bird", "cat", "dog", "horse",
      "sheep", "cow", "elephant", "bear", "zebra", "giraffe", "unused_26",
      "backpack", "umbrella", "unused_29", "unused_30", "handbag", "tie",
      "suitcase", "frisbee", "skis", "snowboard", "sports ball", "kite",
      "baseball bat", "baseball glove", "skateboard", "surfboard",
      "tennis racket", "bottle", "unused_45", "wine glass", "cup", "fork",
      "knife", "spoon", "bowl", "banana", "apple", "sandwich", "orange",
      "broccoli", "carrot", "hot dog", "pizza", "donut", "cake", "chair",
      "couch", "potted plant", "bed", "unused_66", "dining table", "unused_68",
      "unused_69", "toilet", "unused_71", "tv", "laptop", "mouse", "remote",
      "keyboard", "cell phone", "microwave", "oven", "toaster", "sink",
      "refrigerator", "unused_83", "book", "clock", "vase", "scissors",
      "teddy bear", "hair drier", "toothbrush"};
  constexpr int kCount = static_cast<int>(sizeof(kLabels) / sizeof(kLabels[0]));
  if (class_id >= 0 && class_id < kCount) return kLabels[class_id];
  return "class_" + std::to_string(class_id);
}

// 0-based COCO-80 label table used by YOLOv5/v8/v11 ONNX models.
inline std::string Coco80Label(int class_id) {
  static const char* const kLabels[] = {
      "person", "bicycle", "car", "motorcycle", "airplane", "bus", "train",
      "truck", "boat", "traffic light", "fire hydrant", "stop sign",
      "parking meter", "bench", "bird", "cat", "dog", "horse", "sheep", "cow",
      "elephant", "bear", "zebra", "giraffe", "backpack", "umbrella", "handbag",
      "tie", "suitcase", "frisbee", "skis", "snowboard", "sports ball", "kite",
      "baseball bat", "baseball glove", "skateboard", "surfboard",
      "tennis racket", "bottle", "wine glass", "cup", "fork", "knife", "spoon",
      "bowl", "banana", "apple", "sandwich", "orange", "broccoli", "carrot",
      "hot dog", "pizza", "donut", "cake", "chair", "couch", "potted plant",
      "bed", "dining table", "toilet", "tv", "laptop", "mouse", "remote",
      "keyboard", "cell phone", "microwave", "oven", "toaster", "sink",
      "refrigerator", "book", "clock", "vase", "scissors", "teddy bear",
      "hair drier", "toothbrush"};
  constexpr int kCount = static_cast<int>(sizeof(kLabels) / sizeof(kLabels[0]));
  if (class_id >= 0 && class_id < kCount) return kLabels[class_id];
  return "class_" + std::to_string(class_id);
}

// Default 3-class labels for the bundled tiny_vision_detector.onnx demo model.
inline std::string GridDemoLabel(int class_id) {
  static const char* const kLabels[] = {"person", "vehicle", "warning"};
  constexpr int kCount = static_cast<int>(sizeof(kLabels) / sizeof(kLabels[0]));
  if (class_id >= 0 && class_id < kCount) return kLabels[class_id];
  return "class_" + std::to_string(class_id);
}

}  // namespace lmflow_onnx

#endif  // LMFLOW_ONNX_COCO_LABELS_HPP_
