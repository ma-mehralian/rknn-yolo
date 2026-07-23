// Inspired by:
//    - https://github.com/airockchip/rknn_model_zoo/blob/main/examples/yolo11/cpp/postprocess.h
#ifndef _RKNN_YOLO11_DEMO_POSTPROCESS_H_
#define _RKNN_YOLO11_DEMO_POSTPROCESS_H_

#include <stdint.h>
#include <vector>

struct RknnApi;

int post_process(RknnApi *app_ctx, float conf_threshold, std::vector<float> &filterBoxes, std::vector<float> &objProbs, std::vector<int> &classId);


#endif //_RKNN_YOLO11_DEMO_POSTPROCESS_H_