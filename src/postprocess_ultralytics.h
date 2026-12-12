#ifndef _RKNN_POSTPROCESS_ULTRALYTICS_H_
#define _RKNN_POSTPROCESS_ULTRALYTICS_H_

#include <opencv2/core.hpp>

struct RknnApi;

cv::Mat post_process_ultralytics(RknnApi &app_ctx);

#endif //_RKNN_POSTPROCESS_ULTRALYTICS_H_