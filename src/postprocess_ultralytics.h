// Inspired by:
//    - https://github.com/airockchip/rknn_model_zoo/blob/main/examples/yolo11/cpp/postprocess.h
#ifndef _RKNN_POSTPROCESS_ULTRALYTICS_H_
#define _RKNN_POSTPROCESS_ULTRALYTICS_H_


#include <opencv2/opencv.hpp>
#include <opencv2/dnn.hpp>

#include <iostream>
#include <vector>
#include <string>

class YoloTail
{
public:
    bool load(const std::string& modelPath,
              const std::vector<std::string>& inputNames)
    {
        try
        {
            net = cv::dnn::readNetFromONNX(modelPath);
            net.setPreferableBackend(cv::dnn::DNN_BACKEND_OPENCV);
            net.setPreferableTarget(cv::dnn::DNN_TARGET_CPU);

            if (inputNames.size() != 6)
                return false;

            inputNames_ = inputNames;

            return true;
        }
        catch (const cv::Exception& e)
        {
            std::cerr << "ONNX load error: " << e.what() << '\n';
            return false;
        }
    }

    cv::Mat forward(const std::vector<cv::Mat>& inputs)
    {
        if (inputs.size() != inputNames_.size())
            throw std::runtime_error("Invalid tail input count");

        for (size_t i = 0; i < inputs.size(); ++i)
        {
            // Each input must be an N-dimensional CV_32F tensor.
            net.setInput(inputs[i], inputNames_[i]);
        }

        cv::Mat output = net.forward();

        return output;
    }

private:
    cv::dnn::Net net;
    std::vector<std::string> inputNames_;
};


struct RknnApi;

int post_process_ultralytics(RknnApi *app_ctx, float conf_threshold, std::vector<float> &filterBoxes, std::vector<float> &objProbs, std::vector<int> &classId);


#endif //_RKNN_POSTPROCESS_ULTRALYTICS_H_