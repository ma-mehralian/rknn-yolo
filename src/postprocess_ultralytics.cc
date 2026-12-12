#include "postprocess_ultralytics.h"
#include <rknn_api.h>
#include "rknn.h"


struct Detection
{
    cv::Rect2f box;
    int classId;
    float confidence;
};

std::vector<Detection> decode(
    const cv::Mat& output,
    float confThreshold = 0.25f,
    float nmsThreshold = 0.45f)
{
    CV_Assert(output.dims == 3);
    CV_Assert(output.size[0] == 1);

    const int channels = output.size[1];
    const int numAnchors = output.size[2];
    const int numClasses = channels - 4;

    const float* data = output.ptr<float>();

    std::vector<Detection> detections;
    std::vector<cv::Rect> boxes;
    std::vector<float> scores;
    std::vector<int> classIds;

    for (int i = 0; i < numAnchors; ++i)
    {
        float cx = data[0 * numAnchors + i];
        float cy = data[1 * numAnchors + i];
        float w  = data[2 * numAnchors + i];
        float h  = data[3 * numAnchors + i];

        int classId = -1;
        float confidence = 0.f;

        for (int c = 0; c < numClasses; ++c)
        {
            float score =
                data[(4 + c) * numAnchors + i];

            if (score > confidence)
            {
                confidence = score;
                classId = c;
            }
        }

        if (confidence < confThreshold)
            continue;

        int left = static_cast<int>(cx - w / 2);
        int top = static_cast<int>(cy - h / 2);

        boxes.emplace_back(
            left, top,
            static_cast<int>(w),
            static_cast<int>(h)
        );

        scores.push_back(confidence);
        classIds.push_back(classId);
    }

    // Class-aware NMS
    for (int c = 0; c < numClasses; ++c)
    {
        std::vector<cv::Rect> classBoxes;
        std::vector<float> classScores;
        std::vector<int> originalIndices;

        for (size_t i = 0; i < boxes.size(); ++i)
        {
            if (classIds[i] == c)
            {
                classBoxes.push_back(boxes[i]);
                classScores.push_back(scores[i]);
                originalIndices.push_back(static_cast<int>(i));
            }
        }

        std::vector<int> indices;

        cv::dnn::NMSBoxes(
            classBoxes,
            classScores,
            confThreshold,
            nmsThreshold,
            indices
        );

        for (int idx : indices)
        {
            int original = originalIndices[idx];

            detections.push_back({
                boxes[original],
                classIds[original],
                scores[original]
            });
        }
    }

    return detections;
}

int process_i8(
    const RknnApi &api,
    float conf_threshold,
    std::vector<float> &filterBoxes,
    std::vector<float> &objProbs,
    std::vector<int> &classId)
{
    CV_Assert(api.output_attrs.size() == 6);
    YoloTail tail;
    tail.load("tail_i8.onnx", {
                               "/model.22/cv2.0/cv2.0.2/Conv_output_0",
                               "/model.22/cv3.0/cv3.0.2/Conv_output_0",
                               "/model.22/cv2.1/cv2.1.2/Conv_output_0",
                               "/model.22/cv3.1/cv3.1.2/Conv_output_0",
                               "/model.22/cv2.2/cv2.2.2/Conv_output_0",
                               "/model.22/cv3.2/cv3.2.2/Conv_output_0",
                           });

    std::vector<cv::Mat> tailInputs;
    for (int i = 0; i < api.output_attrs.size(); ++i)
    {
        const auto &attr = api.output_attrs[i];
        std::vector<int> shape;

        for (int d = 0; d < attr.n_dims; ++d)
            shape.push_back(static_cast<int>(attr.dims[d]));

        cv::Mat tensor(
            static_cast<int>(shape.size()),
            shape.data(),
            CV_32F,
            api.outputs[i].buf);

        tailInputs.push_back(tensor.clone());
    }
    cv::Mat predictions = tail.forward(tailInputs);

    auto detections = decode(predictions, conf_threshold);

    for (auto &d : detections)
    {
        filterBoxes.push_back(d.box.x);
        filterBoxes.push_back(d.box.y);
        filterBoxes.push_back(d.box.width);
        filterBoxes.push_back(d.box.height);

        objProbs.push_back(d.confidence);
        classId.push_back(d.classId);
    }
    return detections.size();
}

int process_fp32(
    const RknnApi &api,
    float conf_threshold,
    std::vector<float> &filterBoxes,
    std::vector<float> &objProbs,
    std::vector<int> &classId)
{
    const auto &attr = api.output_attrs[0];
    CV_Assert(attr.n_dims == 3);
    CV_Assert(attr.dims[0] == 1);
    CV_Assert(attr.dims[1] >= 5);
    CV_Assert(attr.type == RKNN_TENSOR_FLOAT16);
    CV_Assert(attr.qnt_type == RKNN_TENSOR_QNT_AFFINE_ASYMMETRIC);
    CV_Assert(api.outputs[0].want_float == 1);

    int validCount = 0;
    const int num_classes = attr.dims[1] - 4;
    const int num_boxes = attr.dims[2];

    const auto *data = static_cast<const float *>(api.outputs[0].buf);
    for (int i = 0; i < num_boxes; ++i)
    {
        int best_class = -1;
        float best_score = 0.f;

        // Output layout: [1, 4 + num_classes, num_boxes].
        for (int c = 0; c < num_classes; ++c)
        {
            const auto score = data[(4 + c) * num_boxes + i];
            if (score > best_score)
            {
                best_score = score;
                best_class = c;
            }
        }

        if (best_class < 0 || best_score < conf_threshold)
            continue;

        const float cx = data[0 * num_boxes + i];
        const float cy = data[1 * num_boxes + i];
        const float w = data[2 * num_boxes + i];
        const float h = data[3 * num_boxes + i];

        // Convert center xywh to top-left xywh.
        filterBoxes.push_back(cx - w * 0.5f);
        filterBoxes.push_back(cy - h * 0.5f);
        filterBoxes.push_back(w);
        filterBoxes.push_back(h);

        objProbs.push_back(best_score);
        classId.push_back(best_class);
        validCount++;
    }
    return validCount;
}

int post_process_ultralytics(RknnApi *app_ctx, float conf_threshold, std::vector<float> &filterBoxes, std::vector<float> &objProbs, std::vector<int> &classId)
{
    int validCount = 0;
    if (app_ctx->is_quant)
        validCount += process_i8(*app_ctx, conf_threshold, filterBoxes, objProbs, classId);
    else
        validCount += process_fp32(*app_ctx, conf_threshold, filterBoxes, objProbs, classId);
    return validCount;
}