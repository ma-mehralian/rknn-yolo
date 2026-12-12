#include "postprocess_ultralytics.h"
#include <rknn_api.h>
#include "rknn.h"

cv::Mat process_i8(const RknnApi &api)
{
    CV_Assert(api.output_attrs.size() == 6);
    std::vector<std::string> outputs;;
    for (auto &o : api.output_attrs)
        outputs.push_back(o.name);
    YoloTail tail;
    tail.load("yolo26n_i8_rk3588_tail.onnx", outputs);

    std::vector<cv::Mat> tailInputs;
    for (int i = 0; i < api.output_attrs.size(); ++i)
    {
        const auto &attr = api.output_attrs[i];
        std::vector<int> shape;

        for (int d = 0; d < attr.n_dims; ++d)
            shape.push_back(static_cast<int>(attr.dims[d]));

        cv::Mat tensor(static_cast<int>(shape.size()), shape.data(), CV_32F, api.outputs[i].buf);
        tailInputs.push_back(tensor.clone());
    }
    return tail.forward(tailInputs);
}

cv::Mat process_fp32(const RknnApi &api)
{
    const auto &attr = api.output_attrs[0];
    CV_Assert(attr.n_dims == 3);
    CV_Assert(attr.dims[0] == 1);
    CV_Assert(attr.dims[1] >= 5);
    CV_Assert(attr.type == RKNN_TENSOR_FLOAT16);
    CV_Assert(attr.qnt_type == RKNN_TENSOR_QNT_AFFINE_ASYMMETRIC);
    CV_Assert(api.outputs[0].want_float == 1);

    std::vector<int> shape;
    for (int d = 0; d < attr.n_dims; ++d)
        shape.push_back(static_cast<int>(attr.dims[d]));

    return cv::Mat(static_cast<int>(shape.size()), shape.data(), CV_32F, api.outputs[0].buf);
}

cv::Mat post_process_ultralytics(RknnApi &app_ctx)
{
    if (app_ctx.is_quant)
        return process_i8(app_ctx);
    else
        return process_fp32(app_ctx);

}