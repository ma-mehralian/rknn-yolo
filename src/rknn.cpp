#include "rknn.h"
#include <opencv2/imgproc.hpp>
#include <fstream>
#include <iterator>
#include <rknn_api.h>
#include <algorithm>
#include <set>
#include <iostream>
#include "postprocess.h"
#include "postprocess_ultralytics.h"

using namespace std;
using namespace cv;

#define USE_PREALLOC
// #define USE_PASS_THROUGH (IN PROGRESS!!!)

Rknn::Rknn(const std::string &model_path, uchar core_index) : model_path_(model_path), core_index_(core_index)
{
    api_.rknn_ctx = 0;
}

Rknn::~Rknn()
{
    Unload();
}

void ReadFile(std::string path, std::vector<char> &data)
{
    // Try to open a file
    ifstream file(path, ios::in | ios::binary);
    if (!file.is_open() || file.bad())
        throw runtime_error("Failed to open " + path);

    // Clear whitespace removal flag
    file.unsetf(std::ios::skipws);

    // get file size
    file.seekg(0, ios::end);
    int fileSize = file.tellg();
    file.seekg(0, ios::beg);

    // read data
    data.reserve(fileSize);
    data.insert(data.begin(),
                std::istream_iterator<char>(file),
                std::istream_iterator<char>());
}

void Rknn::Init(std::vector<char> &model_data)
{
    int ret = rknn_init(&api_.rknn_ctx, model_data.data(), model_data.size(), 0, NULL);
    if (ret != RKNN_SUCC)
        throw runtime_error("Failed to init! err_code=" + to_string(ret));

    // Set the core of the model that needs to be bound
    rknn_core_mask core_mask = RKNN_NPU_CORE_0;
    switch (core_index_)
    {
    case 0:
        core_mask = RKNN_NPU_CORE_0;
        break;
    case 1:
        core_mask = RKNN_NPU_CORE_1;
        break;
    case 2:
        core_mask = RKNN_NPU_CORE_2;
        break;
    }
    ret = rknn_set_core_mask(api_.rknn_ctx, core_mask);
    if (ret != RKNN_SUCC)
        throw runtime_error("Failed to set core mask! err_code=" + to_string(ret));

    // get version info
    rknn_sdk_version version;
    ret = rknn_query(api_.rknn_ctx, RKNN_QUERY_SDK_VERSION, &version, sizeof(version));
    if (ret != RKNN_SUCC)
        throw runtime_error("Failed to get version info! err_code=" + to_string(ret));

    printf("RKNN successfully initialized on core %d\n\t- SDK version %s\n\t- driver version: %s\n",
           core_index_, version.api_version, version.drv_version);
}

void Rknn::IoInit()
{
    // get IO layers size
    rknn_input_output_num io_num;
    int ret = rknn_query(api_.rknn_ctx, RKNN_QUERY_IN_OUT_NUM, &io_num, sizeof(io_num));
    if (ret != RKNN_SUCC)
        throw runtime_error("Failed to get IO size! err_code=" + to_string(ret));

    api_.is_ultralytics = (io_num.n_output == 1 || io_num.n_output == 6);
    auto GetElementCount = [](_rknn_tensor_attr &attr){
        size_t c = 1;
        for(int i=0; i<attr.n_dims; i++)
            c *= attr.dims[i];
        return c;
    };
    
    //----- get input arributes
    api_.input_attrs.resize(io_num.n_input);
    api_.inputs.resize(io_num.n_input);
    for (int i = 0; i < io_num.n_input; i++)
    {
        api_.input_attrs[i].index = i;
        ret = rknn_query(api_.rknn_ctx, RKNN_QUERY_INPUT_ATTR, &(api_.input_attrs[i]), sizeof(rknn_tensor_attr));
        if (ret != RKNN_SUCC)
            throw runtime_error("Failed to get input attributes! err_code=" + to_string(ret));

        // NOTE: we assume there is only one input which is the image input!
        switch (api_.input_attrs[i].fmt)
        {
        case RKNN_TENSOR_NCHW:
            api_.model_channel = api_.input_attrs[0].dims[1];
            api_.model_height = api_.input_attrs[0].dims[2];
            api_.model_width = api_.input_attrs[0].dims[3];
            break;

        case RKNN_TENSOR_NHWC:
            api_.model_height = api_.input_attrs[0].dims[1];
            api_.model_width = api_.input_attrs[0].dims[2];
            api_.model_channel = api_.input_attrs[0].dims[3];
            break;

        default:
            throw runtime_error("Invalid input format! fmt=" + to_string(api_.input_attrs[0].fmt));
        }

        api_.inputs[i].index = i;
#ifdef USE_PASS_THROUGH
        api_.inputs[i].pass_through = 1;
        api_.inputs[i].size = api_.input_attrs[i].size;
#else
        api_.inputs[i].pass_through = 0;
        api_.inputs[i].size = api_.model_height * api_.model_width * api_.model_channel;
        api_.inputs[i].buf = 0;
        api_.inputs[i].type = RKNN_TENSOR_UINT8;
        api_.inputs[i].fmt = api_.input_attrs[i].fmt;
#endif
    }

    //----- get output arributes
    api_.output_attrs.resize(io_num.n_output);
#ifdef USE_PREALLOC
    api_.outputs.resize(io_num.n_output);
#endif
    bool is_quant = false;
    for (int i = 0; i < io_num.n_output; i++)
    {
        api_.output_attrs[i].index = i;
        ret = rknn_query(api_.rknn_ctx, RKNN_QUERY_OUTPUT_ATTR, &(api_.output_attrs[i]), sizeof(rknn_tensor_attr));
        if (ret != RKNN_SUCC)
            throw runtime_error("Failed to get input attributes! err_code=" + to_string(ret));
        is_quant = api_.output_attrs[i].qnt_type == RKNN_TENSOR_QNT_AFFINE_ASYMMETRIC && api_.output_attrs[i].type == RKNN_TENSOR_INT8;
#ifdef USE_PREALLOC
        api_.outputs[i].index = i;
        api_.outputs[i].is_prealloc = 1; // outputs will allocated once
        api_.outputs[i].want_float = api_.is_ultralytics ? true : !is_quant; // Ultralytics request float output for simplified post-processing
        api_.outputs[i].size = api_.outputs[i].want_float ? GetElementCount(api_.output_attrs[i]) * 4 : api_.output_attrs[i].size; // 4 = sizeof(32f)
        api_.outputs[i].buf = malloc(api_.outputs[i].size);
#endif
    }
    api_.is_quant = is_quant;

    //----- set blob params
    using namespace dnn;
    i2b_params_.paddingmode = ImagePaddingMode::DNN_PMODE_LETTERBOX;
    i2b_params_.swapRB = true;
#ifdef USE_PASS_THROUGH
    i2b_params_.ddepth = api_.input_attrs[0].type == RKNN_TENSOR_INT8 ? CV_8U : CV_32F;
    i2b_params_.scalefactor = 1.0 / 255.0;
#else
    i2b_params_.ddepth = CV_8U;
#endif
    i2b_params_.size = Size(api_.model_width, api_.model_height);
    i2b_params_.borderValue = 114.0;
    switch (api_.input_attrs[0].fmt)
    {
    case RKNN_TENSOR_NCHW:
        i2b_params_.datalayout = DataLayout::DNN_LAYOUT_NCHW;
        break;
    case RKNN_TENSOR_NHWC:
        i2b_params_.datalayout = DataLayout::DNN_LAYOUT_NHWC;
        break;
    }
}

void Rknn::Load()
{
    std::vector<char> model_data;

    // read model file
    ReadFile(model_path_, model_data);

    // init rknn
    Init(model_data);

    // mem alloc for IO layers
    IoInit();
}

void Rknn::Unload()
{
    // return if model not loaded
    if (!api_.rknn_ctx)
        return;

#ifdef USE_PREALLOC
    // release outputs
    for (auto &out : api_.outputs)
        free(out.buf);
    rknn_outputs_release(api_.rknn_ctx, api_.outputs.size(), api_.outputs.data());
#endif

    // destroy rknn context
    int ret = rknn_destroy(api_.rknn_ctx);
    if (ret != RKNN_SUCC)
        throw runtime_error("Failed destroy rknn context! err_code=" + to_string(ret));
    api_.rknn_ctx = 0;
    printf("RKNN unloaded successfully\n");
}

void Rknn::Print()
{
    if (api_.input_attrs.size() == 0)
    {
        printf("Network not loaded");
        return;
    }

    rknn_mem_size mem_size;
    auto ret = rknn_query(api_.rknn_ctx, RKNN_QUERY_MEM_SIZE, &mem_size, sizeof(mem_size));
    if (ret != RKNN_SUCC)
        throw runtime_error("Failed to get input attributes! err_code=" + to_string(ret));

    printf("Network Info (%0.1fMB):\n", float(mem_size.total_weight_size) / (1024 * 1024));
    auto dim2str = [](_rknn_tensor_attr attr)
    {
        string dims_str = "[";
        for (int j = 0; j < attr.n_dims; j++)
            dims_str += to_string(attr.dims[j]) + "x";
        dims_str.back() = ']';
        return dims_str;
    };
    for (auto &attr : api_.input_attrs)
        printf("\t - In[%d]: (%s) %s %s - %s\n", attr.index, get_type_string(attr.type),
               dim2str(attr).c_str(), attr.name, get_format_string(attr.fmt));
    for (auto &attr : api_.output_attrs)
        printf("\t - Out[%d]: (%s) %s %s - %s\n", attr.index, get_type_string(attr.type),
               dim2str(attr).c_str(), attr.name, api_.is_quant ? get_qnt_type_string(attr.qnt_type) : "");
}

void Rknn::Inference(const cv::Mat blob, std::vector<cv::Mat> &outputs)
{
    api_.inputs[0].buf = blob.data;

    int ret = rknn_inputs_set(api_.rknn_ctx, api_.inputs.size(), api_.inputs.data());
    if (ret != RKNN_SUCC)
        throw runtime_error("Failed to set inputs! err_code=" + to_string(ret));

    // inference
    ret = rknn_run(api_.rknn_ctx, nullptr);
    if (ret != RKNN_SUCC)
        throw runtime_error("Failed to run RKNN! err_code=" + to_string(ret));

    // get outputs
#ifndef USE_PREALLOC
    api_.outputs.resize(api_.output_attrs.size());
    for (int i = 0; i < api_.outputs.size(); i++)
    {
        api_.outputs[i].index = i;
        api_.outputs[i].want_float = api_.is_ultralytics ? true : !api_.is_quant; // Ultralytics request float output for simplified post-processing
        api_.outputs[i].is_prealloc = 0;
        api_.outputs[i].buf = NULL;
    }
#endif
    ret = rknn_outputs_get(api_.rknn_ctx, api_.outputs.size(), api_.outputs.data(), nullptr);
    if (ret != RKNN_SUCC)
        throw runtime_error("Failed to get outputs! err_code=" + to_string(ret));

    // create outputes
    for (int i = 0; i < api_.outputs.size(); i++)
    {
        vector<uint32_t> sizes(api_.output_attrs[i].dims, api_.output_attrs[i].dims + api_.output_attrs[i].n_dims);
        auto m = cv::Mat(std::vector<int>(sizes.begin(), sizes.end()),
                         api_.outputs[i].want_float ? CV_32F : CV_8S, (void *)api_.outputs[i].buf); //.clone();
        outputs.emplace_back(m);
    }
}

void Rknn::NMSuppression(std::vector<Entity> &dets, float iou_threshold)
{
    std::sort(dets.begin(), dets.end(), [](const Entity &a, const Entity &b)
              { return a.score > b.score; });
    float intr, unio, iou;
    for (auto d1 = dets.begin(); d1 != dets.end(); d1++)
    {
        for (auto d2 = d1 + 1; d2 != dets.end();)
        {
            // Ignores detections belonging to other classes.
            if (d1->classId != d2->classId)
            {
                ++d2;
                continue;
            }

            intr = ((*d1).box & (*d2).box).area();
            unio = ((*d1).box | (*d2).box).area();
            iou = intr / unio;
            if (iou > iou_threshold)
                d2 = dets.erase(d2);
            else
                d2++;
        }
    }
}

std::vector<Entity> Rknn::decode(const cv::Mat net_output, cv::Size img_size, float threshold)
{
    std::vector<Entity> dets;
    const auto *data = (const float *)net_output.data;
    // Output layout: [1, 4 + num_classes, num_boxes].
    auto num_classes = net_output.size[1] - 4;
    auto num_boxes = net_output.size[2];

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

        if (best_class < 0 || best_score < threshold)
            continue;

        const float cx = data[0 * num_boxes + i];
        const float cy = data[1 * num_boxes + i];
        const float w = data[2 * num_boxes + i];
        const float h = data[3 * num_boxes + i];
        cv::Rect r(cx-w/2, cy-h/2,w,h);
        
        Entity e;
        e.box = i2b_params_.blobRectToImageRect(cv::Rect2f(cx - w * 0.5f, cy - h * 0.5f, w, h), img_size);
        e.score = best_score;
        e.classId = best_class;
        dets.push_back(e);
    }
    return dets;
}

std::vector<Entity> Rknn::Detect(const cv::Mat img, float conf_threshold)
{
    if (!IsLoaded())
        Load();

    // pre-process
    cv::Mat input_blob;
    input_blob = dnn::blobFromImageWithParams(img, i2b_params_);

    // inference
    std::vector<Entity> dets;
    std::vector<cv::Mat> outputs;
    Inference(input_blob, outputs);

    // post-process
    std::vector<float> filterBoxes;
    std::vector<float> objProbs;
    std::vector<int> classId;

    if (api_.is_ultralytics){
        cv::Mat predictions = post_process_ultralytics(api_);
        dets = decode(predictions, img.size(), conf_threshold);
    }
    else
        post_process(&api_, conf_threshold, filterBoxes, objProbs, classId);

    // create detection entities
    for (int i = 0; i < classId.size(); i++)
    {
        Entity e;
        e.box = i2b_params_.blobRectToImageRect(
            Rect(filterBoxes[i * 4], filterBoxes[i * 4 + 1], filterBoxes[i * 4 + 2], filterBoxes[i * 4 + 3]), img.size());
        e.classId = classId[i];
        e.score = objProbs[i];
        dets.push_back(e);
    }

#ifndef USE_PREALLOC
    rknn_outputs_release(api_.rknn_ctx, api_.outputs.size(), api_.outputs.data());
    api_.outputs.clear();
#endif
    NMSuppression(dets);
    return dets;
}
