#ifndef RKNN_H
#define RKNN_H

#include <string>
#include <opencv2/core.hpp>
#include <opencv2/dnn.hpp>

struct _rknn_input;
struct _rknn_output;
struct _rknn_tensor_attr;

struct RknnApi
{
    //! RKNN context handle.
    uint64_t rknn_ctx;

    //! model IO info
    std::vector<_rknn_input> inputs;
    std::vector<_rknn_tensor_attr> input_attrs;
    std::vector<_rknn_output> outputs;
    std::vector<_rknn_tensor_attr> output_attrs;

    int model_channel;
    int model_width;
    int model_height;
    bool is_quant;
    bool is_ultralytics;
};

struct Entity
{
    cv::Rect box;
    int classId;
    float score;
};

/*!
 * \class RKnn
 * \brief This class provides an implementation of object detection using Rockchip's RKNN toolkit.
 */
class Rknn
{
public:
    /*!
     * \brief Construct an Rknn class
     * \param model_path Path to the RKNN model file.
     * \param core_index target core to load model
     */
    Rknn(const std::string &model_path, uchar core_index = 0);
    ~Rknn();

    //! Load the RKNN model and initialize resources.
    void Load();

    //! check if RKNN model loaded or not.
    bool IsLoaded() { return api_.rknn_ctx != 0; }

    //! Unload the RKNN model and release resources.
    void Unload();

    //! Print model network information
    void Print();

    /*!
     * \brief Detect objects on input images using RKNN.
     * \param img the input image.
     * \param conf_threshold score threshold
     * \return vector of detected entities
     */
    std::vector<Entity> Detect(const cv::Mat img, float conf_threshold = 0.25);

    void decode(const cv::Mat img, std::vector<cv::Mat> &outputs, std::vector<Entity> &dets);

private:
    //! Model file path
    std::string model_path_;

    //! NPU core index.
    int core_index_;

    //! rknn api data
    RknnApi api_;

    //! Image to blob parameters
    cv::dnn::Image2BlobParams i2b_params_;

    //! initialize IO params
    void IoInit();

    //! load model on a specified core
    void Init(std::vector<char> &model_data);

    /*!
     * \brief Run inference on input image using RKNN api.
     * \param blob the input image blob.
     * \param outputs Vector to store output results.
     */
    void Inference(const cv::Mat blob, std::vector<cv::Mat> &outputs);

    void NMSuppression(std::vector<Entity> &dets, float iou_threshold = 0.45f);
};

#endif // RKNN_H
