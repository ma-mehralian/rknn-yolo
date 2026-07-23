#include "rknn.h"
#include <opencv2/imgproc.hpp>
#include <opencv2/videoio.hpp>

using namespace std;

int main(int argc, char **argv)
{
    if(argc != 3){
        printf("Usage: %s <rknn model> <video> \n", argv[0]);
        return -1;
    }

    std::string model_path = argv[1];
    std::string input_video_path = argv[2];
    std::string output_video_path = "out.mp4";

    // load model
    Rknn dnn(model_path, 1);
    dnn.Load();
    dnn.Print();

    using namespace cv;
    VideoCapture cap(input_video_path);
    VideoWriter writer(output_video_path, cap.get(CAP_PROP_FOURCC),
                       cap.get(CAP_PROP_FPS), Size(cap.get(CAP_PROP_FRAME_WIDTH), cap.get(CAP_PROP_FRAME_HEIGHT)));
    Mat frame;

    if (!cap.isOpened())
        throw runtime_error("Failed to open video file " + input_video_path);
    int i = 0;
    float sum = 0.f;
    while (cap.read(frame))
    {
        uint64 t0 = getTickCount();
        auto dets = dnn.Detect(frame, 0.25);
        auto et = (getTickCount() - t0) / getTickFrequency() * 1000;
        sum += et;
        printf("-- detection finished\n \ttime:%dms (%0.1fFPS)\n\tcount:%d\n", 
            int(et), 1000.0 / et, dets.size());
        for (auto d : dets)
            rectangle(frame, d.box, CV_RGB(255, 0, 0), 2);
        writer.write(frame);
        if (i++ == 300)
            break;
    }
    writer.release();
    printf("------ average: %dms (%0.1fFPS) -----\n", int(sum / i), 1000.0 / (sum / i));
}