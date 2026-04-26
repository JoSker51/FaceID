#pragma once
#include <opencv2/opencv.hpp>
#include <string>
#include <vector>

class Preprocessor {
public:
    explicit Preprocessor(const std::string& cascadePath);
    bool process(const cv::Mat& input, cv::Mat& output);
    static const int FACE_SIZE = 100;

private:
    cv::CascadeClassifier detector_;
    bool detectFace(const cv::Mat& gray, cv::Rect& faceRect);
};