#pragma once
#include <opencv2/opencv.hpp>
#include <vector>

class Augmentation {
public:
    static std::vector<cv::Mat> augment(const cv::Mat& face);

private:
    static cv::Mat rotate(const cv::Mat& img, double angle);
    static cv::Mat scale(const cv::Mat& img, double factor);
    static cv::Mat translate(const cv::Mat& img, int dx, int dy);
    static cv::Mat addNoise(const cv::Mat& img, double sigma);
};