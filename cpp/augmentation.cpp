#include "augmentation.h"

std::vector<cv::Mat> Augmentation::augment(const cv::Mat& face) {
    std::vector<cv::Mat> result;
    result.push_back(face.clone());

    for (double angle : {-15.0, -10.0, -5.0, 5.0, 10.0, 15.0})
        result.push_back(rotate(face, angle));

    for (double s : {0.9, 1.1})
        result.push_back(scale(face, s));

    for (auto [dx, dy] : std::vector<std::pair<int,int>>{{-5,0},{5,0},{0,-5},{0,5}})
        result.push_back(translate(face, dx, dy));

    result.push_back(addNoise(face, 0.02));
    return result;
}

cv::Mat Augmentation::rotate(const cv::Mat& img, double angle) {
    cv::Point2f center(img.cols / 2.0f, img.rows / 2.0f);
    cv::Mat M = cv::getRotationMatrix2D(center, angle, 1.0);
    cv::Mat out;
    cv::warpAffine(img, out, M, img.size(), cv::INTER_LINEAR, cv::BORDER_REPLICATE);
    return out;
}

cv::Mat Augmentation::scale(const cv::Mat& img, double factor) {
    cv::Mat scaled;
    cv::resize(img, scaled, cv::Size((int)(img.cols*factor), (int)(img.rows*factor)));
    cv::Mat result = cv::Mat::zeros(img.size(), img.type());
    int ox = (img.cols - scaled.cols) / 2;
    int oy = (img.rows - scaled.rows) / 2;
    cv::Rect roi(std::max(0,ox), std::max(0,oy),
                 std::min(scaled.cols, img.cols), std::min(scaled.rows, img.rows));
    scaled(cv::Rect(0,0,roi.width,roi.height)).copyTo(result(roi));
    return result;
}

cv::Mat Augmentation::translate(const cv::Mat& img, int dx, int dy) {
    cv::Mat M = (cv::Mat_<double>(2,3) << 1,0,dx, 0,1,dy);
    cv::Mat out;
    cv::warpAffine(img, out, M, img.size(), cv::INTER_LINEAR, cv::BORDER_REPLICATE);
    return out;
}

cv::Mat Augmentation::addNoise(const cv::Mat& img, double sigma) {
    cv::Mat noise(img.size(), img.type());
    cv::randn(noise, 0, sigma);
    cv::Mat out;
    cv::add(img, noise, out);
    cv::threshold(out, out, 0, 1, cv::THRESH_TOZERO);
    return out;
}