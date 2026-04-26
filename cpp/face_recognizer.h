#pragma once
#include <opencv2/opencv.hpp>
#include <string>
#include <vector>
#include <map>

struct PersonRecord {
    std::string name;
    std::vector<cv::Mat> projectedFaces;
    cv::Mat meanFace;
};

class FaceRecognizer {
public:
    FaceRecognizer();
    void addTrainingSample(const cv::Mat& processedFace, const std::string& personName);
    bool train(int numComponents = 50);
    std::string recognize(const cv::Mat& processedFace, double threshold = 3500.0);
    bool save(const std::string& path);
    bool load(const std::string& path);
    bool isTrained() const { return trained_; }

private:
    cv::PCA pca_;
    cv::Mat meanFace_;
    std::vector<PersonRecord> database_;
    bool trained_ = false;
    std::vector<cv::Mat> trainingFaces_;
    std::vector<std::string> trainingLabels_;

    cv::Mat flattenAndNormalize(const cv::Mat& face);
    cv::Mat projectFace(const cv::Mat& flatFace);
    double euclideanDistance(const cv::Mat& a, const cv::Mat& b);
};