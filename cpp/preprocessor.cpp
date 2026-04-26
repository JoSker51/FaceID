#include "preprocessor.h"
#include <android/log.h>

#define TAG "FaceID"
#define LOGI(...) __android_log_print(ANDROID_LOG_INFO, TAG, __VA_ARGS__)
#define LOGE(...) __android_log_print(ANDROID_LOG_ERROR, TAG, __VA_ARGS__)

Preprocessor::Preprocessor(const std::string& cascadePath) {
    if (!detector_.load(cascadePath))
        LOGE("ERROR cargando cascade: %s", cascadePath.c_str());
    else
        LOGI("Cascade cargado OK");
}

bool Preprocessor::process(const cv::Mat& input, cv::Mat& output) {
    cv::Mat gray;
    if (input.channels() == 3)
        cv::cvtColor(input, gray, cv::COLOR_BGR2GRAY);
    else
        gray = input.clone();

    cv::equalizeHist(gray, gray);

    cv::Rect faceRect;
    if (!detectFace(gray, faceRect)) {
        LOGI("Sin rostro detectado");
        return false;  // NO usar fallback
    }

    LOGI("Rostro detectado: x=%d y=%d w=%d h=%d",
         faceRect.x, faceRect.y, faceRect.width, faceRect.height);

    cv::Mat faceCrop = gray(faceRect);
    cv::resize(faceCrop, output, cv::Size(FACE_SIZE, FACE_SIZE));
    output.convertTo(output, CV_32F, 1.0 / 255.0);
    return true;
}

bool Preprocessor::detectFace(const cv::Mat& gray, cv::Rect& faceRect) {
    if (detector_.empty()) return false;

    std::vector<cv::Rect> faces;
    detector_.detectMultiScale(gray, faces, 1.05, 6,
                            cv::CASCADE_SCALE_IMAGE, cv::Size(80, 80));
    if (faces.empty()) return false;

    faceRect = *std::max_element(faces.begin(), faces.end(),
        [](const cv::Rect& a, const cv::Rect& b) {
            return a.area() < b.area();
        });
    return true;
}