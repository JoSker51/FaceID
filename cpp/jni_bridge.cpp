#include <jni.h>
#include <opencv2/opencv.hpp>
#include "face_recognizer.h"
#include "preprocessor.h"
#include "augmentation.h"
#include <memory>
#include <android/log.h>

#define TAG "FaceID_PCA"

static std::unique_ptr<FaceRecognizer> g_recognizer;
static std::unique_ptr<Preprocessor>   g_preprocessor;

static cv::Mat extractFaceFromBox(const cv::Mat& yuv, int width, int height,
                                   int bx, int by, int bw, int bh, int rotation) {
    cv::Mat bgr;
    cv::cvtColor(yuv, bgr, cv::COLOR_YUV2BGR_NV21);

    cv::Mat rotated;
    if (rotation == 90)
        cv::rotate(bgr, rotated, cv::ROTATE_90_CLOCKWISE);
    else if (rotation == 270)
        cv::rotate(bgr, rotated, cv::ROTATE_90_COUNTERCLOCKWISE);
    else if (rotation == 180)
        cv::rotate(bgr, rotated, cv::ROTATE_180);
    else
        rotated = bgr;

    int x = std::max(0, bx);
    int y = std::max(0, by);
    int w = std::min(bw, rotated.cols - x);
    int h = std::min(bh, rotated.rows - y);

    if (w <= 0 || h <= 0) return cv::Mat();
    return rotated(cv::Rect(x, y, w, h)).clone();
}

extern "C" {

JNIEXPORT jboolean JNICALL
Java_com_faceid_FaceRecognizer_nativeInit(JNIEnv* env, jobject, jstring cascadePath) {
    const char* path = env->GetStringUTFChars(cascadePath, nullptr);
    g_preprocessor = std::make_unique<Preprocessor>(path);
    g_recognizer   = std::make_unique<FaceRecognizer>();
    env->ReleaseStringUTFChars(cascadePath, path);
    return JNI_TRUE;
}

JNIEXPORT jboolean JNICALL
Java_com_faceid_FaceRecognizer_nativeAddSample(JNIEnv* env, jobject,
        jbyteArray yuv, jint width, jint height, jstring name) {

    jbyte* data = env->GetByteArrayElements(yuv, nullptr);
    cv::Mat yuvMat(height + height/2, width, CV_8UC1, data);
    cv::Mat bgr;
    cv::cvtColor(yuvMat, bgr, cv::COLOR_YUV2BGR_NV21);
    env->ReleaseByteArrayElements(yuv, data, JNI_ABORT);

    cv::Mat bgrFixed;
    cv::rotate(bgr, bgrFixed, cv::ROTATE_90_COUNTERCLOCKWISE);
    cv::flip(bgrFixed, bgrFixed, 1);

    cv::Mat processed;
    if (!g_preprocessor->process(bgrFixed, processed)) return JNI_FALSE;

    auto variants = Augmentation::augment(processed);
    const char* personName = env->GetStringUTFChars(name, nullptr);
    for (auto& v : variants)
        g_recognizer->addTrainingSample(v, personName);
    env->ReleaseStringUTFChars(name, personName);
    return JNI_TRUE;
}

JNIEXPORT jboolean JNICALL
Java_com_faceid_FaceRecognizer_nativeTrain(JNIEnv*, jobject, jint numComponents) {
    return g_recognizer->train(numComponents) ? JNI_TRUE : JNI_FALSE;
}

JNIEXPORT jstring JNICALL
Java_com_faceid_FaceRecognizer_nativeRecognize(JNIEnv* env, jobject,
        jbyteArray yuv, jint width, jint height, jdouble threshold) {

    jbyte* data = env->GetByteArrayElements(yuv, nullptr);
    cv::Mat yuvMat(height + height/2, width, CV_8UC1, data);
    cv::Mat bgr;
    cv::cvtColor(yuvMat, bgr, cv::COLOR_YUV2BGR_NV21);
    env->ReleaseByteArrayElements(yuv, data, JNI_ABORT);

    cv::Mat bgrFixed;
    cv::rotate(bgr, bgrFixed, cv::ROTATE_90_COUNTERCLOCKWISE);
    cv::flip(bgrFixed, bgrFixed, 1);

    cv::Mat processed;
    if (!g_preprocessor->process(bgrFixed, processed))
        return env->NewStringUTF("Sin rostro");

    std::string result = g_recognizer->recognize(processed, threshold);
    return env->NewStringUTF(result.c_str());
}

JNIEXPORT jboolean JNICALL
Java_com_faceid_FaceRecognizer_nativeSave(JNIEnv* env, jobject, jstring path) {
    const char* p = env->GetStringUTFChars(path, nullptr);
    bool ok = g_recognizer->save(p);
    env->ReleaseStringUTFChars(path, p);
    return ok ? JNI_TRUE : JNI_FALSE;
}

JNIEXPORT jboolean JNICALL
Java_com_faceid_FaceRecognizer_nativeLoad(JNIEnv* env, jobject, jstring path) {
    const char* p = env->GetStringUTFChars(path, nullptr);
    bool ok = g_recognizer->load(p);
    env->ReleaseStringUTFChars(path, p);
    return ok ? JNI_TRUE : JNI_FALSE;
}

JNIEXPORT jboolean JNICALL
Java_com_faceid_FaceRecognizer_nativeAddSampleWithBox(JNIEnv* env, jobject,
        jbyteArray yuv, jint width, jint height,
        jint bx, jint by, jint bw, jint bh, jint rotation, jstring name) {

    jbyte* data = env->GetByteArrayElements(yuv, nullptr);
    cv::Mat yuvMat(height + height/2, width, CV_8UC1, data);
    cv::Mat face = extractFaceFromBox(yuvMat, width, height, bx, by, bw, bh, rotation);
    env->ReleaseByteArrayElements(yuv, data, JNI_ABORT);

    if (face.empty()) return JNI_FALSE;

    cv::Mat gray, processed;
    cv::cvtColor(face, gray, cv::COLOR_BGR2GRAY);
    cv::equalizeHist(gray, gray);
    cv::resize(gray, processed, cv::Size(100, 100));
    processed.convertTo(processed, CV_32F, 1.0/255.0);

    auto variants = Augmentation::augment(processed);
    const char* personName = env->GetStringUTFChars(name, nullptr);
    for (auto& v : variants)
        g_recognizer->addTrainingSample(v, personName);
    env->ReleaseStringUTFChars(name, personName);

    __android_log_print(ANDROID_LOG_INFO, TAG, "Muestra añadida con ML Kit box");
    return JNI_TRUE;
}

JNIEXPORT jstring JNICALL
Java_com_faceid_FaceRecognizer_nativeRecognizeWithBox(JNIEnv* env, jobject,
        jbyteArray yuv, jint width, jint height,
        jint bx, jint by, jint bw, jint bh, jint rotation) {

    jbyte* data = env->GetByteArrayElements(yuv, nullptr);
    cv::Mat yuvMat(height + height/2, width, CV_8UC1, data);
    cv::Mat face = extractFaceFromBox(yuvMat, width, height, bx, by, bw, bh, rotation);
    env->ReleaseByteArrayElements(yuv, data, JNI_ABORT);

    if (face.empty()) return env->NewStringUTF("Sin rostro");

    cv::Mat gray, processed;
    cv::cvtColor(face, gray, cv::COLOR_BGR2GRAY);
    cv::equalizeHist(gray, gray);
    cv::resize(gray, processed, cv::Size(100, 100));
    processed.convertTo(processed, CV_32F, 1.0/255.0);

    double threshold = 23.5;

    std::string result = g_recognizer->recognize(processed, threshold);

    __android_log_print(ANDROID_LOG_ERROR, TAG,
        "RESULTADO FINAL: %s", result.c_str());

    return env->NewStringUTF(result.c_str());
}

} // extern "C"