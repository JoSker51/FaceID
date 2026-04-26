#include "face_recognizer.h"
#include <android/log.h>
#include <algorithm>
#include <limits>

#define TAG "FaceID_PCA"
#define LOGI(...) __android_log_print(ANDROID_LOG_INFO, TAG, __VA_ARGS__)
#define LOGE(...) __android_log_print(ANDROID_LOG_ERROR, TAG, __VA_ARGS__)

FaceRecognizer::FaceRecognizer() {}

void FaceRecognizer::addTrainingSample(const cv::Mat& processedFace,
                                        const std::string& personName) {
    trainingFaces_.push_back(flattenAndNormalize(processedFace));
    trainingLabels_.push_back(personName);
}

bool FaceRecognizer::train(int numComponents) {
    if (trainingFaces_.empty()) {
        LOGE("Sin datos");
        return false;
    }

    cv::Mat dataMatrix;
    for (auto& face : trainingFaces_)
        dataMatrix.push_back(face.reshape(1, 1));

    dataMatrix.convertTo(dataMatrix, CV_32F);

    int comps = std::min(numComponents, dataMatrix.rows - 1);
    pca_ = cv::PCA(dataMatrix, cv::Mat(), cv::PCA::DATA_AS_ROW, comps);
    meanFace_ = pca_.mean.clone();

    database_.clear();

    // 🔹 Agrupar por persona
    std::map<std::string, std::vector<cv::Mat>> byPerson;
    for (size_t i = 0; i < trainingFaces_.size(); i++) {
        cv::Mat flat = trainingFaces_[i].reshape(1, 1);
        byPerson[trainingLabels_[i]].push_back(projectFace(flat));
    }

    // 🔥 Crear registros con PROMEDIO
    for (auto& [name, projs] : byPerson) {
        PersonRecord record;
        record.name = name;
        record.projectedFaces = projs;

        // 👉 calcular meanFace (CLAVE)
        cv::Mat mean = cv::Mat::zeros(projs[0].size(), CV_32F);

        for (auto& f : projs) {
            mean += f;
        }

        mean /= (float)projs.size();

        record.meanFace = mean;

        database_.push_back(record);
    }

    trained_ = true;
    LOGI("PCA listo: %d componentes, %zu personas", comps, database_.size());
    return true;
}

std::string FaceRecognizer::recognize(const cv::Mat& processedFace, double threshold) {
    if (!trained_) return "Sin entrenar";

    cv::Mat flat = flattenAndNormalize(processedFace).reshape(1, 1);
    cv::Mat projected = projectFace(flat);

    double bestDist = std::numeric_limits<double>::max();
    std::string bestName = "Desconocido";

    for (auto& record : database_) {
        for (auto& dbFace : record.projectedFaces) {
            double dist = euclideanDistance(projected, dbFace);

            if (dist < bestDist) {
                bestDist = dist;
                bestName = record.name;
            }
        }
    }

    // 🔍 LOG CLAVE (NO LO QUITES)
    __android_log_print(ANDROID_LOG_ERROR, "FaceID_PCA",
        "DIST: %.2f | BEST: %s | TH: %.2f | DB: %zu",
        bestDist, bestName.c_str(), threshold, database_.size());

    // 🎯 DECISIÓN FINAL
    if (bestDist < threshold) {
        return bestName;
    } else {
        return "Desconocido";
    }
}
cv::Mat FaceRecognizer::flattenAndNormalize(const cv::Mat& face) {
    cv::Mat flat = face.clone();
    if (flat.type() != CV_32F) flat.convertTo(flat, CV_32F, 1.0/255.0);
    return flat.reshape(1, 1);
}

cv::Mat FaceRecognizer::projectFace(const cv::Mat& flatFace) {
    return pca_.project(flatFace);
}

double FaceRecognizer::euclideanDistance(const cv::Mat& a, const cv::Mat& b) {
    cv::Mat diff;
    cv::subtract(a, b, diff);
    return cv::norm(diff, cv::NORM_L2);
}

bool FaceRecognizer::save(const std::string& path) {
    cv::FileStorage fs(path, cv::FileStorage::WRITE);
    if (!fs.isOpened()) return false;
    pca_.write(fs);
    fs << "mean" << meanFace_;
    fs << "numPersons" << (int)database_.size();
    for (int i = 0; i < (int)database_.size(); i++) {
        fs << ("name_" + std::to_string(i)) << database_[i].name;
        fs << ("projections_" + std::to_string(i)) << "[";
        for (auto& proj : database_[i].projectedFaces) fs << proj;
        fs << "]";
    }
    return true;
}

bool FaceRecognizer::load(const std::string& path) {
    cv::FileStorage fs(path, cv::FileStorage::READ);
    if (!fs.isOpened()) return false;
    pca_.read(fs.root());
    fs["mean"] >> meanFace_;
    int numPersons; fs["numPersons"] >> numPersons;
    database_.clear();
    for (int i = 0; i < numPersons; i++) {
        PersonRecord rec;
        fs["name_" + std::to_string(i)] >> rec.name;
        cv::FileNode node = fs["projections_" + std::to_string(i)];
        for (auto it = node.begin(); it != node.end(); ++it) {
            cv::Mat m; *it >> m; rec.projectedFaces.push_back(m);
        }
        database_.push_back(rec);
    }
    trained_ = true;
    return true;
}