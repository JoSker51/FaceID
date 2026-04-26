package com.faceid

import android.content.Context
import java.io.File
import java.io.FileOutputStream

class FaceRecognizer(private val context: Context) {

    companion object {
        init { System.loadLibrary("faceid_native") }
        const val THRESHOLD = 3000.0
        const val MODEL_FILE = "pca_model.yml"
    }

    private external fun nativeInit(cascadePath: String): Boolean
    private external fun nativeAddSample(yuv: ByteArray, width: Int, height: Int, name: String): Boolean
    private external fun nativeTrain(numComponents: Int): Boolean
    private external fun nativeRecognize(yuv: ByteArray, width: Int, height: Int, threshold: Double): String
    private external fun nativeSave(path: String): Boolean
    private external fun nativeLoad(path: String): Boolean
    private external fun nativeAddSampleWithBox(yuv: ByteArray, w: Int, h: Int,
        bx: Int, by: Int, bw: Int, bh: Int, rotation: Int, name: String): Boolean
    private external fun nativeRecognizeWithBox(yuv: ByteArray, w: Int, h: Int,
        bx: Int, by: Int, bw: Int, bh: Int, rotation: Int): String

    fun initialize() = nativeInit(copyCascadeToCache())
    fun addSample(yuv: ByteArray, w: Int, h: Int, name: String) = nativeAddSample(yuv, w, h, name)
    fun train() = nativeTrain(50)
    fun recognize(yuv: ByteArray, w: Int, h: Int) = nativeRecognize(yuv, w, h, THRESHOLD)
    fun saveModel() = nativeSave(File(context.filesDir, MODEL_FILE).absolutePath)
    fun loadModel(): Boolean {
        val f = File(context.filesDir, MODEL_FILE)
        return if (f.exists()) nativeLoad(f.absolutePath) else false
    }
    fun addSampleWithBox(yuv: ByteArray, w: Int, h: Int,
                         bx: Int, by: Int, bw: Int, bh: Int,
                         rotation: Int, name: String) =
        nativeAddSampleWithBox(yuv, w, h, bx, by, bw, bh, rotation, name)

    fun recognizeWithBox(yuv: ByteArray, w: Int, h: Int,
                         bx: Int, by: Int, bw: Int, bh: Int,
                         rotation: Int): String =
        nativeRecognizeWithBox(yuv, w, h, bx, by, bw, bh, rotation)

    private fun copyCascadeToCache(): String {
        val file = File(context.cacheDir, "haarcascade_frontalface_default.xml")
        if (!file.exists())
            context.assets.open("haarcascade_frontalface_default.xml")
                .use { FileOutputStream(file).use { out -> it.copyTo(out) } }
        return file.absolutePath
    }
}