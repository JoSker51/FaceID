package com.faceid

import android.os.Bundle
import android.widget.TextView
import androidx.appcompat.app.AppCompatActivity
import androidx.camera.core.*
import androidx.camera.lifecycle.ProcessCameraProvider
import androidx.camera.view.PreviewView
import androidx.core.content.ContextCompat
import com.google.mlkit.vision.common.InputImage
import com.google.mlkit.vision.face.FaceDetection
import com.google.mlkit.vision.face.FaceDetectorOptions
import java.util.concurrent.Executors

class CameraActivity : AppCompatActivity() {

    private lateinit var recognizer: FaceRecognizer
    private lateinit var resultText: TextView
    private val executor = Executors.newSingleThreadExecutor()

    private val recentResults = mutableListOf<String>()
    private val VOTE_WINDOW = 5

    private val faceDetector by lazy {
        val options = FaceDetectorOptions.Builder()
            .setPerformanceMode(FaceDetectorOptions.PERFORMANCE_MODE_FAST)
            .setMinFaceSize(0.15f)
            .build()
        FaceDetection.getClient(options)
    }

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        setContentView(R.layout.activity_camera)
        resultText = findViewById(R.id.resultText)
        recognizer = FaceRecognizer(this).apply { initialize(); loadModel() }
        startCamera()
    }

    private fun startCamera() {
        ProcessCameraProvider.getInstance(this).addListener({
            val provider = ProcessCameraProvider.getInstance(this).get()

            val preview = Preview.Builder().build().also {
                it.setSurfaceProvider(findViewById<PreviewView>(R.id.viewFinder).surfaceProvider)
            }

            val analyzer = ImageAnalysis.Builder()
                .setTargetResolution(android.util.Size(640, 480))
                .setBackpressureStrategy(ImageAnalysis.STRATEGY_KEEP_ONLY_LATEST)
                .setOutputImageFormat(ImageAnalysis.OUTPUT_IMAGE_FORMAT_YUV_420_888)
                .build().also {
                    it.setAnalyzer(executor) { proxy -> processFrame(proxy) }
                }

            try {
                provider.unbindAll()
                provider.bindToLifecycle(
                    this,
                    CameraSelector.DEFAULT_FRONT_CAMERA,
                    preview, analyzer
                )
            } catch (e: Exception) { e.printStackTrace() }

        }, ContextCompat.getMainExecutor(this))
    }

    private fun processFrame(proxy: ImageProxy) {
        val mediaImage = proxy.image ?: run { proxy.close(); return }
        val image = InputImage.fromMediaImage(mediaImage, proxy.imageInfo.rotationDegrees)

        faceDetector.process(image)
            .addOnSuccessListener { faces ->
                if (faces.isEmpty()) {
                    runOnUiThread { resultText.text = "Sin rostro" }
                    proxy.close()
                    return@addOnSuccessListener
                }

                val face = faces.maxByOrNull { it.boundingBox.width() * it.boundingBox.height() }!!
                val box = face.boundingBox
                val yuv = proxy.toNV21()

                val result = recognizer.recognizeWithBox(
                    yuv, proxy.width, proxy.height,
                    box.left, box.top, box.width(), box.height(),
                    proxy.imageInfo.rotationDegrees
                )

                recentResults.add(result)
                if (recentResults.size > VOTE_WINDOW)
                    recentResults.removeAt(0)

                val winner = recentResults.groupingBy { it }.eachCount()
                    .maxByOrNull { it.value }?.key ?: result

                runOnUiThread { resultText.text = winner }
                proxy.close()
            }
            .addOnFailureListener {
                runOnUiThread { resultText.text = "Sin rostro" }
                proxy.close()
            }
    }

    private fun ImageProxy.toNV21(): ByteArray {
        val y = planes[0].buffer; val u = planes[1].buffer; val v = planes[2].buffer
        val out = ByteArray(y.remaining() + u.remaining() + v.remaining())
        y.get(out, 0, y.remaining())
        v.get(out, y.capacity(), v.remaining())
        u.get(out, y.capacity() + v.capacity(), u.remaining())
        return out
    }

    override fun onDestroy() { super.onDestroy(); executor.shutdown() }
}