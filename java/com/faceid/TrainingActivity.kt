package com.faceid

import android.os.Bundle
import android.widget.Toast
import androidx.appcompat.app.AppCompatActivity
import androidx.camera.core.*
import androidx.camera.lifecycle.ProcessCameraProvider
import androidx.camera.view.PreviewView
import androidx.core.content.ContextCompat
import com.faceid.databinding.ActivityTrainingBinding
import com.google.mlkit.vision.common.InputImage
import com.google.mlkit.vision.face.FaceDetection
import com.google.mlkit.vision.face.FaceDetectorOptions
import java.util.concurrent.Executors

class TrainingActivity : AppCompatActivity() {

    private lateinit var binding: ActivityTrainingBinding
    private lateinit var recognizer: FaceRecognizer
    private val executor = Executors.newSingleThreadExecutor()

    private var sampleCount = 0
    private val MAX_SAMPLES = 10
    private var capturing = false

    private val faceDetector by lazy {
        val options = FaceDetectorOptions.Builder()
            .setPerformanceMode(FaceDetectorOptions.PERFORMANCE_MODE_FAST)
            .setMinFaceSize(0.15f)
            .build()
        FaceDetection.getClient(options)
    }

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        binding = ActivityTrainingBinding.inflate(layoutInflater)
        setContentView(binding.root)

        recognizer = FaceRecognizer(this).apply { initialize() }

        startCamera()

        binding.btnCapture.setOnClickListener {
            val name = binding.etName.text.toString().trim()
            if (name.isEmpty()) {
                Toast.makeText(this, "Escribe tu nombre primero", Toast.LENGTH_SHORT).show()
                return@setOnClickListener
            }
            if (sampleCount >= MAX_SAMPLES) {
                Toast.makeText(this, "Ya tienes $MAX_SAMPLES muestras. Entrena.", Toast.LENGTH_SHORT).show()
                return@setOnClickListener
            }
            capturing = true
        }

        binding.btnTrain.setOnClickListener {
            if (sampleCount == 0) {
                Toast.makeText(this, "Captura al menos una imagen", Toast.LENGTH_SHORT).show()
                return@setOnClickListener
            }
            binding.tvStatus.text = "Entrenando PCA..."
            binding.btnTrain.isEnabled = false
            Thread {
                val ok = recognizer.train()
                if (ok) recognizer.saveModel()
                runOnUiThread {
                    if (ok) {
                        binding.tvStatus.text = "✅ Modelo entrenado y guardado"
                        Toast.makeText(this, "Listo! Ya puedes reconocer.", Toast.LENGTH_LONG).show()
                    } else {
                        binding.tvStatus.text = "❌ Error al entrenar"
                        binding.btnTrain.isEnabled = true
                    }
                }
            }.start()
        }
    }

    private fun startCamera() {
        ProcessCameraProvider.getInstance(this).addListener({
            val provider = ProcessCameraProvider.getInstance(this).get()

            val preview = Preview.Builder().build().also {
                it.setSurfaceProvider(binding.viewFinder.surfaceProvider)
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
        if (!capturing) { proxy.close(); return }

        val name = binding.etName.text.toString().trim()
        val mediaImage = proxy.image ?: run { proxy.close(); return }

        val image = InputImage.fromMediaImage(mediaImage, proxy.imageInfo.rotationDegrees)

        faceDetector.process(image)
            .addOnSuccessListener { faces ->
                if (faces.isEmpty()) {
                    runOnUiThread { binding.tvStatus.text = "❌ No se detectó rostro, intentá de nuevo" }
                    capturing = false
                    proxy.close()
                    return@addOnSuccessListener
                }

                val face = faces.maxByOrNull { it.boundingBox.width() * it.boundingBox.height() }!!
                val box = face.boundingBox

                android.util.Log.e("FaceID_PCA", "Box: ${box.left},${box.top} ${box.width()}x${box.height()} rotation=${proxy.imageInfo.rotationDegrees}")

                val yuv = proxy.toNV21()
                val ok = recognizer.addSampleWithBox(
                    yuv, proxy.width, proxy.height,
                    box.left, box.top, box.width(), box.height(),
                    proxy.imageInfo.rotationDegrees,
                    name
                )

                runOnUiThread {
                    if (ok) {
                        sampleCount++
                        binding.tvStatus.text = "Muestra $sampleCount/$MAX_SAMPLES capturada ✅"
                        binding.progressBar.progress = (sampleCount * 100) / MAX_SAMPLES
                    } else {
                        binding.tvStatus.text = "❌ Error procesando"
                    }
                }
                capturing = false
                proxy.close()
            }
            .addOnFailureListener {
                capturing = false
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