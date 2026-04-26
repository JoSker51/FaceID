package com.faceid

import android.content.Intent
import android.os.Bundle
import androidx.appcompat.app.AppCompatActivity
import com.faceid.databinding.ActivityMainBinding

class MainActivity : AppCompatActivity() {

    private lateinit var binding: ActivityMainBinding
    private lateinit var recognizer: FaceRecognizer

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        binding = ActivityMainBinding.inflate(layoutInflater)
        setContentView(binding.root)

        recognizer = FaceRecognizer(this).apply { initialize() }

        binding.btnTrain.setOnClickListener {
            startActivity(Intent(this, TrainingActivity::class.java))
        }

        binding.btnRecognize.setOnClickListener {
            if (recognizer.loadModel()) {
                startActivity(Intent(this, CameraActivity::class.java))
            } else {
                binding.tvStatus.text = "No hay modelo entrenado. Entrena primero."
            }
        }
    }
}