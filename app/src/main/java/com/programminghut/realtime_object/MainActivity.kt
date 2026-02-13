package com.programminghut.realtime_object

import android.annotation.SuppressLint
import android.content.Context
import android.content.pm.PackageManager
import android.graphics.*
import android.hardware.camera2.CameraCaptureSession
import android.hardware.camera2.CameraDevice
import android.hardware.camera2.CameraManager
import android.os.Bundle
import android.os.Handler
import android.os.HandlerThread
import android.os.SystemClock
import android.speech.tts.TextToSpeech
import android.util.Log
import android.view.Surface
import android.graphics.SurfaceTexture
import android.view.TextureView
import android.widget.ImageView
import androidx.appcompat.app.AppCompatActivity
import androidx.core.content.ContextCompat
import com.google.mlkit.vision.common.InputImage
import com.google.mlkit.vision.text.TextRecognition
import com.google.mlkit.vision.text.latin.TextRecognizerOptions
import com.programminghut.realtime_object.ml.SsdMobilenetV11Metadata1
import org.tensorflow.lite.support.common.FileUtil
import org.tensorflow.lite.support.image.ImageProcessor
import org.tensorflow.lite.support.image.TensorImage
import org.tensorflow.lite.support.image.ops.ResizeOp
import java.util.*
import java.util.concurrent.ExecutorService
import java.util.concurrent.Executors
import kotlin.math.sqrt

class MainActivity : AppCompatActivity(), TextToSpeech.OnInitListener {

    private lateinit var labels: List<String>
    private lateinit var imageProcessor: ImageProcessor
    private lateinit var bitmap: Bitmap
    private lateinit var imageView: ImageView
    private lateinit var textureView: TextureView
    private lateinit var cameraDevice: CameraDevice
    private lateinit var handler: Handler
    private lateinit var tts: TextToSpeech
    private lateinit var cameraManager: CameraManager
    private lateinit var model: SsdMobilenetV11Metadata1

    private val lastDetected = HashMap<String, Long>() // To track last detection times
    private val detectionInterval = 500L // Detection update interval in ms
    private val ttsExecutor: ExecutorService = Executors.newSingleThreadExecutor()
    private val ttsQueue = LinkedList<String>() // Queue for TTS messages
    private var frameCounter = 0
    private var isDocumentMode = false // To handle document reading mode
    private var isReadingDocument = false
    private val activeObjects = mutableSetOf<String>() // Track currently active objects

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        setContentView(R.layout.activity_main)

        // Initialize permissions, TTS, and model
        requestPermissions()
        tts = TextToSpeech(this, this)
        labels = FileUtil.loadLabels(this, "labels.txt")
        imageProcessor = ImageProcessor.Builder()
            .add(ResizeOp(300, 300, ResizeOp.ResizeMethod.BILINEAR))
            .build()
        model = SsdMobilenetV11Metadata1.newInstance(this)

        val handlerThread = HandlerThread("VideoThread")
        handlerThread.start()
        handler = Handler(handlerThread.looper)

        // Find views
        textureView = findViewById(R.id.textureView)
        imageView = findViewById(R.id.imageView)

        textureView.surfaceTextureListener = object : TextureView.SurfaceTextureListener {
            override fun onSurfaceTextureAvailable(surfaceTexture: SurfaceTexture, width: Int, height: Int) {
                openCamera()
            }

            override fun onSurfaceTextureSizeChanged(surfaceTexture: SurfaceTexture, width: Int, height: Int) {}
            override fun onSurfaceTextureDestroyed(surfaceTexture: SurfaceTexture): Boolean = false
            override fun onSurfaceTextureUpdated(surfaceTexture: SurfaceTexture) {
                frameCounter++
                if (frameCounter % 2 != 0) return // Skip every other frame

                if (!isReadingDocument) {
                    processFrame()
                }
            }
        }

        cameraManager = getSystemService(Context.CAMERA_SERVICE) as CameraManager
    }

    // Process each frame and detect objects
    private fun processFrame() {
        bitmap = textureView.bitmap!!
        val image = TensorImage.fromBitmap(bitmap)
        val processedImage = imageProcessor.process(image)

        val outputs = model.process(processedImage)
        val locations = outputs.locationsAsTensorBuffer.floatArray
        val classes = outputs.classesAsTensorBuffer.floatArray
        val scores = outputs.scoresAsTensorBuffer.floatArray

        val mutableBitmap = bitmap.copy(Bitmap.Config.ARGB_8888, true)
        val canvas = Canvas(mutableBitmap)
        val height = mutableBitmap.height
        val width = mutableBitmap.width

        val currentTime = SystemClock.elapsedRealtime()
        val detectedObjects = mutableListOf<String>()
        isDocumentMode = false // Reset document mode

        scores.forEachIndexed { index, score ->
            if (score > 0.7) { // Adjust threshold for detecting all objects
                val label = labels[classes[index].toInt()]
                val detectionTime = lastDetected[label] ?: 0L
                if (currentTime - detectionTime >= detectionInterval) {
                    val location = locations.sliceArray(index * 4 until (index + 1) * 4)
                    val distance = estimateDistance(location, width, height)
                    drawBoundingBox(canvas, location, width, height, label, distance)

                    if (label.lowercase() == "document") {
                        isDocumentMode = true
                        detectedObjects.add("Document $distance meters. Click the button to read.")
                    } else {
                        detectedObjects.add("$label $distance meters")
                    }

                    // Add detected object to the active set
                    activeObjects.add(label)
                    lastDetected[label] = currentTime
                }
            }
        }

        // Remove objects that are no longer detected
        val currentDetectedLabels = detectedObjects.map { it.split(" ")[0] }.toSet()
        val removedObjects = activeObjects - currentDetectedLabels
        removedObjects.forEach { activeObjects.remove(it) }

        imageView.setImageBitmap(mutableBitmap)

        // Announce the detected objects
        if (detectedObjects.isNotEmpty()) {
            val announcement = detectedObjects.joinToString(", ")
            ttsQueue.offer(announcement)
            processTTSQueue()
        }
    }

    // Calculate approximate distance based on bounding box area
    private fun estimateDistance(location: FloatArray, width: Int, height: Int): String {
        val boxWidth = (location[3] - location[1]) * width
        val boxHeight = (location[2] - location[0]) * height
        val boxArea = boxWidth * boxHeight
        val distance = 1000 / sqrt(boxArea.toDouble()) // Simple distance approximation, calibrate as necessary
        return String.format("%.1f", distance)
    }

    // Draw bounding boxes and text labels for detected objects
    private fun drawBoundingBox(canvas: Canvas, location: FloatArray, width: Int, height: Int, label: String, distance: String) {
        val paint = Paint().apply {
            color = Color.RED
            style = Paint.Style.STROKE
            strokeWidth = 4f
        }
        canvas.drawRect(
            RectF(
                location[1] * width,
                location[0] * height,
                location[3] * width,
                location[2] * height
            ),
            paint
        )
        paint.style = Paint.Style.FILL
        paint.textSize = height / 20f
        canvas.drawText("$label, $distance meters", location[1] * width, location[0] * height - 10, paint)
    }

    // Start reading the detected document
    private fun startDocumentReading() {
        isReadingDocument = true
        val image = InputImage.fromBitmap(textureView.bitmap!!, 0)
        val recognizer = TextRecognition.getClient(TextRecognizerOptions.DEFAULT_OPTIONS)
        recognizer.process(image)
            .addOnSuccessListener { visionText ->
                tts.speak(visionText.text, TextToSpeech.QUEUE_FLUSH, null, null)
            }
            .addOnFailureListener { e ->
                Log.e("OCR", "Text recognition failed", e)
            }.addOnCompleteListener {
                isReadingDocument = false
            }
    }

    // Stop reading the document
    private fun stopDocumentReading() {
        tts.stop()
        isReadingDocument = false
    }

    // Process the TTS queue to speak detected objects or text
    private fun processTTSQueue() {
        if (tts.isSpeaking) return // If TTS is currently speaking, do nothing

        val message = ttsQueue.poll() ?: return // Get the next announcement from the queue
        tts.speak(message, TextToSpeech.QUEUE_FLUSH, null, null)
    }

    // Open the camera and start preview
    @SuppressLint("MissingPermission")
    private fun openCamera() {
        val cameraId = cameraManager.cameraIdList[0]
        cameraManager.openCamera(cameraId, object : CameraDevice.StateCallback() {
            override fun onOpened(camera: CameraDevice) {
                cameraDevice = camera
                val surfaceTexture = textureView.surfaceTexture
                val surface = Surface(surfaceTexture)
                val requestBuilder = camera.createCaptureRequest(CameraDevice.TEMPLATE_PREVIEW).apply {
                    addTarget(surface)
                }
                camera.createCaptureSession(listOf(surface), object : CameraCaptureSession.StateCallback() {
                    override fun onConfigured(session: CameraCaptureSession) {
                        session.setRepeatingRequest(requestBuilder.build(), null, handler)
                    }
                    override fun onConfigureFailed(session: CameraCaptureSession) {}
                }, handler)
            }
            override fun onDisconnected(camera: CameraDevice) {}
            override fun onError(camera: CameraDevice, error: Int) {}
        }, handler)
    }

    // Request camera permissions
    private fun requestPermissions() {
        if (ContextCompat.checkSelfPermission(this, android.Manifest.permission.CAMERA) != PackageManager.PERMISSION_GRANTED) {
            requestPermissions(arrayOf(android.Manifest.permission.CAMERA), 101)
        }
    }

    // Handle the result of permission request
    override fun onRequestPermissionsResult(requestCode: Int, permissions: Array<out String>, grantResults: IntArray) {
        super.onRequestPermissionsResult(requestCode, permissions, grantResults)
        if (requestCode == 101 && grantResults.isNotEmpty() && grantResults[0] == PackageManager.PERMISSION_GRANTED) {
            openCamera()
        } else {
            finish()
        }
    }

    // Initialize TextToSpeech
    override fun onInit(status: Int) {
        if (status == TextToSpeech.SUCCESS) {
            tts.language = Locale.US
            tts.setSpeechRate(1.1f)  // Adjust speed (higher is faster)
            tts.setPitch(1.0f)       // Adjust pitch
        } else {
            Log.e("TTS", "Initialization failed.")
        }
    }

    override fun onDestroy() {
        super.onDestroy()
        tts.shutdown()
    }
}
