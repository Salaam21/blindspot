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
import android.view.GestureDetector
import android.view.MotionEvent
import android.view.Surface
import android.graphics.SurfaceTexture
import android.view.TextureView
import android.view.View
import android.widget.TextView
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
    private var lastAnnouncedLabel: String? = null // So we update when dominant object changes
    private lateinit var infoText: TextView
    private var documentDominantSince: Long? = null // For auto-read when document in view
    private var autoReadTriggeredForCurrentDocument = false
    private val documentAutoReadDelay = 2500L // ms document must be dominant before auto-read
    private var lastDocumentAnnouncement = 0L
    private val documentPromptInterval = 4000L // Remind "double-tap to read" every 4s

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
        infoText = findViewById(R.id.infoText)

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

        // Button: always start reading whatever is in view (no need to "detect" document first)
        findViewById<View>(R.id.btn_scan_document).setOnClickListener {
            startDocumentReading()
        }

        // Double-tap anywhere on camera view: always read whatever text is in view (works for any document, no detection needed)
        val gestureDetector = GestureDetector(this, object : GestureDetector.SimpleOnGestureListener() {
            override fun onDoubleTap(e: MotionEvent): Boolean {
                startDocumentReading()
                return true
            }
        })
        imageView.setOnTouchListener { _, event ->
            gestureDetector.onTouchEvent(event)
            true
        }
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
        val currentFrameDetections = mutableListOf<Pair<String, Pair<FloatArray, Float>>>() // label, (location, area)
        isDocumentMode = false // Reset document mode

        scores.forEachIndexed { index, score ->
            if (score > 0.7) {
                val label = labels[classes[index].toInt()]
                val location = locations.sliceArray(index * 4 until (index + 1) * 4)
                val boxWidth = (location[3] - location[1]) * width
                val boxHeight = (location[2] - location[0]) * height
                val area: Float = boxWidth * boxHeight
                currentFrameDetections.add(label to (location to area))
                drawBoundingBox(canvas, location, width, height, label, estimateDistance(location, width, height))
                if (isDocumentLike(label)) isDocumentMode = true
                activeObjects.add(label)
            }
        }

        // Clear throttle for objects that left the frame so name updates when you point at something new
        val currentLabels = currentFrameDetections.map { it.first }.toSet()
        lastDetected.keys.toList().forEach { label ->
            if (label !in currentLabels) lastDetected.remove(label)
        }
        val removedObjects = activeObjects - currentLabels
        removedObjects.forEach { activeObjects.remove(it) }

        imageView.setImageBitmap(mutableBitmap)

        // Announce only the dominant (largest) object so the spoken name updates when you move to another object
        if (currentFrameDetections.isNotEmpty()) {
            val dominant = currentFrameDetections.maxByOrNull { it.second.second }!!
            val label = dominant.first
            val location = dominant.second.first
            val distance = estimateDistance(location, width, height)
            val isDocument = isDocumentLike(label)

            if (isDocument) {
                documentDominantSince = documentDominantSince ?: currentTime
                val elapsed = currentTime - (documentDominantSince ?: 0L)
                if (!autoReadTriggeredForCurrentDocument && elapsed >= documentAutoReadDelay) {
                    autoReadTriggeredForCurrentDocument = true
                    runOnUiThread { startDocumentReading() }
                }
            } else {
                documentDominantSince = null
                autoReadTriggeredForCurrentDocument = false
            }

            val announcement = if (isDocument)
                "$label in view. Double-tap screen to read."
            else
                "$label $distance meters"
            runOnUiThread { infoText.text = announcement }
            val detectionTime = lastDetected[label] ?: 0L
            val labelChanged = label != lastAnnouncedLabel
            val shouldRemindDocument = isDocument && currentTime - lastDocumentAnnouncement >= documentPromptInterval
            if (labelChanged || currentTime - detectionTime >= detectionInterval || shouldRemindDocument) {
                lastAnnouncedLabel = label
                lastDetected[label] = currentTime
                if (shouldRemindDocument) lastDocumentAnnouncement = currentTime
                ttsQueue.clear()
                ttsQueue.offer(announcement)
                processTTSQueue()
            }
        } else {
            documentDominantSince = null
            autoReadTriggeredForCurrentDocument = false
            runOnUiThread { infoText.text = "Detecting objects..." }
            lastAnnouncedLabel = null
        }
    }

    // Book or document in view: offer read-aloud (model has "book"; some models use "document")
    private fun isDocumentLike(label: String): Boolean {
        val lower = label.lowercase()
        return lower == "document" || lower == "book"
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
        if (isReadingDocument) return
        isReadingDocument = true
        tts.speak("Reading document.", TextToSpeech.QUEUE_FLUSH, null, null)
        val image = InputImage.fromBitmap(textureView.bitmap!!, 0)
        val recognizer = TextRecognition.getClient(TextRecognizerOptions.DEFAULT_OPTIONS)
        recognizer.process(image)
            .addOnSuccessListener { visionText ->
                val text = visionText.text.trim()
                if (text.isNotEmpty()) {
                    tts.speak(text, TextToSpeech.QUEUE_FLUSH, null, null)
                } else {
                    tts.speak("No text found. Try moving closer or improving the light.", TextToSpeech.QUEUE_FLUSH, null, null)
                }
            }
            .addOnFailureListener { e ->
                Log.e("OCR", "Text recognition failed", e)
                tts.speak("Could not read document. Try again.", TextToSpeech.QUEUE_FLUSH, null, null)
            }
            .addOnCompleteListener {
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
