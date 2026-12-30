package app.phonedive

import android.app.Activity
import android.content.Context
import android.content.Intent
import android.graphics.Bitmap
import android.graphics.PixelFormat
import android.hardware.display.DisplayManager
import android.hardware.display.VirtualDisplay
import android.media.ImageReader
import android.media.projection.MediaProjection
import android.media.projection.MediaProjectionManager
import android.os.Handler
import android.os.HandlerThread
import android.os.SystemClock
import java.util.concurrent.atomic.AtomicBoolean

/**
 * Shared optional MediaProjection screen stream for all non-WebRTC providers
 * (Gemini Live, OpenAI Realtime, ChatGPT, DeepSeek, Gemini Flash, OpenRouter, Claude).
 *
 * Drains every arriving virtual-display frame inside `onImageAvailableListener` into a cached
 * ARGB_8888 Bitmap (immediately closing the `Image` so the 2-buffer `ImageReader` never stalls),
 * so [latestBitmap] returns a fresh copy in ~2-4 ms even on static screens right after settle.
 */
class MediaProjectionStream(private val context: Context) {
    @Volatile private var projection: MediaProjection? = null
    @Volatile private var virtualDisplay: VirtualDisplay? = null
    @Volatile private var imageReader: ImageReader? = null
    @Volatile private var thread: HandlerThread? = null
    @Volatile private var lastFrameAtMs: Long = 0L
    @Volatile private var lastRequestedAtMs: Long = 0L
    private var stagingFrame: Bitmap? = null
    private var cachedFrame: Bitmap? = null
    private val stopped = AtomicBoolean(true)
    private val lock = Any()

    val isActive: Boolean get() = !stopped.get() && projection != null && imageReader != null

    /** Starts the ImageReader virtual display using a single-use MediaProjection grant Intent. */
    fun start(permissionData: Intent, screenWidth: Int, screenHeight: Int, densityDpi: Int, onRevoked: () -> Unit = {}): Boolean {
        stop()
        val mgr = context.getSystemService(MediaProjectionManager::class.java) ?: return false
        val mp = runCatching { mgr.getMediaProjection(Activity.RESULT_OK, permissionData) }.getOrNull() ?: return false
        val (capW, capH) = StimeVideoEncoderFactory.captureSize(screenWidth, screenHeight)
        val ht = HandlerThread("PhoneDive-Projection").apply { start() }
        val handler = Handler(ht.looper)
        val reader = ImageReader.newInstance(capW, capH, PixelFormat.RGBA_8888, 2)
        reader.setOnImageAvailableListener({ r -> drainLatest(r, force = false) }, handler)

        val stopNotified = AtomicBoolean(false)
        val callback = object : MediaProjection.Callback() {
            override fun onStop() {
                val shouldNotify = !stopped.get() && stopNotified.compareAndSet(false, true)
                stop()
                if (shouldNotify) onRevoked()
            }
        }
        mp.registerCallback(callback, handler)
        val vd = runCatching {
            mp.createVirtualDisplay(
                "PhoneDive-Screen",
                capW,
                capH,
                densityDpi.coerceAtLeast(160),
                DisplayManager.VIRTUAL_DISPLAY_FLAG_AUTO_MIRROR,
                reader.surface,
                null,
                handler,
            )
        }.getOrNull()
        if (vd == null) {
            runCatching { mp.stop() }
            runCatching { reader.close() }
            ht.quitSafely()
            return false
        }
        synchronized(lock) {
            projection = mp
            virtualDisplay = vd
            imageReader = reader
            thread = ht
            stopped.set(false)
        }
        L.i("PhoneDive", "MediaProjection fast stream started (${capW}x${capH})")
        return true
    }

    private fun drainLatest(reader: ImageReader, force: Boolean) {
        val image = runCatching { reader.acquireLatestImage() }.getOrNull() ?: return
        try {
            val now = SystemClock.uptimeMillis()
            // Skip full GPU-to-CPU pixel copies during idle stretches once we have a valid initial frame.
            val demandActive = force || cachedFrame == null || (now - lastRequestedAtMs <= ACTIVE_DEMAND_WINDOW_MS)
            if (!demandActive) return
            val plane = image.planes.firstOrNull() ?: return
            val buf = plane.buffer
            val pixelStride = plane.pixelStride
            val rowStride = plane.rowStride
            val imgW = image.width
            val imgH = image.height
            val rowPadding = rowStride - pixelStride * imgW
            val paddedW = imgW + rowPadding / pixelStride
            synchronized(lock) {
                if (stopped.get()) return
                val target = cachedFrame?.takeIf { !it.isRecycled && it.width == imgW && it.height == imgH && it.isMutable }
                    ?: Bitmap.createBitmap(imgW, imgH, Bitmap.Config.ARGB_8888).also {
                        cachedFrame?.recycle()
                        cachedFrame = it
                    }
                if (paddedW == imgW) {
                    buf.rewind()
                    target.copyPixelsFromBuffer(buf)
                } else {
                    val stage = stagingFrame?.takeIf { !it.isRecycled && it.width == paddedW && it.height == imgH && it.isMutable }
                        ?: Bitmap.createBitmap(paddedW, imgH, Bitmap.Config.ARGB_8888).also {
                            stagingFrame?.recycle()
                            stagingFrame = it
                        }
                    buf.rewind()
                    stage.copyPixelsFromBuffer(buf)
                    val canvas = android.graphics.Canvas(target)
                    canvas.drawBitmap(stage, 0f, 0f, null)
                }
                lastFrameAtMs = now
            }
        } catch (_: Throwable) {
        } finally {
            image.close()
        }
    }

    /** Returns an immutable copy of the newest cached GPU frame (~2-4 ms, works on static screens too). */
    fun latestBitmap(): Bitmap? {
        lastRequestedAtMs = SystemClock.uptimeMillis()
        val reader = imageReader
        if (reader != null && !stopped.get()) {
            drainLatest(reader, force = true)
        }
        synchronized(lock) {
            val frame = cachedFrame?.takeIf { !it.isRecycled } ?: return null
            return runCatching { frame.copy(Bitmap.Config.ARGB_8888, false) }.getOrNull()
        }
    }

    fun stop() {
        val mpToStop: MediaProjection?
        val vdToRelease: VirtualDisplay?
        val readerToClose: ImageReader?
        val threadToQuit: HandlerThread?
        synchronized(lock) {
            if (!stopped.compareAndSet(false, true) && projection == null && imageReader == null) return
            vdToRelease = virtualDisplay
            readerToClose = imageReader
            mpToStop = projection
            threadToQuit = thread
            virtualDisplay = null
            imageReader = null
            projection = null
            thread = null
            stagingFrame?.recycle()
            stagingFrame = null
            cachedFrame?.recycle()
            cachedFrame = null
            lastFrameAtMs = 0L
            lastRequestedAtMs = 0L
        }
        runCatching { vdToRelease?.release() }
        runCatching { readerToClose?.close() }
        runCatching { mpToStop?.stop() }
        threadToQuit?.quitSafely()
    }

    private companion object {
        const val ACTIVE_DEMAND_WINDOW_MS = 2000L
    }
}
