package com.gtvisual.app.engine

import android.content.Context
import android.graphics.Bitmap
import org.tensorflow.lite.Interpreter
import java.io.File
import java.nio.ByteBuffer
import java.nio.ByteOrder
import kotlin.math.max
import kotlin.math.min

/**
 * Fixed-shape NHWC RealESRGAN x2plus runner.
 * The exported graph is specialized to 64x64 RGB float input and returns 128x128.
 * Tiles are overlapped and feather-blended to reduce visible tile boundaries.
 */
class RealEsrganUpscaler(context: Context) : AutoCloseable {
    private val interpreter: Interpreter

    init {
        val modelFile = File(context.filesDir, MODEL_NAME)
        if (!modelFile.exists()) {
            context.assets.open(MODEL_NAME).use { input ->
                modelFile.outputStream().use { output -> input.copyTo(output) }
            }
        }
        val options = Interpreter.Options().apply { setNumThreads(4) }
        interpreter = Interpreter(modelFile, options)
        require(interpreter.getInputTensor(0).shape().contentEquals(intArrayOf(1, TILE, TILE, 3))) {
            "Unexpected model input shape"
        }
        require(interpreter.getOutputTensor(0).shape().contentEquals(intArrayOf(1, TILE * 2, TILE * 2, 3))) {
            "Unexpected model output shape"
        }
    }

    fun upscale(source: Bitmap): Bitmap {
        require(source.width <= MAX_SIDE && source.height <= MAX_SIDE) {
            "Image is too large. Maximum side is $MAX_SIDE pixels."
        }
        val input = if (source.config == Bitmap.Config.ARGB_8888) source else source.copy(Bitmap.Config.ARGB_8888, false)
        val outW = input.width * 2
        val outH = input.height * 2
        val sums = FloatArray(outW * outH * 3)
        val weights = FloatArray(outW * outH)
        val pixels = IntArray(TILE * TILE)
        val stride = TILE - OVERLAP

        var top = 0
        while (top < input.height) {
            var left = 0
            while (left < input.width) {
                val validW = min(TILE, input.width - left)
                val validH = min(TILE, input.height - top)
                val tilePixels = IntArray(TILE * TILE)
                for (y in 0 until TILE) {
                    for (x in 0 until TILE) {
                        val sx = min(input.width - 1, left + x)
                        val sy = min(input.height - 1, top + y)
                        tilePixels[y * TILE + x] = input.getPixel(sx, sy)
                    }
                }
                val inputBuffer = ByteBuffer.allocateDirect(TILE * TILE * 3 * 4).order(ByteOrder.nativeOrder())
                for (p in tilePixels) {
                    inputBuffer.putFloat(((p shr 16) and 255) / 255f)
                    inputBuffer.putFloat(((p shr 8) and 255) / 255f)
                    inputBuffer.putFloat((p and 255) / 255f)
                }
                inputBuffer.rewind()
                val outputBuffer = ByteBuffer.allocateDirect(TILE * 2 * TILE * 2 * 3 * 4).order(ByteOrder.nativeOrder())
                interpreter.run(inputBuffer, outputBuffer)
                outputBuffer.rewind()
                val tileOut = FloatArray(TILE * 2 * TILE * 2 * 3)
                outputBuffer.asFloatBuffer().get(tileOut)

                for (y in 0 until validH * 2) {
                    val gy = top * 2 + y
                    for (x in 0 until validW * 2) {
                        val gx = left * 2 + x
                        val edgeX = min(x + 1, validW * 2 - x).toFloat()
                        val edgeY = min(y + 1, validH * 2 - y).toFloat()
                        val feather = min(1f, min(edgeX / (OVERLAP * 2f), edgeY / (OVERLAP * 2f))).coerceAtLeast(0.08f)
                        val dst = gy * outW + gx
                        val src = (y * TILE * 2 + x) * 3
                        val d = dst * 3
                        sums[d] += tileOut[src].coerceIn(0f, 1f) * feather
                        sums[d + 1] += tileOut[src + 1].coerceIn(0f, 1f) * feather
                        sums[d + 2] += tileOut[src + 2].coerceIn(0f, 1f) * feather
                        weights[dst] += feather
                    }
                }
                left += stride
            }
            top += stride
        }

        val resultPixels = IntArray(outW * outH)
        for (i in resultPixels.indices) {
            val w = max(weights[i], 0.0001f)
            val j = i * 3
            val r = (sums[j] / w * 255f).toInt().coerceIn(0, 255)
            val g = (sums[j + 1] / w * 255f).toInt().coerceIn(0, 255)
            val b = (sums[j + 2] / w * 255f).toInt().coerceIn(0, 255)
            resultPixels[i] = -0x1000000 or (r shl 16) or (g shl 8) or b
        }
        return Bitmap.createBitmap(resultPixels, outW, outH, Bitmap.Config.ARGB_8888)
    }

    override fun close() = interpreter.close()

    companion object {
        const val MODEL_NAME = "realesrgan_x2plus.tflite"
        private const val TILE = 64
        private const val OVERLAP = 8
        private const val MAX_SIDE = 2048
    }
}
