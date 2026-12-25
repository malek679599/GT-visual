package com.gtvisual.app.engine

import android.graphics.Bitmap

/** RGB float [0,1]. Confirm exported model tensor layout before inference. */
object ImagePreprocessor {
    fun toRgbFloat(bitmap: Bitmap): FloatArray {
        val w = bitmap.width
        val h = bitmap.height
        val pixels = IntArray(w * h)
        bitmap.getPixels(pixels, 0, w, 0, 0, w, h)
        val out = FloatArray(w * h * 3)
        for (i in pixels.indices) {
            val p = pixels[i]
            val j = i * 3
            out[j] = ((p shr 16) and 255) / 255f
            out[j + 1] = ((p shr 8) and 255) / 255f
            out[j + 2] = (p and 255) / 255f
        }
        return out
    }
}
