package com.gtvisual.app

import android.graphics.Bitmap
import android.graphics.BitmapFactory
import android.net.Uri
import android.os.Bundle
import android.provider.MediaStore
import androidx.activity.ComponentActivity
import androidx.activity.compose.setContent
import androidx.activity.compose.rememberLauncherForActivityResult
import androidx.activity.result.contract.ActivityResultContracts
import androidx.compose.foundation.Image
import androidx.compose.foundation.background
import androidx.compose.foundation.layout.*
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.foundation.verticalScroll
import androidx.compose.material3.*
import androidx.compose.runtime.*
import androidx.compose.ui.Modifier
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.asImageBitmap
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.unit.dp
import androidx.compose.ui.platform.LocalContext
import com.gtvisual.app.engine.RealEsrganUpscaler
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext
import java.io.OutputStream

private val Bg = Color(0xFF08090C)
private val Panel = Color(0xFF171017)
private val Red = Color(0xFFFF3655)
private val Muted = Color(0xFFB99BA4)

class MainActivity : ComponentActivity() {
    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        setContent { GTVisualScreen() }
    }
}

@Composable
private fun GTVisualScreen() {
    val context = LocalContext.current
    val scope = rememberCoroutineScope()
    var source by remember { mutableStateOf<Bitmap?>(null) }
    var enhanced by remember { mutableStateOf<Bitmap?>(null) }
    var status by remember { mutableStateOf("Ready — select an image to upscale 2×") }
    var busy by remember { mutableStateOf(false) }
    var elapsed by remember { mutableStateOf(0L) }

    val picker = rememberLauncherForActivityResult(ActivityResultContracts.GetContent()) { uri: Uri? ->
        if (uri != null) {
            busy = true
            enhanced = null
            scope.launch {
                val loaded = withContext(Dispatchers.IO) {
                    context.contentResolver.openInputStream(uri)?.use { stream ->
                        val bounds = BitmapFactory.Options().apply { inJustDecodeBounds = true }
                        context.contentResolver.openInputStream(uri)?.use { BitmapFactory.decodeStream(it, null, bounds) }
                        var sample = 1
                        while (bounds.outWidth / sample > 2048 || bounds.outHeight / sample > 2048) sample *= 2
                        val opts = BitmapFactory.Options().apply { inSampleSize = sample; inPreferredConfig = Bitmap.Config.ARGB_8888 }
                        BitmapFactory.decodeStream(stream, null, opts)
                    }
                }
                source = loaded
                status = if (loaded == null) "Could not decode this image." else "Image loaded. Ready for AI 2× upscale."
                busy = false
            }
        }
    }

    val saveLauncher = rememberLauncherForActivityResult(ActivityResultContracts.CreateDocument("image/png")) { uri: Uri? ->
        val output = enhanced
        if (uri != null && output != null) {
            scope.launch {
                val saved = withContext(Dispatchers.IO) {
                    context.contentResolver.openOutputStream(uri)?.use { output.compress(Bitmap.CompressFormat.PNG, 100, it) } ?: false
                }
                status = if (saved) "Upscaled PNG saved." else "Could not save the image."
            }
        }
    }

    MaterialTheme(colorScheme = darkColorScheme(
        background = Bg, surface = Panel, primary = Red,
        onPrimary = Color.White, onBackground = Color.White, onSurface = Color.White
    )) {
        Column(
            Modifier.fillMaxSize().background(Bg).verticalScroll(rememberScrollState()).padding(20.dp),
            verticalArrangement = Arrangement.spacedBy(16.dp)
        ) {
            Text("GT VISUAL", color = Red, style = MaterialTheme.typography.headlineLarge, fontWeight = FontWeight.Black)
            Text("ON-DEVICE AI UPSCALING", color = Muted, style = MaterialTheme.typography.labelMedium)
            Card(colors = CardDefaults.cardColors(containerColor = Panel), shape = RoundedCornerShape(20.dp)) {
                Column(Modifier.padding(18.dp), verticalArrangement = Arrangement.spacedBy(7.dp)) {
                    Text("AI ENGINE", color = Red, fontWeight = FontWeight.Bold)
                    Text("Model: RealESRGAN x2plus")
                    Text("Runtime: LiteRT • CPU inference")
                    Text("Output: 2× resolution • overlapped tile blending")
                    Text(status, color = Muted, style = MaterialTheme.typography.bodySmall)
                    if (elapsed > 0) Text("Last inference: ${elapsed} ms", color = Muted)
                }
            }
            Button(onClick = { picker.launch("image/*") }, enabled = !busy, modifier = Modifier.fillMaxWidth()) {
                Text("SELECT IMAGE")
            }
            Button(
                onClick = {
                    val input = source ?: return@Button
                    busy = true
                    status = "Running RealESRGAN x2plus…"
                    scope.launch {
                        val start = System.nanoTime()
                        try {
                            val result = withContext(Dispatchers.Default) {
                                RealEsrganUpscaler(context).use { it.upscale(input) }
                            }
                            enhanced = result
                            elapsed = (System.nanoTime() - start) / 1_000_000
                            status = "AI upscale complete — 2× output generated."
                        } catch (e: Exception) {
                            status = "Upscale failed: ${e.message ?: "unknown error"}"
                        } finally {
                            busy = false
                        }
                    }
                },
                enabled = source != null && !busy,
                modifier = Modifier.fillMaxWidth()
            ) { Text("UPSCALE WITH AI • 2×") }

            if (busy) {
                LinearProgressIndicator(Modifier.fillMaxWidth(), color = Red)
                Text("Processing locally on this phone. Large images may take longer.", color = Muted)
            }
            source?.let { image ->
                Card(colors = CardDefaults.cardColors(containerColor = Panel)) {
                    Column(Modifier.padding(12.dp), verticalArrangement = Arrangement.spacedBy(8.dp)) {
                        Text("ORIGINAL", color = Red, fontWeight = FontWeight.Bold)
                        Image(image.asImageBitmap(), contentDescription = "Original image",
                            modifier = Modifier.fillMaxWidth().heightIn(max = 360.dp))
                        Text("${image.width} × ${image.height}", color = Muted)
                    }
                }
            }
            enhanced?.let { image ->
                Card(colors = CardDefaults.cardColors(containerColor = Panel)) {
                    Column(Modifier.padding(12.dp), verticalArrangement = Arrangement.spacedBy(8.dp)) {
                        Text("AI UPSCALED RESULT", color = Red, fontWeight = FontWeight.Bold)
                        Image(image.asImageBitmap(), contentDescription = "AI upscaled image",
                            modifier = Modifier.fillMaxWidth().heightIn(max = 420.dp))
                        Text("${image.width} × ${image.height}", color = Muted)
                        Button(onClick = { saveLauncher.launch("GTVisual-upscaled.png") }, modifier = Modifier.fillMaxWidth()) {
                            Text("SAVE UPSCALED PNG")
                        }
                    }
                }
            }
            Card(colors = CardDefaults.cardColors(containerColor = Panel)) {
                Column(Modifier.padding(18.dp), verticalArrangement = Arrangement.spacedBy(7.dp)) {
                    Text("WHAT THIS BUILD DOES", color = Red, fontWeight = FontWeight.Bold)
                    Text("• Runs the RealESRGAN x2plus neural model on-device.")
                    Text("• Uses bounded 64×64 tiles with overlap blending.")
                    Text("• Exports a full-resolution PNG.")
                    Text("• No network upload, game modification, or anti-cheat interaction.")
                }
            }
            Text("This is an image upscaler, not a global live-game frame interceptor. Android does not expose a supported API for replacing other games’ rendered frames.", color = Muted, style = MaterialTheme.typography.bodySmall)
        }
    }
}
