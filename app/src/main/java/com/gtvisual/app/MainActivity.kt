package com.gtvisual.app

import android.graphics.BitmapFactory
import android.net.Uri
import android.os.Bundle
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
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext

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
    var bitmap by remember { mutableStateOf<android.graphics.Bitmap?>(null) }
    var status by remember { mutableStateOf("Model not installed — preview mode") }
    var loading by remember { mutableStateOf(false) }

    val picker = rememberLauncherForActivityResult(ActivityResultContracts.GetContent()) { uri: Uri? ->
        if (uri != null) {
            loading = true
            scope.launch {
                bitmap = withContext(Dispatchers.IO) {
                    context.contentResolver.openInputStream(uri)?.use { BitmapFactory.decodeStream(it) }
                }
                status = if (bitmap != null) "Image loaded. AI inference awaits a validated model." else "Image could not be decoded."
                loading = false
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
            Text("ON-DEVICE AI IMAGE ENGINE", color = Muted, style = MaterialTheme.typography.labelMedium)
            Card(colors = CardDefaults.cardColors(containerColor = Panel), shape = RoundedCornerShape(20.dp)) {
                Column(Modifier.padding(18.dp), verticalArrangement = Arrangement.spacedBy(7.dp)) {
                    Text("ENGINE STATUS", color = Red, fontWeight = FontWeight.Bold)
                    Text("Model: RealESRGAN x2plus")
                    Text("Runtime: LiteRT")
                    Text("Execution: not enabled until model validation")
                    Text(status, color = Muted, style = MaterialTheme.typography.bodySmall)
                }
            }
            Button(onClick = { picker.launch("image/*") }, modifier = Modifier.fillMaxWidth()) {
                Text("SELECT TEST IMAGE")
            }
            if (loading) CircularProgressIndicator(color = Red)
            bitmap?.let { image ->
                Card(colors = CardDefaults.cardColors(containerColor = Panel)) {
                    Column(Modifier.padding(12.dp)) {
                        Text("INPUT PREVIEW", color = Red, fontWeight = FontWeight.Bold)
                        Spacer(Modifier.height(8.dp))
                        Image(image.asImageBitmap(), contentDescription = "Selected test image",
                            modifier = Modifier.fillMaxWidth().heightIn(max = 360.dp))
                        Text("${image.width} × ${image.height}", color = Muted)
                    }
                }
            }
            Card(colors = CardDefaults.cardColors(containerColor = Panel)) {
                Column(Modifier.padding(18.dp), verticalArrangement = Arrangement.spacedBy(7.dp)) {
                    Text("PIPELINE", color = Red, fontWeight = FontWeight.Bold)
                    Text("1. Image decode — implemented")
                    Text("2. RGB tensor preprocessing — next")
                    Text("3. RealESRGAN x2 inference — pending")
                    Text("4. Output reconstruction — pending")
                    Text("5. Benchmark — pending")
                }
            }
            Text("This build is an image-import and preview harness, not yet an upscaler.",
                color = Muted, style = MaterialTheme.typography.bodySmall)
        }
    }
}
