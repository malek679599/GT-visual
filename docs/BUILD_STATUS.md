# GT Visual Android build

- Android Gradle Plugin: 8.13.2
- Gradle: 8.13 (pinned in GitHub Actions)
- JDK: 17
- Model: RealESRGAN x2plus, exported to LiteRT during CI
- Model parity is checked against PyTorch before APK compilation.
- APK artifact: GTVisual-AI-Upscaler-debug

The app currently provides on-device 2x image upscaling. It does not intercept or replace frames rendered by other apps or games.
