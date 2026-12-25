# GT Visual
Native Kotlin + Jetpack Compose Android starter for the Infinix GT 50 Pro target.

## Current state
The app imports and previews an image. It does **not** upscale yet. RealESRGAN x2plus must be converted, numerically validated, then integrated with LiteRT. Tensor layout, dtype, output range and operator support must be inspected rather than guessed.

## Build
Open this repository in an Android build environment or use the Android workflow. Minimum Android API: 24. JDK 17.

## Model conversion
Use the companion Colab notebook from the starter ZIP previously supplied in chat. The LiteRT Torch conversion path is experimental; conversion and accuracy are not guaranteed. Do not package an unvalidated model.

## Game compatibility
An ordinary Android app cannot globally replace frames rendered by protected games. This project starts with a local image inference test harness; game integration must use supported capture/render APIs and may not be available for competitive titles.
