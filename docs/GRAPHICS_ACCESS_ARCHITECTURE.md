# GT Visual Graphics Access Architecture

## Objective
Improve perceived game-image quality and motion on the Infinix GT 50 Pro without changing gameplay, game files, memory, network traffic, or anti-cheat behavior.

## Hardware target
- MediaTek Dimensity 8400 Ultimate
- Mali-G720 MC7 GPU
- 12 GB RAM target configuration
- 1208 x 2644, up to 144 Hz display
- Android 16 / XOS 16 target reported by device owner
- Infinix advertises MFRC frame interpolation; availability is game- and firmware-dependent.

## Access tiers

### Tier 0 — ordinary application APIs (default)
- Read device display metrics and supported display modes.
- Read app/package identity only where Android exposes it.
- Provide user-guided settings links and diagnostics.
- Run local LiteRT inference on images explicitly supplied to GT Visual.
- No special permission required for the basic engine.

### Tier 1 — explicit user-approved capture experiments (optional)
- Android MediaProjection may capture a user-approved display or app stream.
- Requires a visible user consent flow and a foreground service with the mediaProjection service type.
- Treat capture as a diagnostic/benchmark input only in this phase.
- Capture does not provide a supported path to replace the game's live display frames.
- Respect secure-window/DRM capture restrictions and stop immediately when projection is revoked.
- Never capture in the background without a clear active session indicator.

### Tier 2 — OEM-supported game/display integrations
- Investigate documented Infinix/XOS and MediaTek interfaces for MFRC, game mode, refresh-rate policy, and thermal/performance controls.
- Use only documented, user-facing or vendor-authorized interfaces.
- Do not assume private system service names or undocumented vendor properties are stable APIs.

### Explicitly out of scope
- Injecting code into Roblox, PUBG Mobile, Fortnite, or other protected game processes.
- Reading or writing game memory, modifying game assets, altering gameplay, or bypassing anti-cheat.
- Root/bootloader modifications as a prerequisite for the baseline product.
- Claiming that an overlay, screenshot processor, or MediaProjection stream is equivalent to a compositor-level real-time upscaler.

## Proposed engine layers
1. Device capability probe: Android version, GPU renderer, display modes, thermal status where public APIs permit.
2. Local image inference: validated RealESRGAN x2plus LiteRT model.
3. Optional capture benchmark: measure capture dimensions, frame delivery rate, inference time, dropped frames, and thermal impact.
4. OEM integration adapter: feature-detect documented vendor capabilities and degrade gracefully.
5. Game profiles: user-selectable presets that adjust only supported display/device settings; never modify game internals.

## Go/no-go criteria for live game enhancement
A live enhancement route is considered viable only if an OEM/Android-supported API provides both:
- a low-latency frame source for the target game; and
- a supported way to present enhanced frames without breaking protected content, display timing, touch latency, or anti-cheat requirements.

MediaProjection alone does not satisfy the second requirement. If no supported route exists, GT Visual must report that limitation rather than promise global upscaling.

## Safety and privacy
- Request permissions just in time, with a plain explanation.
- Keep capture off by default.
- Do not request Accessibility, notification access, device-admin, VPN, or broad storage permissions unless a specific implemented feature needs them.
- No permission should be described as granting universal graphics access.
- Provide an obvious stop control for any capture or benchmark session.
