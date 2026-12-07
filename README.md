# Rust Photo Viewer — Phase 1 (GPU Optical Pipeline & Pluggable Decoders)

## Run (Windows / Linux / macOS)
```powershell
cargo run --release
```
Always use `--release` so SIMD (`zune-jpeg`, `fast_image_resize`), LTO, and Rayon run at full speed.

## What's New in Phase 1
- **Pluggable Decoder Architecture (`src/decoders/`):** Each format lives in its own `MediaDecoder` plugin (`jpeg.rs`, `jxl.rs`, `video.rs`, `standard.rs`) registered in `DecoderRegistry` by priority.
  - To add a new format later (e.g., Canon `.CR3`, `AVIF`, `HEIC`, `turbojpeg`), create a new file in `src/decoders/`, implement `MediaDecoder`, and register it in `DecoderRegistry::with_defaults()`.
- **3-Pass GPU Optical Pipeline (`src/gpu_pipeline.rs`, `src/shaders/`):**
  1. `lanczos.wgsl` (`fs_lanczos_h`): Hardware sRGB -> linear light + zero-cost EXIF orientation (`1..=8`) + horizontal Lanczos3 into `Rgba16Float`.
  2. `lanczos.wgsl` (`fs_lanczos_v`): Vertical Lanczos3 in linear light into a viewport-sized `Rgba16Float` target (cached when view/image is static).
  3. `cas.wgsl` (`fs_cas`): 1:1 physical-pixel AMD FidelityFX Contrast Adaptive Sharpening directly onto the swapchain.
- **HiDPI 1:1 Physical-Pixel Rendering:** Uses `ctx.pixels_per_point()` so Windows 125%–200% scaling never blurs photos.
- **0 ms VRAM-Backed Zoom & Pan (`src/zoom_engine.rs`):** Full-res textures live in an in-session 1.5 GB VRAM LRU cache (resets on restart, zero disk persistence).
- **Thread-Isolated Session Cache & Virtualized Grid:** Isolated Rayon pools for viewer vs. thumbnails, `Condvar` signaling with clean `Drop` shutdown, $O(1)$ thumbnail index map, and `ScrollArea::show_rows` virtualized browser grid.

## Viewer Controls
- **Left Click:** Instant 100% (1:1 physical pixels) anchored at cursor
- **Right Click / `0`:** Instant Fit to Screen
- **`1` / `+` / `-` / Wheel (while zoomed) / `Ctrl + Wheel`:** Smooth zoom up to 800% (switches to crisp pixel grid at >= 400%)
- **Drag / Arrow Keys (while zoomed):** Instant 120 FPS panning
- **`[` / `]`:** Live FidelityFX CAS sharpness down/up (also adjustable via slider in the `ℹ` panel)
- **`I`:** Toggle info & sharpness overlay
- **`Esc`:** Zoom out if zoomed, or return to browser
