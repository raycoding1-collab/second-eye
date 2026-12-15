# Step 1: Environment, Blender 4.5.18 LTS Verification & Cycles Benchmark

## Installed Software & Hardware
- **Blender**: `4.5.18 LTS` (Linux x64 official release, `/home/antigravity/tools/blender`)
- **Bundled Python / NumPy**: `3.11.15` / `1.26.4` (system Python also has `Pillow 13.0.0`)
- **CPU**: Intel(R) Xeon(R) CPU @ 2.30GHz — **2 cores** (1 thread/core, AVX2, FMA)
- **GPU**: None (Cycles CPU rendering)
- **RAM / Disk**: 7.8 GiB RAM (+ 8.0 GiB swap), ~85 GB free disk

## Verified Capabilities (Blender 4.5.18 LTS)
- **Color Management**: `AgX` (`AgX - Medium High Contrast`) verified.
- **Denoising**: Built-in `OPENIMAGEDENOISE` (`RGB_ALBEDO_NORMAL`, `ACCURATE` prefilter) verified.
- **MNEE Shadow Caustics**: Proved working on an anatomically scaled eye (`24 mm` eyeball, `11.7 mm` cornea, `R = 7.8 mm`, `2.64 mm` bulge, `IOR = 1.376`, iris `3.0 mm` behind apex). A raking right-side key light physically focuses through the cornea into a bright caustic crescent on the opposite (left) side of the iris with **zero emission** (mean blue channel 54.8 on caustic crescent vs 28.9 on key side).

## Benchmark Timings (Uncontested 2-core CPU)
| Render | Resolution | MP | Max Samples | Adaptive Threshold | Time | Time / MP |
|---|---|---:|---:|---:|---:|---:|
| `mnee_open_dome_480x270_s64.png` | 480×270 | 0.130 | 64 | 0.025 | **36.44 s** | 281.2 s/MP |
| `mnee_closed_manifold_480x270_s64.png` | 480×270 | 0.130 | 64 | 0.025 | **39.55 s** | 305.2 s/MP |

## 4K Still (`3840×2160` = `8.294 MP`) Render Time Estimate
- Proxy eye @ 4K (`64` max samples, `0.025` threshold): ~39 min.
- **Full final scene @ 4K** (dense displaced iris, layered fibres, SSS skin/sclera, tear meniscus, tapered lashes, restrained halation):
  - Adaptive `256–320` max samples (`threshold 0.015`): **~1.9 – 2.5 hours**
  - High-sample `512` max samples (`threshold 0.010`): **~3.2 – 3.5 hours**
- Workflow strategy: use fast low-res framing tests (`480×270` / `640×360`) and native-4K-pixel cropped region tests (`512×512` crops of iris, limbus, tear line, skin) for rapid iteration without ever simplifying geometry, refraction, or lighting.
