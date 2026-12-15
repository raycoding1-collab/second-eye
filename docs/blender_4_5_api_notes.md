# Blender 4.5.18 LTS Verified API & Cycles Notes

Verified against installed binary `/home/antigravity/tools/blender` (`Blender 4.5.18 LTS`, Python `3.11.15`, NumPy `1.26.4`) and official Blender 4.5 manual.

## Hardware Environment
- CPU: Intel(R) Xeon(R) CPU @ 2.30GHz, 2 cores (AVX2, FMA)
- RAM: 7.8 GiB (+ 8.0 GiB swap)
- GPU: None (Cycles CPU rendering only)
- Disk: ~85 GB free

## Cycles Properties (Verified in 4.5.18)
- `scene.render.engine = 'CYCLES'`
- `scene.cycles.device = 'CPU'`
- Adaptive sampling: `use_adaptive_sampling = True`, `adaptive_threshold`, `adaptive_min_samples`
- Denoising: `use_denoising = True`, `denoiser = 'OPENIMAGEDENOISE'`, `denoising_input_passes = 'RGB_ALBEDO_NORMAL'`, `denoising_prefilter = 'ACCURATE'`
- Path guiding (CPU): `use_guiding = True`, `guiding_distribution_type = 'PARALLAX_AWARE_VMM'`
- Caustics: `caustics_reflective = True`, `caustics_refractive = True`

## Shadow Caustics (MNEE) API & Constraints
- Caster object: `obj.cycles.is_caustics_caster = True` (NOT `obj.is_caustics_caster`)
- Receiver object: `obj.cycles.is_caustics_receiver = True` (NOT `obj.is_caustics_receiver`)
- Light: `light.cycles.is_caustics_light = True` (NOT `light.is_caustics_light`)
- Mandatory constraints from Blender 4.5 manual:
  1. Caustic caster (cornea) MUST have smooth normals and true smooth geometry (bump/normal maps ignored by MNEE).
  2. Single refractive BSDF in the cornea material (multiple refractive BSDFs break MNEE).
  3. Do NOT use `Ambient Occlusion` or `Bevel` shader nodes on caustic caster/receiver objects (invalid under MNEE). Use geometric attributes/baked crevice depth instead.
  4. Volumetric materials are not considered in MNEE caustics.
  5. Up to 6 caustic caster surfaces per ray.

## Material & Displacement API (4.5)
- `mat.displacement_method = 'DISPLACEMENT'` (or `'BOTH'`, `'BUMP'`) — property is on `Material`, not `Material.cycles`.
- Principled BSDF v2 socket names verified:
  - `Base Color`, `Metallic`, `Roughness`, `IOR`, `Alpha`, `Normal`, `Diffuse Roughness`
  - `Subsurface Weight`, `Subsurface Radius`, `Subsurface Scale`, `Subsurface IOR`, `Subsurface Anisotropy`
  - `Specular IOR Level`, `Specular Tint`, `Anisotropic`, `Anisotropic Rotation`, `Tangent`
  - `Transmission Weight`
  - `Coat Weight`, `Coat Roughness`, `Coat IOR`, `Coat Tint`, `Coat Normal`
  - `Sheen Weight`, `Sheen Roughness`, `Sheen Tint`
  - `Thin Film Thickness`, `Thin Film IOR`
  - `Emission Color`, `Emission Strength` (FORBIDDEN on iris)
- `bsdf.subsurface_method`: default `'RANDOM_WALK'`; enums `['BURLEY', 'RANDOM_WALK', 'RANDOM_WALK_SKIN']` (use `'RANDOM_WALK_SKIN'` on closed skin meshes; always close SSS meshes for Random Walk).

## Color Management
- `scene.view_settings.view_transform = 'AgX'`
- Looks verified during benchmark run.

## Compositor Changes in 4.5
- `CompositorNodeGlare`: `glare_type` in `['BLOOM', 'GHOSTS', 'STREAKS', 'FOG_GLOW', 'SIMPLE_STAR']`; `Threshold`, `Smoothness`, `Clamp`, `Maximum`, `Strength`, `Saturation`, `Tint`, `Size` are now node **inputs** (sockets), not just properties.
- `CompositorNodeLensdist`: `Distortion`, `Dispersion`, `Jitter`, `Fit` are node **inputs** (sockets); `distortion_type` in `['RADIAL', 'HORIZONTAL']`.

## Verified Shader Node Sockets (4.5.18)
- `ShaderNodeTexNoise`: `['Vector', 'W', 'Scale', 'Detail', 'Roughness', 'Lacunarity', 'Offset', 'Gain', 'Distortion']`
- `ShaderNodeTexVoronoi`: `['Vector', 'W', 'Scale', 'Detail', 'Roughness', 'Lacunarity', 'Smoothness', 'Exponent', 'Randomness']`
- `ShaderNodeTexWave`: `['Vector', 'Scale', 'Distortion', 'Detail', 'Detail Scale', 'Detail Roughness', 'Phase Offset']`
- `ShaderNodeDisplacement`: `['Height', 'Midlevel', 'Scale', 'Normal']`
- `ShaderNodeBump`: `['Strength', 'Distance', 'Filter Width', 'Height', 'Normal']`
- `ShaderNodeBsdfGlass`: `['Color', 'Roughness', 'IOR', 'Normal', 'Weight']`
- `ShaderNodeSubsurfaceScattering`: `['Color', 'Scale', 'Radius', 'IOR', 'Roughness', 'Anisotropy', 'Normal', 'Weight']`
- `ShaderNodeBsdfHairPrincipled`: `model` in `['CHIANG', 'HUANG']` (use `'HUANG'` for macro close-up eyelashes/vellus hair; note `'Radial Roughness'` only exists under `'CHIANG'`, while `'HUANG'` uses `'Roughness'` + `'Aspect Ratio'`), `parametrization` in `['ABSORPTION', 'MELANIN', 'COLOR']`.
- `bpy.data.hair_curves`: native Cycles curves with `add_curves`, `points` (`.position`), `attributes` (e.g. `'radius'` attribute for true physical lash tapering).

## Verified Macro-Scale & Geometry Gotchas
- **Camera `clip_start`**: Default is `0.1 m` (100 mm), which clips a 100 mm macro camera at 86.7 mm working distance! Always set `cam_data.clip_start = 0.001` (1 mm) and `cam_data.clip_end = 10.0`.
- **Camera orientation along `-Z`**: `Vector.to_track_quat('-Z', 'Y')` rolls ~90° when looking near world `-Z` (because Blender's reference up vector is world `+Z`). Always construct an explicit orthonormal matrix with `world_up = (0, 1, 0)` (`orient_toward` in `render_utils.py`).
- **Open-shell normals**: Never rely on `bmesh.ops.recalc_face_normals` for open spherical shells (cornea dome, sclera opening) — explicitly orient face normals outward via dot product against `(face_center - sphere_center)`.


