# Second Eye

Photoreal, cinematic 4K macro photograph of a single human eye built and rendered entirely headlessly in **Blender 4.5.18 LTS (Cycles)** via modular Python scripts.

## Repository Structure

- `scripts/` — Modular Python builders (constants, iris, cornea, sclera, tear meniscus, lids, lashes, skin, lighting, assembly, benchmarking, image utilities)
- `docs/` — Verified Blender 4.5.18 API notes, reference observations, sources & licenses log
- `references/` — User-provided real macro eye reference photos
- `renders/` — Staged test renders, isolated component renders, concept renders, final 4K render
- `reviews/` — 100% crops, before/after comparison sheets, blind-test and impact-test records
- `assets/` — Any CC0 external assets (if used, logged in `docs/sources_and_licenses.md`)

## Anatomical Real-World Scale (`scripts/constants.py`)
- Eyeball diameter: `24.0 mm` (`R = 12.0 mm`)
- Cornea: `11.7 mm` limbus width, `7.8 mm` radius of curvature, `2.64 mm` bulge, `IOR 1.376`
- Iris: `3.0 mm` behind corneal apex, seen through real refractive cornea with Cycles MNEE shadow caustics (zero emission)
- Camera: `100 mm` macro on `36 mm` full-frame sensor, `AgX` view transform
