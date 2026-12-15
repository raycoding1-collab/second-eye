# Second Eye

Photoreal, cinematic 4K macro photograph of a single human eye built and rendered entirely headlessly in **Blender 4.5.18 LTS (Cycles)** via modular Python scripts.

## Repository Structure

- `scripts/` — Modular deterministic Python builders (`MASTER_SEED = 20261215`):
  - `constants.py` — Exact real-world SI anatomical dimensions (`24 mm` eyeball, `11.7 mm` cornea, `R = 7.8 mm`, `2.64 mm` bulge, `IOR 1.376`, iris `3.0 mm` behind apex, `100 mm` macro full-frame camera)
  - `build_iris.py` — 4-layer 3D glacier-ice iris (posterior pigment abyss + choroid baffle, crenulated pupillary ruff, displaced Fuchs' crypt & furrow stroma, ~1,870+ crypt-deflected 3D branching collagen fibre curves with translucent glacial-blue shadow transmission, zero emission)
  - `build_cornea.py` — Unified C2-smooth `CorneaTearShell` spanning the refractive cornea, corneoscleral sulcus fillet, and sclera tear film (`IOR 1.376`, Cycles MNEE caustics caster)
  - `build_sclera.py` — Anatomically feathered 24 mm sclera with pure-NumPy multi-depth branching capillaries (deep blurred episcleral + sharp superficial conjunctival), warm corner flush, cool limbal tint, and SSS
  - `build_lids_and_skin.py` — Thickened 1.8 mm eyelid margin waterlines, relaxed upper lid drape, concave liquid tear meniscus, wet medial caruncle & sealed temporal fornix, `RANDOM_WALK_SKIN` macro skin (micro-rhomboid lines, pores, broken-up oily sebum highlights)
  - `build_lashes.py` — 2–3 staggered irregular rows of tapered, curved, clumped, crossed eyelashes (`HUANG` Principled Hair BSDF) + ~1,100 translucent skin vellus hairs
  - `build_lighting_concepts.py` — Three distinct non-stock lighting & corneal-reflection concepts (`concept_a_threshold`, `concept_b_inverted_crown`, `concept_c_north_aperture`) with physical negative-fill cutter flags
  - `assemble_eye.py` — Master scene assembler supporting clay form renders, native-4K border crops, and `.blend` archiving
  - `render_4k_crops.py` — Native `3840×2160` 100%-pixel border crop renderer for Step 7 inspection & OIDN verification
  - `run_blind_prep_4k.py` — Neutral, metadata-free shuffled Blind Test batch generator
  - `render_final_4k_tiled.py` — Crash-resilient 4-strip EXR 4K renderer with unified full-frame AgX + restrained optical halation + vectorized post-denoise fine film grain (`apply_final_grain.py`)
- `docs/` — Verified Blender 4.5.18 API notes, benchmark report, Step 2 macro eye reference study, Step 4 concept selection, Step 6 form review, Step 7 blind/impact test logs, sources & licenses log
- `references/` — Real macro human eye photographs (strictly for Step 2 visual study and Step 7 blind-test real-photo controls — never used as Blender textures)
- `renders/` — Staged component, concept, assembly, native-4K crop, and final 4K renders
- `reviews/` — Before/after comparisons, 100% inspection crops, OIDN check, and blind-test records
