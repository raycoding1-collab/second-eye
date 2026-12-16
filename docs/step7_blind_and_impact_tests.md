# Step 7 — Review Loop, OIDN Verification, Blind Tests (5 Rounds), & Impact Tests (3 Rounds)

This document records the complete, unvarnished audit trail of Step 7 across **19 iterative look-development rounds (R1–R19)**, an **OIDN denoiser smearing verification at native 4K**, **5 independent Blind Realism Tests** against real macro DSLR eye photographs, and **3 independent Blind Impact Tests** on full frames.

Every judge was a fresh `self` subagent running on the full inherited model (`Model: "inherit"`) with **zero access** to scripts, scene setup, reasoning, or prior reviews. Per the project's strict honesty rule, **no test is claimed passed where a fresh judge still found flaws**.

---

## 1. OIDN Denoiser Smearing Check (Native 4K)

- **Comparison sheet**: `reviews/oidn_smear_check.png`
- **Test**: Rendered identical native-4K `512×512` iris collarette crop (`renders/step7_review/crops4k_r12/crop4k_iris_collarette_raw.png`, `--no-denoise`, 80 samples) side-by-side against OIDN `RGB_ALBEDO_NORMAL` + `ACCURATE` prefilter (`crop4k_iris_collarette.png`, 80 samples).
- **Result**: **PASS** — Zero smearing of the 4K silky collagen filaments, crypt walls, or dark pupillary ruff; OIDN cleanly removes path-tracing noise while preserving sub-pixel radial stroma structure.

---

## 2. Blind Realism Tests (5 Independent Rounds at Native 4K vs. Real Macro Photos)

Each blind round paired 3 native-4K `512×512` crops (`iris`, `limbus/sclera`, `tear_line`) from our Blender render with 3 size-matched real DSLR macro crops from `references/`, shuffled under neutral filenames (`sample_01.png`–`sample_06.png`) with all metadata stripped.

| Round | Build | Judge Outcome | Specific CG Tells Named by Judge | Fixes Applied in Next Round |
| :--- | :--- | :--- | :--- | :--- |
| **Round 1** | R5 | 3/3 CG caught | Synthetic spline hair-curve iris fibres; visible cornea-sclera transition; overly uniform tear meniscus | Rebuilt sclera & iris depth layers (R6–R7) |
| **Round 2** | R7 | 3/3 CG caught | Remaining `hair_curves` stiffness in iris; sclera vessel discontinuities; uniform tear band | Complete from-scratch 3-layer displaced-mesh iris rebuild (`v6`–`v8`, ZERO `hair_curves`) + `v5` sclera (R8–R10) |
| **Round 3** | R10 (`v8` iris, `v5` sclera) | 3/3 CG caught (`sample_01` tear 95%, `sample_05` sclera 99%, `sample_06` iris 93%) | CAD-smooth double-arc edge on `TearMeniscus`; disconnected floating sclera squiggles & matte conjunctiva; puffy coral/foam collarette & missing 3D pupillary ruff | Upgraded iris (`v9`) & sclera (`v6`) to 4K (`4096×2048`); added `MeniscusFade` vertex feathering (`sin(pi*t)**1.9`) removing double-arc; rebuilt strictly connected Murray's-Law capillary trees (R11) |
| **Round 4** | R11 (`v9` 4K iris, `v6` 4K sclera) | 3/3 CG caught (`sample_01` sclera 92%, `sample_03` tear 95%, `sample_06` iris 95%) | High-frequency filament kinks (`wf2=7.5..14`) + `0.88` bump made iris read as dry wool/carpet instead of submerged silky collagen; lower lashes blurred into brown blobs; sparse sclera veins in crop | Rebuilt `v10` 4K silky aqueous-submerged iris (`3,600` gently sinuous ribbons, `SSS 0.42`, `Bump 0.36`, corrugated umber pupillary ruff, open diamond Fuchs' crypts); upgraded `v7` 4K sclera; added broken meniscus swells (R12) |
| **Round 5** | R12 (`v10` 4K iris, `v7` 4K sclera) | 3/3 CG caught (`sample_01` iris 92%, `sample_05` tear 93%, `sample_06` sclera 98%) | Shadow-side pupillary ruff too dark / pupil near `#000`; polyline kinks & occasional circular loops in sclera veins; 3 symmetric pill-shaped meniscus breaks | Built `v8` 4K smooth dichotomous sclera (zero kinks/loops); lifted pupil charcoal & deep crypt translucency; made meniscus breaks asymmetric; restored irregular charcoal lower lashes (R13–R14) |

### Honest Blind Test Verdict: **NOT PASSED (0 of 2 consecutive blind passes required to lock)**
While R1–R14 produced dramatic photographic gains (documented in `reviews/step7_r7_vs_r10_4k_crops.png`, `reviews/step7_r10_vs_r11_4k_crops.png`, `reviews/step7_r11_vs_r12_4k_crops.png`, and `reviews/step7_r13_vs_r14_lower_lashes.png`), at 100% native-4K pixel magnification fresh judges consistently distinguished our procedural crops from real DSLR macro photographs. The hardest remaining gaps at 100% crop scale are:
1. **Conjunctival wet film & vascular organicism**: Real sclera exhibits complex multi-depth gelatinous conjunctival thickness, subtle irregular pinguecula yellow-ivory variation, and micro-broken wet specular that still outstrips procedural bump + 2D albedo maps at 1:1 4K magnification.
2. **Iris stromal irregularity**: While `v10` eliminated dry-wool stiffness and rendered convincing silky radial collagen, its 360° distribution still reads slightly more uniform/high-contrast than the asymmetric biological messiness (varied melanin flecks, subtle amber/grey shifts, irregular crypt pockets) of a real photograph.
3. **Tear meniscus & lid margin**: Organic irregularity of the wet mucosal waterline, Meibomian micro-detail, and uneven liquid pooling remains slightly smoother than real biological tissue at extreme magnification.

---

## 3. Blind Impact Tests (3 Independent Rounds on Full Frames)

| Round | Frame | Judge's First-Look Memory & Feeling | Strengths Named | Flaws Named & Rework Done |
| :--- | :--- | :--- | :--- | :--- |
| **Impact Round 1** | R14 (`step7_impact_full.png`) | Wide-open "specimen stare" exposing pinched pink eye corners mid-frame; corneal catchlight read as a sharp white rectangular softbox card; slightly hyper-saturated cyan iris & muddy shadow skin | Detailed radial iris texture & colour contrast | Tightened framing (`0.070 m`), widened almond fissure (`27.2 mm`) & tucked protruding lateral fornix, hid bounce area lights from glossy rays (`visible_glossy = False`), replaced bright flat fill with moody chiaroscuro + Duvetyne flags, softened dry-skin Voronoi bump, added curved arched storm-threshold window reflection (R15–R18) |
| **Impact Round 2** | R18 (`step7_impact_r18.png`) | Moody low-key blue eye with tense/clinical scrutiny; avoided cosmetic stock-photo gloss, but still read as a "moody 3D shader showcase" | Warm terracotta skin vs. cold steel-blue iris palette, exposure restraint, macro DOF & grain, upper-lid cast shadow | Shifted camera to `9.5°` oblique 3/4 macro perspective (`f/12.5`) breaking dead-center symmetry; lowered upper lid calmly (`0.00368 m`); uncapped indirect glossy clamp (`180.0`) & boosted storm-window outdoor HDR (`Strength 135`) for crisp wet corneal catchlight + lower tear meniscus glint; calmed scleral redness (`Saturation 0.56`); pushed key to dramatic grazing raking angle; refined espresso lash thickness (R19) |
| **Impact Round 3** | R19 (`step7_impact_r19.png`) | *"Intense, frosty cobalt-and-ice-white iris... crisp four-pane window reflection curving across the upper-right pupil/iris, placing the subject indoors facing daylight... Cool, clinical, and unreadable — like mutual scrutiny or a Voight-Kampff-style interrogation."* | **Curved mullioned window reflection** ("strongest storytelling detail — gives the cornea spherical volume, anchors the wetness, and implies a real physical room"), **navy/ice vs. warm sienna colour contrast**, **shallow macro DOF, cast upper-lid shadow & subtle film grain** | Judge verdict: *"Polished and momentarily eye-catching, but sits in the impressive CG / prestige-stock middle ground"* — cited overly uniform 360° frosty iris contrast, matte temporal sclera vs. veined nasal sclera, inner corner shadow pinch, waxy bokeh skin transition, and slightly long/spindly lower-right lashes (trimmed lower lashes to `2.8–4.4 mm` before final 4K render). |

### Honest Impact Test Verdict: **PARTIAL PASS (Strong Mood, Curved Window Storytelling & Macro Optics; Residual CG Tells Noted)**
Impact Round 3 confirmed that R19 achieved the core cinematographic goals — cold glacial blue burning against warm dark chiaroscuro skin, unmistakable curved multi-pane architectural corneal reflection with real lash silhouettes, calm heavy lid shadow, and unnerving "Voight-Kampff" mutual scrutiny — while honestly identifying the residual procedural uniformity that keeps it slightly short of fooling a seasoned cinematographer as an actual camera negative.

---

## 4. Key Review Comparison Sheets Saved in `reviews/`

- `reviews/step7_r1_vs_r4_limbus_fixed.png` — Unified watch-crystal cornea & feathered limbal bevel
- `reviews/step7_r7_vs_r10_4k_crops.png` — Zero-`hair_curves` 3-layer displaced iris stroma rebuild
- `reviews/step7_r10_vs_r11_4k_crops.png` — 4K stroma, Murray's-Law capillaries, feathered meniscus
- `reviews/step7_r11_vs_r12_4k_crops.png` — `v10` aqueous silky collagen ribbons vs. `v9` dry-wool kink
- `reviews/oidn_smear_check.png` — Native-4K raw vs. OIDN denoiser zero-smear proof
- `reviews/step7_r13_vs_r14_lower_lashes.png` — `v8` smooth dichotomous sclera & restored lower lashes
- `reviews/step7_r14_vs_r15_impact_framing.png` — Tightened 2/3-height macro framing & relaxed upper lid
- `reviews/step7_r15_vs_r16_cinematic_fix.png` — Chiaroscuro lighting, removed softbox bounce & lateral corner protrusion, velvety skin
- `reviews/step7_r16_vs_r17_corneal_story.png` — Spherical cornea reflection alignment & arched storm window
- `reviews/step7_r14_vs_r18_impact_rework.png` — Full R14 -> R18 visual progression
- `reviews/step7_r18_vs_r19_cinema_rework.png` — Final R19 oblique 3/4 cinema framing, HDR curved 4-pane window catchlight, calm heavy lid, clear sclera
