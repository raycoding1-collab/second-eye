"""Modular builder for a multi-layered, physically displaced 3D spongy human iris ('glacier ice lit from below') — v6.

Feature-film VFX architecture (ZERO 3D hair-groom spline curves floating on top of a disc!):
  - Synthesizes deterministic 2048x1024 polar anatomical stroma maps in pure NumPy (cached in assets/generated_maps/):
      * 2,800+ softly fused, branching, serpentine wavy collagenous trabeculae bundles (NOT sharp needle lines!)
      * Multi-scale spongy porous stromal webbing & organic raised jagged collarette shelf
      * Deeply carved & partially perforated diamond/teardrop Fuchs' crypts (revealing dark recessed layer 0.5 mm below!)
      * Irregular organic scalloped dark-umber pupillary ruff + radial sphincter folds running all the way to the pupil rim
  - Three true physical 3D Z-layers (ZERO emission shader anywhere; 100% physical MNEE corneal caustic illumination):
      0. IrisBackPlate & PupilCavity -- deep recessed velvet-charcoal pupil chamber + choroid light baffle behind sclera
      1. IrisStromaDeep              -- deep abyssal sapphire-indigo crypt floor 0.50 mm behind anterior stroma
      2. IrisStromaAnterior          -- ultra-high-res (720x240 = 172,800 verts) 3D displaced spongy collagen stroma
                                        with perforated Fuchs' crypt cutouts casting real depth shadows down to Layer 1!
"""
import math
import os
import bpy
import bmesh
import numpy as np

from constants import (
    IRIS_BASE_Z,
    IRIS_OUTER_RADIUS,
    IRIS_PUPIL_OFFSET_X,
    IRIS_PUPIL_OFFSET_Y,
    IRIS_PUPIL_RADIUS,
    MASTER_SEED,
)

TEX_DIR = "/home/antigravity/raycoding1-collab/second-eye/assets/generated_maps"


def _harmonics(phi, amps_phases):
    out = np.zeros_like(phi, dtype=np.float64)
    for freq, amp, phase in amps_phases:
        out += amp * np.sin(freq * phi + phase)
    return out


def pupil_radius_at(phi):
    """Organically irregular, subtly scalloped human pupil aperture (NEVER a mathematical circle!)."""
    return IRIS_PUPIL_RADIUS * (
        1.0
        + _harmonics(
            phi,
            [
                (1, 0.022, 0.4),
                (2, 0.026, 1.9),
                (3, 0.016, 0.7),
                (5, 0.011, 2.6),
                (9, 0.007, 1.1),
                (17, 0.0055, 3.2),
                (31, 0.0045, 0.8),
                (47, 0.0038, 2.1),
            ],
        )
    )


def collarette_t_at(phi):
    """Ragged, irregular, scalloped collarette crest in normalized radial space t in [0, 1]."""
    return np.clip(
        0.33
        + _harmonics(
            phi,
            [
                (1, 0.032, 0.9),
                (2, 0.026, 2.4),
                (3, 0.038, 0.2),
                (5, 0.025, 3.7),
                (7, 0.022, 1.5),
                (11, 0.018, 4.1),
                (17, 0.015, 0.6),
                (25, 0.011, 2.9),
            ],
        ),
        0.18,
        0.50,
    )


def iris_xy_from_polar(t, phi):
    """Map normalized (t, phi) -> anatomical (x, y) with slightly off-center pupil."""
    rp = pupil_radius_at(phi)
    w = (1.0 - t) ** 1.35
    cx = IRIS_PUPIL_OFFSET_X * w
    cy = IRIS_PUPIL_OFFSET_Y * w
    r_max = IRIS_OUTER_RADIUS + 0.00065  # 6.75 mm tucked cleanly behind sclera wall
    r = rp + t * (r_max - rp)
    return cx + r * np.cos(phi), cy + r * np.sin(phi)


def _generate_crypts(rng, n_major=16, n_minor=18, n_pupillary=8):
    """Elongated, irregular anatomical Fuchs' crypt crevasses clustered around the ragged collarette (NEVER scattered polka dots!)."""
    crypts = []
    # Primary elongated radial clefts hugging just outside the ragged collarette shelf
    for i in range(n_major):
        phi0 = (2.0 * math.pi * i / n_major) + rng.uniform(-0.18, 0.18)
        tc = float(collarette_t_at(np.array([phi0]))[0])
        t0 = float(np.clip(tc + rng.uniform(0.01, 0.18), 0.24, 0.58))
        dt = float(rng.uniform(0.065, 0.155))   # Long radial glacial crevasses
        dphi = float(rng.uniform(0.024, 0.056)) # Narrower angular clefts
        depth = float(rng.uniform(0.75, 1.0))
        skew = float(rng.uniform(-0.22, 0.22))
        crypts.append((phi0, t0, dphi, dt, depth, skew))
    # Delicate sunken pupillary pockets tucked just inside the collarette
    for i in range(n_pupillary):
        phi0 = (2.0 * math.pi * i / n_pupillary) + rng.uniform(-0.28, 0.28)
        tc = float(collarette_t_at(np.array([phi0]))[0])
        t0 = float(np.clip(tc * rng.uniform(0.48, 0.80), 0.10, 0.29))
        dt = float(rng.uniform(0.045, 0.095))
        dphi = float(rng.uniform(0.020, 0.044))
        depth = float(rng.uniform(0.55, 0.82))
        skew = float(rng.uniform(-0.18, 0.18))
        crypts.append((phi0, t0, dphi, dt, depth, skew))
    # Secondary narrow radial fissures radiating outward between thick collagen bundles
    for _ in range(n_minor):
        phi0 = float(rng.uniform(0.0, 2.0 * math.pi))
        t0 = float(rng.uniform(0.32, 0.66))
        dt = float(rng.uniform(0.055, 0.140))
        dphi = float(rng.uniform(0.012, 0.028))
        depth = float(rng.uniform(0.48, 0.78))
        skew = float(rng.uniform(-0.18, 0.18))
        crypts.append((phi0, t0, dphi, dt, depth, skew))
    return crypts


def evaluate_crypt_field(t, phi, crypts):
    """Evaluate sunken diamond/teardrop Fuchs' crypt depth in [0, 1] at (t, phi)."""
    field = np.zeros_like(t, dtype=np.float32)
    for phi0, t0, dphi, dt, depth, skew in crypts:
        ang_diff = np.arctan2(np.sin(phi - phi0), np.cos(phi - phi0))
        u = (ang_diff + skew * (t - t0)) / dphi
        v = (t - t0) / dt
        # Elongated glacial cleft shape (p ~= 1.30) matching real anatomical Fuchs' crypts
        dist = (np.abs(u) ** 1.30 + np.abs(v) ** 1.60) ** (1.0 / 1.45)
        c = np.clip(1.0 - dist, 0.0, 1.0)
        c = (c ** 1.15) * depth
        field = np.maximum(field, c.astype(np.float32))
    return field


def evaluate_crypt_deflection(t, phi, crypts):
    """Angular deflection flowing spongy collagen trabeculae organically AROUND Fuchs' crypt openings."""
    defl = np.zeros_like(t, dtype=np.float32)
    for phi0, t0, dphi, dt, depth, skew in crypts:
        ang_diff = np.arctan2(np.sin(phi - phi0), np.cos(phi - phi0))
        u = ang_diff / (dphi * 1.45)
        v = (t - t0) / (dt * 1.20)
        r2 = u * u + v * v
        env = np.exp(-1.50 * r2) * depth
        sign = np.tanh(u * 2.4)
        defl += (sign * dphi * 0.68 * env).astype(np.float32)
    return defl


def _box_blur_periodic_x(arr, radius=2, passes=2):
    out = arr.astype(np.float32, copy=True)
    k = 2 * radius + 1
    for _ in range(passes):
        acc = np.zeros_like(out)
        for dx in range(-radius, radius + 1):
            acc += np.roll(out, dx, axis=1)
        out = acc / k
        pad = np.pad(out, ((radius, radius), (0, 0)), mode="edge")
        acc_y = np.zeros_like(out)
        for dy in range(k):
            acc_y += pad[dy : dy + out.shape[0], :]
        out = acc_y / k
    return out


def _fbm_polar_fast(T, PHI, rng, octaves=5, base_ang_freq=18.0, base_rad_freq=5.0):
    total = np.zeros_like(T, dtype=np.float32)
    amp = 1.0
    norm = 0.0
    for oc in range(octaves):
        af = int(round(base_ang_freq * (1.82 ** oc)))
        rf = base_rad_freq * (1.82 ** oc)
        p1, p2, p3 = rng.uniform(0.0, 2.0 * math.pi, size=3)
        w = np.sin(af * PHI + rf * T + p1) * np.cos((af // 2 + 3) * PHI - rf * 0.72 * T + p2)
        w += 0.5 * np.sin((af + 7) * PHI + rf * 1.31 * T + p3)
        total += (amp * w).astype(np.float32)
        norm += amp * 1.5
        amp *= 0.55
    return total / norm


def _linear_to_srgb(x):
    x = np.clip(x, 0.0, 1.0)
    return np.where(x <= 0.0031308, 12.92 * x, 1.055 * (np.maximum(x, 1e-8) ** (1.0 / 2.4)) - 0.055)


def _save_numpy_png_via_blender(arr, filepath, is_gray=False, encode_srgb=False):
    h, w = arr.shape[:2]
    arr_clean = np.nan_to_num(arr, nan=0.0, posinf=1.0, neginf=0.0)
    if encode_srgb:
        arr_clean = _linear_to_srgb(arr_clean)
    if is_gray:
        g = np.flipud(np.clip(arr_clean, 0.0, 1.0)).astype(np.float32)
        rgba = np.stack([g, g, g, np.ones_like(g)], axis=-1)
    else:
        rgb = np.flipud(np.clip(arr_clean, 0.0, 1.0)).astype(np.float32)
        rgba = np.concatenate([rgb, np.ones((h, w, 1), dtype=np.float32)], axis=-1)
    # is_data=True ensures Blender writes exact raw [0..255] bytes without hidden double-gamma transforms!
    img = bpy.data.images.new(os.path.basename(filepath), width=w, height=h, alpha=False, is_data=True)
    img.pixels.foreach_set(rgba.ravel())
    img.filepath_raw = filepath
    img.file_format = "PNG"
    img.save()
    return img


def generate_iris_stroma_maps(crypts, seed=MASTER_SEED, force_regen=False):
    """Synthesize deterministic 4K (4096x2048, v10) aqueous-submerged silky glacier-ice iris stroma maps.

    Combines the best anatomical realism cues:
      - Smooth, long, gently sinuous silky collagen ribbons submerged in aqueous humor (ZERO dry crunchy wool/moss!)
      - Bold ragged zig-zag collarette ridge dividing pale-ice pupillary zone from intense glacial-blue ciliary zone
      - Open diamond-shaped Fuchs' crypts bridged by translucent silky filaments over deep crossed blue stroma
      - Visible 3D scalloped dark-umber pupillary ruff (pigment frill) framing a velvety non-clipped pupil
      - True glacier-ice palette: pale frost-ice near pupil -> intense glacial sapphire -> almost black at rim!
    """
    os.makedirs(TEX_DIR, exist_ok=True)
    h_path = os.path.join(TEX_DIR, "iris_stroma_height_4k_v10.png")
    c_path = os.path.join(TEX_DIR, "iris_stroma_albedo_4k_v10.png")
    a_path = os.path.join(TEX_DIR, "iris_stroma_alpha_4k_v10.png")

    if (not force_regen) and os.path.exists(h_path) and os.path.exists(c_path) and os.path.exists(a_path):
        img = bpy.data.images.load(h_path, check_existing=False)
        iw, ih = img.size[0], img.size[1]
        buf = np.empty(iw * ih * 4, dtype=np.float32)
        img.pixels.foreach_get(buf)
        h_arr = np.flipud(buf.reshape((ih, iw, 4))[:, :, 0]).copy()
        bpy.data.images.remove(img)
        return h_path, c_path, a_path, h_arr

    w, h = 4096, 2048
    rng = np.random.default_rng(seed + 110)

    phi_1d = np.linspace(0.0, 2.0 * math.pi, w, endpoint=False, dtype=np.float32)
    t_1d = np.linspace(0.0, 1.0, h, dtype=np.float32)
    T, PHI = np.meshgrid(t_1d, phi_1d, indexing="ij")

    tc = collarette_t_at(PHI).astype(np.float32)
    crypt_raw = evaluate_crypt_field(T, PHI, crypts)
    defl = evaluate_crypt_deflection(T, PHI, crypts)

    # 1. Gentle, fluid biological flow warping (smooth long aqueous waves — ZERO kinky high-frequency wool crinkle!)
    warp_macro = 0.028 * _fbm_polar_fast(T, PHI, rng, octaves=3, base_ang_freq=9.0, base_rad_freq=4.5)
    warp_med = 0.011 * _fbm_polar_fast(T, PHI, rng, octaves=3, base_ang_freq=21.0, base_rad_freq=9.0)
    phi_w = PHI - defl + warp_macro + warp_med

    # 2. Silky multi-scale radial collagen trabeculae substrate (gently undulating bundles, NOT fuzzy carpet!)
    clump_mask = np.clip(0.45 + 0.72 * _fbm_polar_fast(T, phi_w, rng, octaves=3, base_ang_freq=13.0, base_rad_freq=4.0), 0.0, 1.0) ** 1.15

    def _ridge(freq_p, freq_t, phase, power=1.5):
        s = np.sin(freq_p * phi_w + freq_t * T + phase)
        return (1.0 - np.abs(s)) ** power

    macro_ribs = (
        0.46 * _ridge(35.0, 2.5, 0.4, 1.35) * (0.30 + 0.70 * clump_mask)
        + 0.34 * _ridge(67.0, -4.5, 1.9, 1.45)
        + 0.20 * _ridge(119.0, 7.2, 3.1, 1.55)
    )
    fine_ribs = (
        0.55 * _ridge(181.0, -9.5, 0.7, 1.60)
        + 0.45 * _ridge(283.0, 14.0, 2.3, 1.65)
    )
    organic_var = np.clip(0.5 + 0.5 * _fbm_polar_fast(T, phi_w, rng, octaves=3, base_ang_freq=34.0, base_rad_freq=18.0), 0.0, 1.0)

    # 3. Rasterize 3,600 SMOOTH, LONG, GENTLY SINUOUS SILKY COLLAGEN RIBBONS at 4K!
    #    - ONLY gentle low-frequency anatomical wave (wf1 = 1.3..3.4) -> smooth, fluid, translucent ribbons (ZERO curly wool!)
    #    - Distinct zig-zag collarette crown strands bridging adjacent radial bundles cleanly (ZERO marshmallow coral blobs!)
    cord_field = np.zeros((h, w), dtype=np.float32)
    crisp_top = np.zeros((h, w), dtype=np.float32)
    bridge_field = np.zeros((h, w), dtype=np.float32)

    for k in range(3600):
        p0 = float(rng.uniform(0.0, 2.0 * math.pi))
        tc0 = float(collarette_t_at(np.array([p0]))[0])
        kind = rng.random()
        if kind < 0.34:
            # Long silky inner pupillary radial bundles flowing from pupillary ruff through the collarette
            ts0 = float(rng.uniform(0.022, 0.055))
            ts1 = float(min(0.72, tc0 + rng.uniform(0.06, 0.32)))
            drift = float(rng.uniform(-0.04, 0.04))
            rad_px = int(rng.choice([2, 2, 3, 3, 4]))
            amp_base = float(rng.uniform(0.24, 0.54))
        elif kind < 0.48:
            # Delicate zig-zag collarette crown strands curving smoothly along the collarette ridge
            ts0 = float(np.clip(tc0 + rng.uniform(-0.10, 0.01), 0.14, 0.42))
            ts1 = float(np.clip(ts0 + rng.uniform(0.08, 0.22), 0.24, 0.60))
            drift = float(rng.choice([-1.0, 1.0]) * rng.uniform(0.10, 0.28))
            rad_px = int(rng.choice([2, 2, 3, 3]))
            amp_base = float(rng.uniform(0.28, 0.58))
        else:
            # Long silky outer ciliary glacier-ice radial trabeculae flowing cleanly toward outer rim
            ts0 = float(max(0.08, tc0 + rng.uniform(-0.10, 0.08)))
            ts1 = float(rng.uniform(0.56, 0.90))
            drift = float(rng.uniform(-0.06, 0.06))
            rad_px = int(rng.choice([2, 2, 3, 4, 5]))
            amp_base = float(rng.uniform(0.20, 0.52))

        n_s = 200
        ts_v = np.linspace(ts0, ts1, n_s, dtype=np.float32)
        u_v = np.linspace(0.0, 1.0, n_s, dtype=np.float32)
        # Smooth, gentle biological undulation (like real silky submerged collagen fibres in sample_04/05!)
        wf1 = float(rng.uniform(1.3, 3.3))
        wa1 = float(rng.uniform(0.005, 0.015))
        wp1 = float(rng.uniform(0.0, 6.28))
        ps_v = p0 + drift * (ts_v - ts0) + wa1 * np.sin(wf1 * math.pi * u_v + wp1)

        # 78% flow gracefully around diamond Fuchs' crypts; 22% bridge cleanly across crypt openings!
        is_bridge = rng.random() < 0.22
        if not is_bridge:
            ps_v += evaluate_crypt_deflection(ts_v, ps_v, crypts)

        xs_px = np.round((ps_v % (2.0 * math.pi)) / (2.0 * math.pi) * w).astype(np.int32) % w
        ys_px = np.clip(np.round(ts_v * (h - 1)).astype(np.int32), 0, h - 1)
        taper_u = np.maximum(np.sin(u_v * math.pi), 0.0) ** 0.45
        amp_v = (amp_base * (0.20 + 0.80 * taper_u)).astype(np.float32)

        for dx in range(-rad_px, rad_px + 1):
            wt = (1.0 - abs(dx) / (rad_px + 1.0)) ** 1.25
            val = amp_v * wt
            ix = (xs_px + dx) % w
            np.add.at(cord_field, (ys_px, ix), val)
            np.maximum.at(crisp_top, (ys_px, ix), val)
            if is_bridge:
                np.maximum.at(bridge_field, (ys_px, ix), val)

    # Smooth silky ribbon anti-aliasing (eliminates pixel-crunch while preserving crisp overlapping bundles!)
    cord_soft = _box_blur_periodic_x(cord_field, radius=2, passes=1)
    crisp_soft = _box_blur_periodic_x(crisp_top, radius=1, passes=1)
    p98 = float(np.percentile(cord_soft, 98.5)) + 1e-5
    cord_norm = np.clip(cord_soft / p98, 0.0, 1.0)
    crisp_norm = np.clip(crisp_soft / (float(np.percentile(crisp_soft, 99.0)) + 1e-5), 0.0, 1.0)
    bridge_norm = np.clip(_box_blur_periodic_x(bridge_field, radius=1, passes=1) / (float(np.percentile(bridge_field, 99.2)) + 1e-5), 0.0, 1.0)

    # 4. Crisp, unmistakably open diamond-shaped Fuchs' crypts (bridged by silky translucent strands!)
    eroder = np.clip(0.55 + 0.65 * _fbm_polar_fast(T, phi_w, rng, octaves=3, base_ang_freq=25.0, base_rad_freq=14.0), 0.0, 1.25)
    crypt_eroded = np.clip(crypt_raw * (0.50 + 0.72 * eroder) - 0.25 * cord_norm - 0.68 * bridge_norm, 0.0, 1.0)
    inter_canyon = np.clip((0.36 - 0.55 * cord_norm - 0.45 * macro_ribs) / 0.36, 0.0, 1.0) * np.exp(-((T - 0.46) / 0.24) ** 2)
    crevasse = np.clip(np.maximum(crypt_eroded, 0.48 * inter_canyon), 0.0, 1.0)

    # 5. Clear, raised, ragged zig-zag collarette ridge dividing pupillary & ciliary zones!
    coll_var = np.clip(0.50 + 0.70 * _fbm_polar_fast(T, PHI, rng, octaves=3, base_ang_freq=13.0, base_rad_freq=5.0), 0.18, 1.30)
    coll_band = np.exp(-((T - tc) / 0.060) ** 2) * coll_var
    coll_ridge = coll_band * (0.38 + 0.62 * np.maximum(cord_norm, crisp_norm))

    sphincter_env = np.exp(-((T / np.maximum(tc, 0.20)) ** 1.6))
    sphincter_folds = sphincter_env * (0.45 * cord_norm + 0.35 * crisp_norm + 0.20 * macro_ribs)

    outer_taper = np.clip((0.92 - T) / 0.24, 0.0, 1.0)
    raw_fib = (
        0.42 * cord_norm
        + 0.28 * crisp_norm
        + 0.22 * macro_ribs
        + 0.10 * fine_ribs
        + 0.18 * sphincter_folds
    ) * (0.20 + 0.80 * outer_taper)
    f_lo, f_hi = float(np.percentile(raw_fib, 4.0)), float(np.percentile(raw_fib, 98.6))
    fib_height = np.clip((raw_fib - f_lo) / max(f_hi - f_lo, 1e-5), 0.0, 1.0)

    # 6. CLEAR 3D CORRUGATED/BEADED DARK-UMBER PUPILLARY RUFF (pigment frill) right at pupil edge (t = 0.004..0.042)!
    bead_wave = (
        0.50
        + 0.32 * np.sin(53.0 * PHI + 0.7 + 0.6 * np.sin(11.0 * PHI))
        + 0.18 * np.sin(107.0 * PHI + 2.3)
    )
    ruff_outer = 0.030 + 0.012 * bead_wave + 0.005 * organic_var
    ruff_mask = np.clip(1.0 - (T / np.maximum(ruff_outer, 0.012)), 0.0, 1.0) ** 1.10
    ruff_bump = np.exp(-(((T - 0.016) / 0.011) ** 2)) * (0.35 + 0.65 * bead_wave) * ruff_mask

    # Sculpted 3D height map (clear collarette plateau, deep diamond Fuchs' crypts, subtle concentric contraction furrows!)
    height_raw = 0.24 + 0.48 * fib_height + 0.26 * coll_ridge - 0.66 * (crevasse ** 0.90) + 0.24 * ruff_bump
    furrow_env = np.exp(-((T - 0.72) / 0.10) ** 2)
    furrow_brk = np.clip(0.18 + 0.82 * _fbm_polar_fast(T, PHI, rng, octaves=3, base_ang_freq=9.0, base_rad_freq=4.0), 0.0, 1.0) ** 1.4
    height_raw -= 0.075 * furrow_env * furrow_brk * (0.5 + 0.5 * np.sin(2.0 * math.pi * 4.2 * (T - 0.56) + 0.7 * np.sin(9.0 * PHI)))
    height_norm = np.clip(height_raw, 0.0, 1.0).astype(np.float32)

    # 7. Open perforated diamond Fuchs' crypts revealing deep crossed glacier-blue fibrils on IrisStromaDeep!
    perforation = np.clip((crypt_eroded - 0.36) / 0.26, 0.0, 1.0)
    alpha_map = np.clip(1.0 - 0.92 * (perforation ** 1.15), 0.05, 1.0).astype(np.float32)
    edge_solid = np.clip((0.08 - T) / 0.05, 0.0, 1.0) + np.clip((T - 0.76) / 0.08, 0.0, 1.0)
    alpha_map = np.clip(np.maximum(alpha_map, edge_solid), 0.0, 1.0)

    # 8. LUMINOUS SUBMERGED GLACIER-ICE LINEAR ALBEDO:
    #    Pale frosted ice near pupil & on braided collarette crest -> intense glacial sapphire -> deep cobalt crevasses -> almost black rim!
    ridge_hi = np.clip((0.60 * fib_height + 0.40 * crisp_norm - 0.22) / 0.74, 0.0, 1.0)
    ridge_peak = ridge_hi ** 1.45

    near_coll = np.exp(-((T - tc) / 0.11) ** 2) * (0.45 + 0.55 * coll_var)
    pupillary_zone = np.clip(1.0 - T / np.maximum(tc * 1.04, 0.20), 0.0, 1.0)
    limbal_dark = np.clip((T - 0.56) / 0.27, 0.0, 1.0) ** 1.40

    r_c = (
        0.010
        + 0.30 * ridge_peak
        + 0.22 * near_coll * (0.25 + 0.75 * ridge_hi)
        + 0.24 * pupillary_zone * (0.30 + 0.70 * ridge_hi)
    )
    g_c = (
        0.072
        + 0.50 * (ridge_hi ** 1.20)
        + 0.30 * near_coll * (0.28 + 0.72 * ridge_hi)
        + 0.38 * pupillary_zone * (0.32 + 0.68 * ridge_hi)
    )
    b_c = (
        0.240
        + 0.58 * (ridge_hi ** 1.02)
        + 0.32 * near_coll * (0.30 + 0.70 * ridge_hi)
        + 0.42 * pupillary_zone * (0.35 + 0.65 * ridge_hi)
    )

    # Whisper-subtle biological pale-frost/warm-champagne collagen highlight along select collarette ridges (organic authenticity!)
    knot = np.clip((organic_var - 0.58) / 0.42, 0.0, 1.0) * (ridge_hi ** 1.35) * near_coll
    r_c += 0.18 * knot
    g_c += 0.16 * knot
    b_c += 0.08 * knot

    # Deep dark sapphire crevasses & plunging almost-black outer limbal rim
    crev_att = np.clip(1.0 - 0.88 * (crevasse ** 0.90), 0.05, 1.0)
    rim_att = np.clip(1.0 - 0.992 * limbal_dark, 0.004, 1.0)
    att = crev_att * rim_att

    r_c = np.clip(r_c * att * (1.0 - 0.58 * crevasse), 0.001, 0.76)
    g_c = np.clip(g_c * att * (1.0 - 0.26 * crevasse), 0.003, 0.86)
    b_c = np.clip(b_c * att, 0.008, 0.95)

    # Subtle micro-shadow ring right where pale inner fibres terminate into the corrugated dark-umber pupillary ruff
    ruff_shadow = np.exp(-(((T - ruff_outer) / 0.013) ** 2)) * 0.45
    r_c *= (1.0 - ruff_shadow)
    g_c *= (1.0 - ruff_shadow)
    b_c *= (1.0 - ruff_shadow)

    # Clearly visible corrugated dark-mahogany/espresso pupillary ruff beads!
    bead_shade = 0.55 + 0.70 * bead_wave
    r_c = r_c * (1.0 - ruff_mask) + (0.068 * bead_shade) * ruff_mask
    g_c = g_c * (1.0 - ruff_mask) + (0.032 * bead_shade) * ruff_mask
    b_c = b_c * (1.0 - ruff_mask) + (0.016 * bead_shade) * ruff_mask

    rgb = np.stack([r_c, g_c, b_c], axis=-1).astype(np.float32)
    assert np.isfinite(height_norm).all() and np.isfinite(rgb).all() and np.isfinite(alpha_map).all(), "NaN in iris maps!"

    _save_numpy_png_via_blender(height_norm, h_path, is_gray=True, encode_srgb=False)
    _save_numpy_png_via_blender(rgb, c_path, is_gray=False, encode_srgb=True)
    _save_numpy_png_via_blender(alpha_map, a_path, is_gray=True, encode_srgb=False)
    return h_path, c_path, a_path, height_norm


def _create_pupil_chamber_and_backplate(collection):
    """Deep velvet-charcoal pupil chamber + recessed dark posterior pigment epithelium + light-tight choroid baffle."""
    u_seg = 256
    r_seg = 24
    bm = bmesh.new()

    phis = np.linspace(0.0, 2.0 * math.pi, u_seg, endpoint=False)
    rings = []
    for ir in range(r_seg + 1):
        t = ir / r_seg
        xs, ys = iris_xy_from_polar(np.full_like(phis, t), phis)
        z_val = IRIS_BASE_Z - 0.00095 - 0.00025 * t
        rings.append([bm.verts.new((float(x), float(y), float(z_val))) for x, y in zip(xs, ys)])

    for ir in range(r_seg):
        r0, r1 = rings[ir], rings[ir + 1]
        for iu in range(u_seg):
            jn = (iu + 1) % u_seg
            bm.faces.new((r0[iu], r0[jn], r1[jn], r1[iu]))

    # Light-tight dark choroid baffle wall strictly INSIDE sclera (z = -0.72 mm vs sclera z = -0.56 mm)
    outer_r = rings[-1]
    baffle_top = [bm.verts.new((v.co.x * 0.99, v.co.y * 0.99, -0.00072)) for v in outer_r]
    for iu in range(u_seg):
        jn = (iu + 1) % u_seg
        bm.faces.new((outer_r[iu], outer_r[jn], baffle_top[jn], baffle_top[iu]))

    # Deep dark pupil chamber descending 6.5 mm behind pupil
    cav_rings = [rings[0]]
    for k in range(1, 7):
        frac = k / 6.0
        rp = pupil_radius_at(phis) * (1.0 + 0.18 * frac)
        z_val = (IRIS_BASE_Z - 0.00095) - 0.0060 * frac
        cav_rings.append([
            bm.verts.new((
                float(IRIS_PUPIL_OFFSET_X + r * math.cos(phi)),
                float(IRIS_PUPIL_OFFSET_Y + r * math.sin(phi)),
                float(z_val),
            ))
            for phi, r in zip(phis, rp)
        ])

    for ir in range(len(cav_rings) - 1):
        r0, r1 = cav_rings[ir], cav_rings[ir + 1]
        for iu in range(u_seg):
            jn = (iu + 1) % u_seg
            bm.faces.new((r0[iu], r1[iu], r1[jn], r0[jn]))

    bottom_c = bm.verts.new((IRIS_PUPIL_OFFSET_X, IRIS_PUPIL_OFFSET_Y, IRIS_BASE_Z - 0.0072))
    last = cav_rings[-1]
    for iu in range(u_seg):
        jn = (iu + 1) % u_seg
        bm.faces.new((last[iu], bottom_c, last[jn]))

    bm.normal_update()
    for f in bm.faces:
        if f.calc_center_median().z > IRIS_BASE_Z - 0.0013 and f.normal.z < 0.0:
            f.normal_flip()
    bm.normal_update()

    mesh = bpy.data.meshes.new("IrisBackPlateMesh")
    bm.to_mesh(mesh)
    bm.free()
    obj = bpy.data.objects.new("IrisBackPlate", mesh)
    collection.objects.link(obj)
    for p in obj.data.polygons:
        p.use_smooth = True

    mat = bpy.data.materials.new("IrisBackPlateMat")
    mat.use_nodes = True
    nt = mat.node_tree
    bsdf = nt.nodes["Principled BSDF"]
    tc = nt.nodes.new("ShaderNodeTexCoord")
    sep = nt.nodes.new("ShaderNodeSeparateXYZ")
    nt.links.new(tc.outputs["Object"], sep.inputs["Vector"])
    mrange = nt.nodes.new("ShaderNodeMapRange")
    mrange.inputs["From Min"].default_value = IRIS_BASE_Z - 0.0015
    mrange.inputs["From Max"].default_value = IRIS_BASE_Z - 0.00085
    mrange.clamp = True
    nt.links.new(sep.outputs["Z"], mrange.inputs["Value"])

    mix = nt.nodes.new("ShaderNodeMix")
    mix.data_type = "RGBA"
    # Velvet charcoal crystalline-lens interior + dark abyssal sapphire crypt-floor backing (NEVER dead #000!)
    mix.inputs["A"].default_value = (0.018, 0.021, 0.028, 1.0)
    mix.inputs["B"].default_value = (0.008, 0.032, 0.095, 1.0)
    nt.links.new(mrange.outputs["Result"], mix.inputs["Factor"])
    nt.links.new(mix.outputs["Result"], bsdf.inputs["Base Color"])
    bsdf.inputs["Roughness"].default_value = 0.85
    bsdf.inputs["Specular IOR Level"].default_value = 0.05
    obj.data.materials.append(mat)
    obj.cycles.is_caustics_receiver = True
    return obj


def _create_deep_stroma_floor(collection, h_path, h_arr):
    """Layer 1: Deep abyssal glacier-cobalt fibrous collagen floor ~0.36 mm behind anterior stroma, seen through perforated Fuchs' crypts!"""
    u_seg = 360
    r_seg = 96
    phis = np.linspace(0.0, 2.0 * math.pi, u_seg, endpoint=False)
    ts = np.linspace(0.015, 0.96, r_seg + 1)
    T, PHI = np.meshgrid(ts, phis, indexing="ij")
    X, Y = iris_xy_from_polar(T, PHI)

    z_cone = 0.00022 * (1.0 - T) ** 1.25 - 0.00028 * (T ** 2.0)
    ih, iw = h_arr.shape
    yi = np.clip((T * (ih - 1)).astype(np.int32), 0, ih - 1)
    xi = (np.clip(((PHI / (2.0 * math.pi)) * iw).astype(np.int32), 0, iw - 1) + iw // 19) % iw
    h_samp = h_arr[yi, xi]
    # ~0.34 mm behind anterior stroma so physical MNEE caustic light reaches inside crevasses with real parallax!
    Z = IRIS_BASE_Z - 0.00048 + z_cone + 0.00026 * h_samp

    bm = bmesh.new()
    uv_layer = bm.loops.layers.uv.new("UVMap")
    rings = []
    for ir in range(r_seg + 1):
        rings.append([bm.verts.new((float(X[ir, iu]), float(Y[ir, iu]), float(Z[ir, iu]))) for iu in range(u_seg)])
    for ir in range(r_seg):
        r0, r1 = rings[ir], rings[ir + 1]
        v0 = 1.0 - (ir / r_seg)
        v1 = 1.0 - ((ir + 1) / r_seg)
        for iu in range(u_seg):
            jn = (iu + 1) % u_seg
            u0 = iu / u_seg + 0.053
            u1 = (iu + 1) / u_seg + 0.053
            face = bm.faces.new((r0[iu], r0[jn], r1[jn], r1[iu]))
            for loop, uv in zip(face.loops, [(u0, v0), (u1, v0), (u1, v1), (u0, v1)]):
                loop[uv_layer].uv = uv
    bm.normal_update()
    for f in bm.faces:
        if f.normal.z < 0.0:
            f.normal_flip()
    bm.normal_update()

    mesh = bpy.data.meshes.new("IrisStromaDeepMesh")
    bm.to_mesh(mesh)
    bm.free()
    obj = bpy.data.objects.new("IrisStromaDeep", mesh)
    collection.objects.link(obj)
    for p in obj.data.polygons:
        p.use_smooth = True

    mat = bpy.data.materials.new("IrisStromaDeepMat")
    mat.use_nodes = True
    nt = mat.node_tree
    bsdf = nt.nodes["Principled BSDF"]

    h_img = bpy.data.images.load(h_path, check_existing=True)
    h_img.colorspace_settings.name = "Non-Color"
    tex_h = nt.nodes.new("ShaderNodeTexImage")
    tex_h.image = h_img

    ramp = nt.nodes.new("ShaderNodeValToRGB")
    cr = ramp.color_ramp
    cr.elements[0].position = 0.25
    cr.elements[0].color = (0.012, 0.058, 0.175, 1.0)  # Deep translucent watery glacier-crevasse sapphire!
    cr.elements[1].position = 0.80
    cr.elements[1].color = (0.058, 0.245, 0.480, 1.0)  # Recessed crossing collagen fibrils inside open crypts!
    nt.links.new(tex_h.outputs["Color"], ramp.inputs["Fac"])
    nt.links.new(ramp.outputs["Color"], bsdf.inputs["Base Color"])

    bump = nt.nodes.new("ShaderNodeBump")
    bump.inputs["Strength"].default_value = 0.65
    bump.inputs["Distance"].default_value = 0.000065
    nt.links.new(tex_h.outputs["Color"], bump.inputs["Height"])
    nt.links.new(bump.outputs["Normal"], bsdf.inputs["Normal"])

    bsdf.inputs["Roughness"].default_value = 0.78
    bsdf.inputs["Specular IOR Level"].default_value = 0.015
    bsdf.subsurface_method = "BURLEY"
    bsdf.inputs["Subsurface Weight"].default_value = 0.28
    bsdf.inputs["Subsurface Scale"].default_value = 0.00018
    bsdf.inputs["Subsurface Radius"].default_value = (0.12, 0.52, 1.0)
    obj.data.materials.append(mat)
    obj.cycles.is_caustics_receiver = True
    return obj


def _create_anterior_spongy_stroma(collection, h_path, c_path, a_path, h_arr):
    """Layer 2 (Hero): 720x240 (172,800-vert) 3D displaced feathery collagen stroma with sculpted 3D beaded pupillary ruff & open crypts."""
    u_seg = 720
    r_seg = 240

    phis = np.linspace(0.0, 2.0 * math.pi, u_seg, endpoint=False)
    ts = np.linspace(0.0, 1.0, r_seg + 1)
    T, PHI = np.meshgrid(ts, phis, indexing="ij")
    X, Y = iris_xy_from_polar(T, PHI)

    ih, iw = h_arr.shape
    yi = np.clip(np.round(T * (ih - 1)).astype(np.int32), 0, ih - 1)
    xi = np.clip(np.round((PHI / (2.0 * math.pi)) * (iw - 1)).astype(np.int32), 0, iw - 1)
    h_samp = h_arr[yi, xi]

    # Anatomical anterior cone + crisp tucked pupillary rim (preserving raised 3D beaded ruff!) + TRUE 0.80 mm 3D relief!
    z_cone = 0.00024 * (1.0 - T) ** 1.25 - 0.00028 * (T ** 2.0)
    pupil_lip_drop = -0.00028 * np.exp(-((T / 0.011) ** 2.0))
    Z = IRIS_BASE_Z - 0.00048 + z_cone + pupil_lip_drop + 0.00080 * h_samp

    bm = bmesh.new()
    uv_layer = bm.loops.layers.uv.new("UVMap")
    rings = []
    for ir in range(r_seg + 1):
        rings.append([bm.verts.new((float(X[ir, iu]), float(Y[ir, iu]), float(Z[ir, iu]))) for iu in range(u_seg)])

    for ir in range(r_seg):
        r0, r1 = rings[ir], rings[ir + 1]
        v0 = 1.0 - (ir / r_seg)
        v1 = 1.0 - ((ir + 1) / r_seg)
        for iu in range(u_seg):
            jn = (iu + 1) % u_seg
            u0 = iu / u_seg
            u1 = (iu + 1) / u_seg
            face = bm.faces.new((r0[iu], r0[jn], r1[jn], r1[iu]))
            uvs = [(u0, v0), (u1, v0), (u1, v1), (u0, v1)]
            for loop, uv in zip(face.loops, uvs):
                loop[uv_layer].uv = uv

    bm.normal_update()
    for f in bm.faces:
        if f.normal.z < 0.0:
            f.normal_flip()
    bm.normal_update()

    mesh = bpy.data.meshes.new("IrisStromaBaseMesh")
    bm.to_mesh(mesh)
    bm.free()

    obj = bpy.data.objects.new("IrisStromaBase", mesh)
    collection.objects.link(obj)
    for p in obj.data.polygons:
        p.use_smooth = True

    mat = bpy.data.materials.new("IrisStromaBaseMat")
    mat.use_nodes = True
    nt = mat.node_tree
    bsdf = nt.nodes["Principled BSDF"]
    out = nt.nodes["Material Output"]

    alb_img = bpy.data.images.load(c_path, check_existing=True)
    alb_img.colorspace_settings.name = "sRGB"
    tex_alb = nt.nodes.new("ShaderNodeTexImage")
    tex_alb.image = alb_img

    h_img = bpy.data.images.load(h_path, check_existing=True)
    h_img.colorspace_settings.name = "Non-Color"
    tex_h = nt.nodes.new("ShaderNodeTexImage")
    tex_h.image = h_img

    a_img = bpy.data.images.load(a_path, check_existing=True)
    a_img.colorspace_settings.name = "Non-Color"
    tex_a = nt.nodes.new("ShaderNodeTexImage")
    tex_a.image = a_img

    # Natural glacier-ice biological calibration (pure intense glacial blue without synthetic contact-lens electric neon!)
    hsv = nt.nodes.new("ShaderNodeHueSaturation")
    hsv.inputs["Hue"].default_value = 0.50
    hsv.inputs["Saturation"].default_value = 0.85
    hsv.inputs["Value"].default_value = 0.96
    nt.links.new(tex_alb.outputs["Color"], hsv.inputs["Color"])
    nt.links.new(hsv.outputs["Color"], bsdf.inputs["Base Color"])

    # Authentic aqueous-submerged translucent collagen optics (ZERO dry felt/carpet crunch, ZERO waxy blur!)
    bsdf.subsurface_method = "BURLEY"
    bsdf.inputs["Subsurface Weight"].default_value = 0.42
    bsdf.inputs["Subsurface Scale"].default_value = 0.00022
    bsdf.inputs["Subsurface Radius"].default_value = (0.18, 0.60, 1.0)
    bsdf.inputs["Roughness"].default_value = 0.68
    bsdf.inputs["Specular IOR Level"].default_value = 0.024
    bsdf.inputs["Sheen Weight"].default_value = 0.0

    # Gentle silky aqueous-submerged normal relief directly from 4K trabeculae height (NO dry-wool 3400 micro-noise!)
    bump = nt.nodes.new("ShaderNodeBump")
    bump.inputs["Strength"].default_value = 0.36
    bump.inputs["Distance"].default_value = 0.000050
    nt.links.new(tex_h.outputs["Color"], bump.inputs["Height"])
    nt.links.new(bump.outputs["Normal"], bsdf.inputs["Normal"])

    # Porous crypt perforation: smooth alpha cutout reveals IrisStromaDeep ~0.36 mm below with real shadow parallax!
    transp = nt.nodes.new("ShaderNodeBsdfTransparent")
    mix_sh = nt.nodes.new("ShaderNodeMixShader")
    nt.links.new(tex_a.outputs["Color"], mix_sh.inputs["Fac"])
    nt.links.new(transp.outputs["BSDF"], mix_sh.inputs[1])
    nt.links.new(bsdf.outputs["BSDF"], mix_sh.inputs[2])
    nt.links.new(mix_sh.outputs["Shader"], out.inputs["Surface"])

    obj.data.materials.append(mat)
    obj.cycles.is_caustics_receiver = True
    return obj


def build_iris(scene, parent_collection=None, seed=MASTER_SEED):
    """Build complete multi-layered porous 3D spongy glacier-ice iris assembly (v7 — ZERO hair-groom curves!)."""
    rng = np.random.default_rng(seed)

    iris_col = bpy.data.collections.new("IrisAssembly")
    if parent_collection is None:
        scene.collection.children.link(iris_col)
    else:
        parent_collection.children.link(iris_col)

    crypts = _generate_crypts(rng, n_major=16, n_minor=18, n_pupillary=8)
    h_path, c_path, a_path, h_arr = generate_iris_stroma_maps(crypts, seed=seed)

    back_obj = _create_pupil_chamber_and_backplate(iris_col)
    deep_obj = _create_deep_stroma_floor(iris_col, h_path, h_arr)
    stroma_obj = _create_anterior_spongy_stroma(iris_col, h_path, c_path, a_path, h_arr)

    return {
        "collection": iris_col,
        "back_plate": back_obj,
        "stroma_deep": deep_obj,
        "stroma_base": stroma_obj,
    }
