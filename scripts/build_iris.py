"""Modular builder for a multi-layered, physically displaced 3D human iris ('glacier ice lit from below') — v2.

Key physical & anatomical principles:
  - Submerged tissue optics: iris collagen (n~1.38) sits inside aqueous humor (n~1.336), so F0 ~= 0.03%
    (Specular IOR Level = 0.02, Sheen = 0.0, matte-silky organic SSS — all wet gloss comes from the cornea!).
  - Four true physical Z-layers (ZERO emission shader anywhere):
      0. IrisBackPlate & PupilCavity  -- near-black posterior pigment epithelium + light-trap pupil cavity
      1. IrisPupilRuff                -- delicate, finely serrated dark charcoal-espresso pigment frill
      2. IrisStromaBase               -- high-res displaced 3D stroma with deep Fuchs' crypts, concentric furrows,
                                         dense multi-frequency radial ridges, and deep almost-black outer limbal rim
      3. IrisTrabeculaeMid + Top      -- ~2,000+ ultra-fine (8-22 um) radially-flowing, crypt-deflected, branching
                                         collagen fibres with occasional gossamer bridges across dark crypt abysses.
"""
import math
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


def _harmonics(phi, amps_phases):
    out = np.zeros_like(phi, dtype=np.float64)
    for freq, amp, phase in amps_phases:
        out += amp * np.sin(freq * phi + phase)
    return out


def pupil_radius_at(phi):
    """Slightly non-circular, organic pupil aperture."""
    return IRIS_PUPIL_RADIUS * (
        1.0
        + _harmonics(
            phi,
            [
                (1, 0.016, 0.4),
                (2, 0.020, 1.9),
                (3, 0.013, 0.7),
                (5, 0.007, 2.6),
                (9, 0.004, 1.1),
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
                (1, 0.028, 0.9),
                (2, 0.024, 2.4),
                (3, 0.034, 0.2),
                (5, 0.022, 3.7),
                (7, 0.020, 1.5),
                (11, 0.016, 4.1),
                (17, 0.013, 0.6),
                (25, 0.009, 2.9),
            ],
        ),
        0.19,
        0.48,
    )


def iris_xy_from_polar(t, phi):
    """Map normalized (t, phi) -> anatomical (x, y) with slightly off-center pupil.
    Extends dark peripheral skirt cleanly to 6.75 mm behind sclera opening so refracted rays see zero gaps.
    """
    rp = pupil_radius_at(phi)
    w = (1.0 - t) ** 1.35
    cx = IRIS_PUPIL_OFFSET_X * w
    cy = IRIS_PUPIL_OFFSET_Y * w
    r_max = IRIS_OUTER_RADIUS + 0.00065  # 6.75 mm tucked cleanly behind sclera wall
    r = rp + t * (r_max - rp)
    return cx + r * np.cos(phi), cy + r * np.sin(phi)


def _generate_crypts(rng, n_major=18, n_minor=26, n_pupillary=11):
    """Irregular Fuchs' crypts (sunken glacier crevasses) outside AND inside the ragged collarette."""
    crypts = []
    # Major deep diamond/teardrop crevasses outside collarette
    for i in range(n_major):
        phi0 = (2.0 * math.pi * i / n_major) + rng.uniform(-0.18, 0.18)
        tc = float(collarette_t_at(np.array([phi0]))[0])
        t0 = np.clip(tc + rng.uniform(0.03, 0.24), 0.22, 0.68)
        dt = rng.uniform(0.055, 0.14)
        dphi = rng.uniform(0.038, 0.095)
        depth = rng.uniform(0.72, 1.0)
        skew = rng.uniform(-0.22, 0.22)
        crypts.append((phi0, t0, dphi, dt, depth, skew))
    # Deep triangular crevasse pockets INSIDE the collarette (between pupil & collarette crest!)
    for i in range(n_pupillary):
        phi0 = (2.0 * math.pi * i / n_pupillary) + rng.uniform(-0.24, 0.24)
        tc = float(collarette_t_at(np.array([phi0]))[0])
        t0 = np.clip(tc * rng.uniform(0.38, 0.72), 0.07, 0.28)
        dt = rng.uniform(0.045, 0.095)
        dphi = rng.uniform(0.035, 0.078)
        depth = rng.uniform(0.60, 0.92)
        skew = rng.uniform(-0.18, 0.18)
        crypts.append((phi0, t0, dphi, dt, depth, skew))
    # Secondary scattered micro-crypts
    for _ in range(n_minor):
        phi0 = rng.uniform(0.0, 2.0 * math.pi)
        t0 = rng.uniform(0.14, 0.72)
        dt = rng.uniform(0.028, 0.075)
        dphi = rng.uniform(0.020, 0.052)
        depth = rng.uniform(0.40, 0.78)
        skew = rng.uniform(-0.18, 0.18)
        crypts.append((phi0, t0, dphi, dt, depth, skew))
    return crypts


def evaluate_crypt_field(t, phi, crypts):
    """Evaluate sunken crypt depth in [0, 1] at (t, phi)."""
    field = np.zeros_like(t, dtype=np.float64)
    for phi0, t0, dphi, dt, depth, skew in crypts:
        ang_diff = np.arctan2(np.sin(phi - phi0), np.cos(phi - phi0))
        u = (ang_diff + skew * (t - t0)) / dphi
        v = (t - t0) / dt
        dist = (np.abs(u) ** 1.65 + np.abs(v) ** 1.85) ** (1.0 / 1.75)
        c = np.clip(1.0 - dist, 0.0, 1.0)
        c = (c ** 1.25) * depth
        field = np.maximum(field, c)
    return field


def evaluate_crypt_deflection(t, phi, crypts):
    """Angular deflection pushing most collagen bundles cleanly AROUND Fuchs' crypt openings (real stroma morphology!)."""
    defl = np.zeros_like(t, dtype=np.float64)
    for phi0, t0, dphi, dt, depth, skew in crypts:
        ang_diff = np.arctan2(np.sin(phi - phi0), np.cos(phi - phi0))
        u = ang_diff / (dphi * 1.45)
        v = (t - t0) / (dt * 1.25)
        r2 = u * u + v * v
        # Smooth repulsive bump pushing fibres left/right around the crevasse mouth
        env = np.exp(-1.6 * r2) * depth
        sign = np.tanh(u * 2.2)
        defl += sign * dphi * 0.65 * env
    return defl


def _fbm_polar(t, phi, rng, octaves=5, base_ang_freq=18.0, base_rad_freq=4.0):
    total = np.zeros_like(t, dtype=np.float64)
    amp = 1.0
    norm = 0.0
    for oc in range(octaves):
        af = int(round(base_ang_freq * (1.85 ** oc)))
        rf = base_rad_freq * (1.85 ** oc)
        p1, p2, p3 = rng.uniform(0.0, 2.0 * math.pi, size=3)
        w = np.sin(af * phi + rf * t + p1) * np.cos((af // 2 + 3) * phi - rf * 0.7 * t + p2)
        w += 0.5 * np.sin((af + 7) * phi + rf * 1.3 * t + p3)
        total += amp * w
        norm += amp * 1.5
        amp *= 0.54
    return total / norm


def serpentine_flow_warp(t, phi):
    """Synchronized serpentine S-wavy collagen trabeculae flow field (models real wavy, coiled human iris fibres!).
    Shared by both IrisStromaBase displaced ridges and 3D trabeculae curves so fibres weave organically into spongy webbing.
    """
    return (
        0.022 * np.sin(24.0 * t + 3.0 * phi + 0.7) * np.cos(7.0 * phi - 5.0 * t + 1.4)
        + 0.015 * np.sin(43.0 * t - 5.0 * phi + 2.1)
        + 0.009 * np.cos(68.0 * t + 11.0 * phi + 0.3)
    )


def _create_pupil_chamber_and_backplate(collection):
    """Deep dark posterior pigment epithelium + physically realistic pupil chamber (velvet charcoal, never dead RGB 0,0,0)."""
    u_seg = 256
    r_seg = 24
    bm = bmesh.new()

    phis = np.linspace(0.0, 2.0 * math.pi, u_seg, endpoint=False)
    rings = []
    for ir in range(r_seg + 1):
        t = ir / r_seg
        xs, ys = iris_xy_from_polar(np.full_like(phis, t), phis)
        z_val = IRIS_BASE_Z - 0.00090 - 0.00025 * t
        rings.append([bm.verts.new((float(x), float(y), float(z_val))) for x, y in zip(xs, ys)])

    for ir in range(r_seg):
        r0, r1 = rings[ir], rings[ir + 1]
        for iu in range(u_seg):
            jn = (iu + 1) % u_seg
            bm.faces.new((r0[iu], r0[jn], r1[jn], r1[iu]))

    # Light-tight dark choroid baffle wall rising from outer iris edge up to z=-0.00072 strictly INSIDE the sclera
    outer_r = rings[-1]
    baffle_top = [bm.verts.new((v.co.x * 0.99, v.co.y * 0.99, -0.00072)) for v in outer_r]
    for iu in range(u_seg):
        jn = (iu + 1) % u_seg
        bm.faces.new((outer_r[iu], outer_r[jn], baffle_top[jn], baffle_top[iu]))

    # Deep dark pupil cavity descending 6.5 mm behind pupil
    cav_rings = [rings[0]]
    for k in range(1, 7):
        frac = k / 6.0
        rp = pupil_radius_at(phis) * (1.0 + 0.18 * frac)
        z_val = (IRIS_BASE_Z - 0.00090) - 0.0060 * frac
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
    # Faint physical crystalline-lens/aqueous scatter inside pupil cavity (velvet charcoal, never dead RGB 0,0,0!)
    mix.inputs["A"].default_value = (0.006, 0.0075, 0.010, 1.0)
    mix.inputs["B"].default_value = (0.0025, 0.011, 0.036, 1.0)
    nt.links.new(mrange.outputs["Result"], mix.inputs["Factor"])
    nt.links.new(mix.outputs["Result"], bsdf.inputs["Base Color"])
    bsdf.inputs["Roughness"].default_value = 0.85
    bsdf.inputs["Specular IOR Level"].default_value = 0.04
    obj.data.materials.append(mat)
    obj.cycles.is_caustics_receiver = True
    return obj


def _create_pupillary_ruff(collection):
    """Softly rounded dark-umber pupillary pigment frill tucked strictly inside the pupil rim (ZERO z-clipping dashes!)."""
    u_seg = 320
    v_seg = 12
    bm = bmesh.new()
    phis = np.linspace(0.0, 2.0 * math.pi, u_seg, endpoint=False)
    cren = (
        0.78
        + 0.12 * np.sin(29.0 * phis + 0.6)
        + 0.06 * np.sin(53.0 * phis + 2.1)
        + 0.04 * np.sin(89.0 * phis + 4.3)
    )
    rp_base = pupil_radius_at(phis)
    rings = []

    for iv in range(v_seg + 1):
        u = iv / v_seg
        ang = u * math.pi
        # Tucked strictly inside the pupil aperture wall (r <= rp_base + 0.025 mm) curving smoothly down into pupil cavity
        rad_offset = (-0.00007 + 0.000095 * u) * (0.85 + 0.18 * cren)
        z_offset = (
            IRIS_BASE_Z
            + 0.00001
            + 0.000022 * math.sin(ang) * (0.80 + 0.20 * cren)
            - 0.00042 * (1.0 - u) ** 2.0
        )
        ring = []
        for iu in range(u_seg):
            r = rp_base[iu] + rad_offset[iu]
            x = IRIS_PUPIL_OFFSET_X + r * math.cos(phis[iu])
            y = IRIS_PUPIL_OFFSET_Y + r * math.sin(phis[iu])
            ring.append(bm.verts.new((float(x), float(y), float(z_offset[iu]))))
        rings.append(ring)

    for ir in range(v_seg):
        r0, r1 = rings[ir], rings[ir + 1]
        for iu in range(u_seg):
            jn = (iu + 1) % u_seg
            bm.faces.new((r0[iu], r0[jn], r1[jn], r1[iu]))

    bm.normal_update()
    for f in bm.faces:
        if f.normal.z < -0.2:
            f.normal_flip()
    bm.normal_update()

    mesh = bpy.data.meshes.new("IrisPupilRuffMesh")
    bm.to_mesh(mesh)
    bm.free()
    obj = bpy.data.objects.new("IrisPupilRuff", mesh)
    collection.objects.link(obj)
    for p in obj.data.polygons:
        p.use_smooth = True

    mat = bpy.data.materials.new("IrisPupilRuffMat")
    mat.use_nodes = True
    bsdf = mat.node_tree.nodes["Principled BSDF"]
    bsdf.inputs["Base Color"].default_value = (0.024, 0.011, 0.006, 1.0)
    bsdf.inputs["Roughness"].default_value = 0.74
    bsdf.inputs["Specular IOR Level"].default_value = 0.03
    bsdf.subsurface_method = "BURLEY"
    bsdf.inputs["Subsurface Weight"].default_value = 0.25
    bsdf.inputs["Subsurface Scale"].default_value = 0.00018
    bsdf.inputs["Subsurface Radius"].default_value = (0.9, 0.35, 0.15)
    obj.data.materials.append(mat)
    obj.cycles.is_caustics_receiver = True
    return obj


def _create_stroma_base(collection, crypts, rng):
    """Ultra-high-resolution (720x240 = 172,800 verts) displaced spongy serpentine 3D glacier-ice stroma meshwork."""
    u_seg = 720
    r_seg = 240

    phis = np.linspace(0.0, 2.0 * math.pi, u_seg, endpoint=False)
    ts = np.linspace(0.008, 1.0, r_seg + 1)
    T, PHI = np.meshgrid(ts, phis, indexing="ij")

    X, Y = iris_xy_from_polar(T, PHI)
    tc = collarette_t_at(PHI)

    z_cone = 0.00024 * (1.0 - T) ** 1.25 - 0.00028 * (T ** 2.0)

    # Smooth natural bevel tucking the very inner pupillary margin gently down into the pupil ruff
    pupil_tuck = -0.00009 * np.exp(-((T - 0.008) / 0.016) ** 2)

    coll_var = 0.72 + 0.45 * _fbm_polar(T, PHI, rng, octaves=3, base_ang_freq=11.0, base_rad_freq=4.0)
    coll_bump = 0.00025 * np.exp(-((T - tc) / 0.056) ** 2) * np.clip(coll_var, 0.25, 1.35)

    defl = evaluate_crypt_deflection(T, PHI, crypts)
    serp = serpentine_flow_warp(T, PHI)
    warp = 0.026 * _fbm_polar(T, PHI, rng, octaves=4, base_ang_freq=10.0, base_rad_freq=5.0)
    phi_w = PHI - defl + serp + warp
    bundle_mod = 0.52 + 0.48 * _fbm_polar(T, PHI, rng, octaves=3, base_ang_freq=16.0, base_rad_freq=6.0)

    # Rich multi-frequency serpentine spongy trabeculae carved directly into 172k-vertex 3D stroma!
    radial_ridges = (
        0.000110 * np.sin(53.0 * phi_w + 2.2 * T) * bundle_mod
        + 0.000078 * np.sin(97.0 * phi_w - 3.6 * T + 1.2)
        + 0.000054 * np.sin(163.0 * phi_w + 5.4 * T + 2.5)
        + 0.000036 * np.sin(257.0 * phi_w - 7.3 * T + 0.7)
        + 0.000022 * np.sin(389.0 * phi_w + 9.1 * T + 1.9)
    )
    spongy_web = 0.000046 * _fbm_polar(T, phi_w, rng, octaves=5, base_ang_freq=38.0, base_rad_freq=24.0)
    radial_env = np.clip((T - 0.010) / 0.055, 0.0, 1.0) * np.clip((0.90 - T) / 0.20, 0.0, 1.0)
    radial_ridges = (radial_ridges + spongy_web) * radial_env

    # Ultra-faint, organically broken concentric contraction furrows (NEVER a continuous dark horizontal stripe!)
    furrow_env = np.exp(-((T - 0.72) / 0.10) ** 2)
    furrow_break = np.clip(
        0.15 + 0.85 * _fbm_polar(T, PHI, rng, octaves=3, base_ang_freq=9.0, base_rad_freq=4.0),
        0.0,
        1.0,
    ) ** 1.6
    furrows = -0.000014 * furrow_env * furrow_break * (
        0.5 + 0.5 * np.sin(2.0 * math.pi * 4.5 * (T - 0.58) + 0.65 * np.sin(9.0 * PHI))
    )

    crypt_field = evaluate_crypt_field(T, PHI, crypts)
    crypt_carve = -0.00080 * (crypt_field ** 1.06)

    Z = IRIS_BASE_Z - 0.00020 + z_cone + pupil_tuck + coll_bump + radial_ridges + furrows + crypt_carve

    bm = bmesh.new()
    rings = []
    for ir in range(r_seg + 1):
        ring = [bm.verts.new((float(X[ir, iu]), float(Y[ir, iu]), float(Z[ir, iu]))) for iu in range(u_seg)]
        rings.append(ring)

    for ir in range(r_seg):
        r0, r1 = rings[ir], rings[ir + 1]
        for iu in range(u_seg):
            jn = (iu + 1) % u_seg
            bm.faces.new((r0[iu], r0[jn], r1[jn], r1[iu]))

    bm.normal_update()
    for f in bm.faces:
        if f.normal.z < 0.0:
            f.normal_flip()
    bm.normal_update()

    mesh = bpy.data.meshes.new("IrisStromaBaseMesh")
    bm.to_mesh(mesh)
    bm.free()

    n_verts = len(mesh.vertices)
    col_attr = mesh.color_attributes.new(name="IrisColor", type="FLOAT_COLOR", domain="POINT")

    t_flat = T.ravel()
    tc_flat = tc.ravel()
    crypt_flat = crypt_field.ravel()
    ridge_norm = np.clip((radial_ridges.ravel() / 0.00015) * 0.5 + 0.5, 0.0, 1.0)
    furrow_flat = np.clip(-furrows.ravel() / 0.000014, 0.0, 1.0)

    het = 0.5 + 0.5 * _fbm_polar(T, PHI, rng, octaves=4, base_ang_freq=9.0, base_rad_freq=5.0).ravel()
    micro_mottle = 0.5 + 0.5 * _fbm_polar(T, phi_w, rng, octaves=3, base_ang_freq=31.0, base_rad_freq=19.0).ravel()

    near_coll = np.exp(-((t_flat - tc_flat) / 0.14) ** 2) * (0.65 + 0.55 * het)
    pupillary_zone = np.clip(1.0 - t_flat / np.maximum(tc_flat, 0.18), 0.0, 1.0)
    limbal_dark = np.clip((t_flat - 0.55) / 0.28, 0.0, 1.0) ** 1.38

    r_c = 0.015 + 0.135 * (ridge_norm ** 1.32) + 0.25 * near_coll * (0.35 + 0.65 * ridge_norm) + 0.080 * pupillary_zone
    g_c = 0.085 + 0.320 * (ridge_norm ** 1.12) + 0.44 * near_coll * (0.35 + 0.65 * ridge_norm) + 0.180 * pupillary_zone + 0.032 * micro_mottle
    b_c = 0.250 + 0.480 * (ridge_norm ** 1.02) + 0.50 * near_coll * (0.35 + 0.65 * ridge_norm) + 0.265 * pupillary_zone

    frost_fleck = np.clip((micro_mottle - 0.60) / 0.40, 0.0, 1.0) * (ridge_norm ** 1.4) * near_coll
    r_c += 0.18 * frost_fleck
    g_c += 0.19 * frost_fleck
    b_c += 0.15 * frost_fleck

    crevasse_att = np.clip(1.0 - 0.94 * (crypt_flat ** 0.78), 0.025, 1.0)
    furrow_att = 1.0 - 0.07 * furrow_flat
    rim_att = np.clip(1.0 - 0.988 * limbal_dark, 0.006, 1.0)

    att = crevasse_att * furrow_att * rim_att
    r_c = np.clip(r_c * att * (1.0 - 0.45 * crypt_flat), 0.001, 0.90)
    g_c = np.clip(g_c * att * (1.0 - 0.22 * crypt_flat), 0.002, 0.95)
    b_c = np.clip(b_c * att, 0.004, 0.98)

    # Soft organic dark-umber pupillary margin transition at t = 0.008..0.028 (zero sharp cutout!)
    ruff_w = np.exp(-((t_flat - 0.008) / 0.015) ** 2) * (0.70 + 0.30 * micro_mottle)
    r_c = r_c * (1.0 - ruff_w) + 0.022 * ruff_w
    g_c = g_c * (1.0 - ruff_w) + 0.011 * ruff_w
    b_c = b_c * (1.0 - ruff_w) + 0.007 * ruff_w

    rgba = np.empty((n_verts, 4), dtype=np.float32)
    rgba[:, 0] = r_c
    rgba[:, 1] = g_c
    rgba[:, 2] = b_c
    rgba[:, 3] = 1.0
    col_attr.data.foreach_set("color", rgba.ravel())

    obj = bpy.data.objects.new("IrisStromaBase", mesh)
    collection.objects.link(obj)
    for p in obj.data.polygons:
        p.use_smooth = True

    mat = bpy.data.materials.new("IrisStromaBaseMat")
    mat.use_nodes = True
    nt = mat.node_tree
    bsdf = nt.nodes["Principled BSDF"]

    vcol = nt.nodes.new("ShaderNodeVertexColor")
    vcol.layer_name = "IrisColor"
    nt.links.new(vcol.outputs["Color"], bsdf.inputs["Base Color"])

    bsdf.subsurface_method = "BURLEY"
    bsdf.inputs["Subsurface Weight"].default_value = 0.72
    bsdf.inputs["Subsurface Scale"].default_value = 0.00042
    bsdf.inputs["Subsurface Radius"].default_value = (0.16, 0.60, 1.0)
    bsdf.inputs["Roughness"].default_value = 0.76
    bsdf.inputs["Specular IOR Level"].default_value = 0.02
    bsdf.inputs["Sheen Weight"].default_value = 0.0

    tc_node = nt.nodes.new("ShaderNodeTexCoord")
    noise = nt.nodes.new("ShaderNodeTexNoise")
    noise.inputs["Scale"].default_value = 2100.0
    noise.inputs["Detail"].default_value = 5.0
    noise.inputs["Roughness"].default_value = 0.70
    nt.links.new(tc_node.outputs["Object"], noise.inputs["Vector"])
    bump = nt.nodes.new("ShaderNodeBump")
    bump.inputs["Strength"].default_value = 0.36
    bump.inputs["Distance"].default_value = 0.000028
    nt.links.new(noise.outputs["Fac"], bump.inputs["Height"])
    nt.links.new(bump.outputs["Normal"], bsdf.inputs["Normal"])

    obj.data.materials.append(mat)
    obj.cycles.is_caustics_receiver = True
    return obj


def _build_3d_fibre_curves(
    name: str,
    collection,
    crypts,
    rng,
    n_strands: int,
    z_layer_offset: float,
    radius_range: tuple,
    t_start_range: tuple,
    t_end_range: tuple,
    branch_prob: float,
    bridge_prob: float,
    material,
    is_collarette_crown: bool = False,
):
    """Build delicate, luminous, sinuous 3D collagen filaments woven organically INTO the spongy stroma ridges."""
    strand_points = []
    strand_radii = []

    for i in range(n_strands):
        base_phi = (2.0 * math.pi * i / n_strands) + rng.uniform(-0.020, 0.020)
        base_phi += 0.026 * math.sin(13.0 * base_phi + 0.5) + 0.018 * math.cos(23.0 * base_phi + 1.9)

        tc = float(collarette_t_at(np.array([base_phi]))[0])
        if is_collarette_crown:
            if rng.random() < 0.38:
                t0 = rng.uniform(0.020, 0.09)
                t1 = min(0.60, tc + rng.uniform(0.05, 0.24))
            else:
                t0 = max(0.08, tc + rng.uniform(-0.10, 0.05))
                t1 = min(0.84, tc + rng.uniform(0.18, 0.48))
        else:
            t0 = rng.uniform(*t_start_range)
            t1 = rng.uniform(*t_end_range)
            if t1 <= t0 + 0.14:
                t1 = min(0.90, t0 + rng.uniform(0.18, 0.42))

        n_pts = 24
        ts = np.linspace(t0, t1, n_pts)
        u_norm = np.linspace(0.0, 1.0, n_pts)

        # Delicate organic sinuous S-waviness synchronized with the spongy stroma (never thick grey worms!)
        wiggle_freq1 = rng.uniform(2.6, 4.8)
        wiggle_amp1 = rng.uniform(0.008, 0.017)
        wiggle_phase1 = rng.uniform(0.0, 2.0 * math.pi)
        wiggle_freq2 = rng.uniform(5.5, 9.0)
        wiggle_amp2 = rng.uniform(0.003, 0.007)
        wiggle_phase2 = rng.uniform(0.0, 2.0 * math.pi)
        drift = rng.uniform(-0.024, 0.024)

        phis_raw = (
            base_phi
            + drift * (ts - t0)
            + wiggle_amp1 * np.sin(wiggle_freq1 * math.pi * u_norm + wiggle_phase1)
            + wiggle_amp2 * np.sin(wiggle_freq2 * math.pi * u_norm + wiggle_phase2)
        )
        phis_raw = phis_raw + 0.85 * serpentine_flow_warp(ts, phis_raw)

        is_bridge = rng.random() < bridge_prob
        if is_bridge:
            phis = phis_raw
        else:
            phis = phis_raw + evaluate_crypt_deflection(ts, phis_raw, crypts)

        xs, ys = iris_xy_from_polar(ts, phis)

        tc_arr = collarette_t_at(phis)
        z_cone = 0.00024 * (1.0 - ts) ** 1.25 - 0.00028 * (ts ** 2.0)
        coll_arch = (0.00021 if is_collarette_crown else 0.00014) * np.exp(-((ts - tc_arr) / 0.068) ** 2)
        z_weave = rng.uniform(0.000012, 0.000036) * np.sin(
            rng.uniform(2.5, 5.0) * math.pi * u_norm + rng.uniform(0, 6.28)
        )
        tip_tuck = -0.00018 * ((1.0 - np.sin(u_norm * math.pi)) ** 1.8)
        c_val = evaluate_crypt_field(ts, phis, crypts)
        bridge_dip = (-0.00005 if is_bridge else -0.00024) * c_val

        zs = IRIS_BASE_Z + z_layer_offset + z_cone + coll_arch + z_weave + tip_tuck + bridge_dip

        r_mid = rng.uniform(*radius_range)
        swell = 0.80 + 0.28 * np.sin(rng.uniform(3.0, 6.5) * math.pi * u_norm + rng.uniform(0.0, 6.28))
        swell += rng.normal(0.0, 0.08, size=n_pts)
        swell = np.clip(swell, 0.50, 1.38)
        r_prof = r_mid * swell * (0.18 + 0.82 * (np.sin(u_norm * math.pi) ** 0.55))
        if is_collarette_crown:
            r_prof *= (0.72 + 0.58 * np.exp(-((ts - tc_arr) / 0.075) ** 2))

        strand_points.append(np.stack([xs, ys, zs], axis=-1).astype(np.float32))
        strand_radii.append(r_prof.astype(np.float32))

        if rng.random() < branch_prob:
            fork_idx = int(rng.integers(5, n_pts - 6))
            t_f0 = ts[fork_idx]
            t_f1 = min(0.86, t_f0 + rng.uniform(0.12, 0.28))
            if t_f1 > t_f0 + 0.08:
                n_f = 13
                t_f = np.linspace(t_f0, t_f1, n_f)
                u_f = np.linspace(0.0, 1.0, n_f)
                fork_dir = rng.choice([-1.0, 1.0]) * rng.uniform(0.018, 0.044)
                phi_f = (
                    phis[fork_idx]
                    + fork_dir * (u_f ** 0.85)
                    + rng.uniform(0.005, 0.012) * np.sin(rng.uniform(2.5, 4.5) * math.pi * u_f)
                )
                if not is_bridge:
                    phi_f = phi_f + 0.45 * evaluate_crypt_deflection(t_f, phi_f, crypts)
                xf, yf = iris_xy_from_polar(t_f, phi_f)
                xf[0], yf[0] = xs[fork_idx], ys[fork_idx]
                z_f_cone = 0.00024 * (1.0 - t_f) ** 1.25 - 0.00028 * (t_f ** 2.0)
                z_f = IRIS_BASE_Z + z_layer_offset - 0.00002 + z_f_cone - 0.00014 * (u_f ** 1.8)
                z_f = z_f * (1.0 - (1.0 - u_f) ** 2) + zs[fork_idx] * ((1.0 - u_f) ** 2)
                rf = (r_prof[fork_idx] * 0.74) * (1.0 - 0.78 * (u_f ** 1.15))
                strand_points.append(np.stack([xf, yf, z_f], axis=-1).astype(np.float32))
                strand_radii.append(rf.astype(np.float32))

    # Fine oblique luminous collagen threads woven right across crypt rims & collarette crests!
    if is_collarette_crown:
        n_oblique = 180
        for _ in range(n_oblique):
            phi_0 = rng.uniform(0.0, 2.0 * math.pi)
            tc0 = float(collarette_t_at(np.array([phi_0]))[0])
            t_start = float(np.clip(tc0 + rng.uniform(-0.14, 0.08), 0.08, 0.56))
            t_end = float(np.clip(t_start + rng.uniform(0.06, 0.16), 0.16, 0.70))
            side = float(rng.choice([-1.0, 1.0]))
            d_phi = side * rng.uniform(0.025, 0.072)
            n_o = 12
            u_o = np.linspace(0.0, 1.0, n_o)
            ts_o = np.linspace(t_start, t_end, n_o) + rng.uniform(-0.008, 0.008) * np.sin(2.0 * math.pi * u_o)
            phis_o = (
                phi_0
                + d_phi * (u_o ** rng.uniform(0.75, 1.25))
                + rng.uniform(0.004, 0.010) * np.sin(2.5 * math.pi * u_o + rng.uniform(0, 6.28))
            )
            xs_o, ys_o = iris_xy_from_polar(ts_o, phis_o)
            tc_o = collarette_t_at(phis_o)
            z_cone = 0.00024 * (1.0 - ts_o) ** 1.25 - 0.00028 * (ts_o ** 2.0)
            coll_arch = 0.00019 * np.exp(-((ts_o - tc_o) / 0.070) ** 2)
            zs_o = IRIS_BASE_Z + z_layer_offset - 0.00001 + z_cone + coll_arch - 0.00014 * ((1.0 - np.sin(u_o * math.pi)) ** 1.8)
            r_o = rng.uniform(0.000005, 0.000012) * (0.20 + 0.80 * (np.sin(u_o * math.pi) ** 0.60))
            strand_points.append(np.stack([xs_o, ys_o, zs_o], axis=-1).astype(np.float32))
            strand_radii.append(r_o.astype(np.float32))

    curves_data = bpy.data.hair_curves.new(name + "Data")
    curves_data.add_curves([len(p) for p in strand_points])

    all_pts = np.concatenate(strand_points, axis=0)
    all_rad = np.concatenate(strand_radii, axis=0)
    curves_data.attributes["position"].data.foreach_set("vector", all_pts.ravel())
    if "radius" not in curves_data.attributes:
        curves_data.attributes.new(name="radius", type="FLOAT", domain="POINT")
    curves_data.attributes["radius"].data.foreach_set("value", all_rad.ravel())

    obj = bpy.data.objects.new(name, curves_data)
    collection.objects.link(obj)
    obj.data.materials.append(material)
    obj.cycles.is_caustics_receiver = True
    return obj


def _create_trabeculae_material(name: str, stops, translucency=0.38, roughness=0.72):
    """Energy-conserving luminous wet collagen fibril shader using Principled + Translucent BSDF
    (ZERO thin-curve BSSRDF blackout -> strands glow pure pale ice & glacial blue in the MNEE caustic!).
    """
    mat = bpy.data.materials.new(name)
    mat.use_nodes = True
    nt = mat.node_tree
    bsdf = nt.nodes["Principled BSDF"]

    tc = nt.nodes.new("ShaderNodeTexCoord")
    sep = nt.nodes.new("ShaderNodeSeparateXYZ")
    nt.links.new(tc.outputs["Object"], sep.inputs["Vector"])
    comb = nt.nodes.new("ShaderNodeCombineXYZ")
    nt.links.new(sep.outputs["X"], comb.inputs["X"])
    nt.links.new(sep.outputs["Y"], comb.inputs["Y"])
    vlen = nt.nodes.new("ShaderNodeVectorMath")
    vlen.operation = "LENGTH"
    nt.links.new(comb.outputs["Vector"], vlen.inputs[0])

    mrange = nt.nodes.new("ShaderNodeMapRange")
    mrange.inputs["From Min"].default_value = IRIS_PUPIL_RADIUS
    mrange.inputs["From Max"].default_value = IRIS_OUTER_RADIUS
    mrange.clamp = True
    nt.links.new(vlen.outputs["Value"], mrange.inputs["Value"])

    ramp = nt.nodes.new("ShaderNodeValToRGB")
    cr = ramp.color_ramp
    cr.elements[0].position = stops[0][0]
    cr.elements[0].color = stops[0][1]
    cr.elements[1].position = stops[-1][0]
    cr.elements[1].color = stops[-1][1]
    for pos, col in stops[1:-1]:
        e = cr.elements.new(pos)
        e.color = col
    nt.links.new(mrange.outputs["Result"], ramp.inputs["Fac"])

    f_noise = nt.nodes.new("ShaderNodeTexNoise")
    f_noise.inputs["Scale"].default_value = 1400.0
    f_noise.inputs["Detail"].default_value = 2.0
    f_noise.inputs["Roughness"].default_value = 0.60
    nt.links.new(tc.outputs["Object"], f_noise.inputs["Vector"])

    hair_info = nt.nodes.new("ShaderNodeHairInfo")
    mottle_mix = nt.nodes.new("ShaderNodeMix")
    mottle_mix.data_type = "FLOAT"
    mottle_mix.inputs["Factor"].default_value = 0.45
    nt.links.new(hair_info.outputs["Random"], mottle_mix.inputs["A"])
    nt.links.new(f_noise.outputs["Fac"], mottle_mix.inputs["B"])

    val_map = nt.nodes.new("ShaderNodeMapRange")
    val_map.inputs["From Min"].default_value = 0.15
    val_map.inputs["From Max"].default_value = 0.85
    val_map.inputs["To Min"].default_value = 0.68
    val_map.inputs["To Max"].default_value = 1.25
    val_map.clamp = True
    nt.links.new(mottle_mix.outputs["Result"], val_map.inputs["Value"])

    hsv = nt.nodes.new("ShaderNodeHueSaturation")
    nt.links.new(ramp.outputs["Color"], hsv.inputs["Color"])
    nt.links.new(val_map.outputs["Result"], hsv.inputs["Value"])
    nt.links.new(hsv.outputs["Color"], bsdf.inputs["Base Color"])

    # CRITICAL: Subsurface Weight = 0.0 on thin 10 um curves so Cycles BSSRDF never escapes into grey blackout!
    bsdf.inputs["Subsurface Weight"].default_value = 0.0
    bsdf.inputs["Roughness"].default_value = roughness
    bsdf.inputs["Specular IOR Level"].default_value = 0.015
    bsdf.inputs["Sheen Weight"].default_value = 0.0

    # Physical thin-fibril scattering via Translucent BSDF (lets caustic light scatter THROUGH pale collagen threads!)
    transl = nt.nodes.new("ShaderNodeBsdfTranslucent")
    nt.links.new(hsv.outputs["Color"], transl.inputs["Color"])

    collagen_mix = nt.nodes.new("ShaderNodeMixShader")
    collagen_mix.inputs["Fac"].default_value = translucency
    nt.links.new(bsdf.outputs["BSDF"], collagen_mix.inputs[1])
    nt.links.new(transl.outputs["BSDF"], collagen_mix.inputs[2])

    out = nt.nodes["Material Output"]
    lp = nt.nodes.new("ShaderNodeLightPath")
    transp = nt.nodes.new("ShaderNodeBsdfTransparent")
    transp.inputs["Color"].default_value = (0.55, 0.82, 0.98, 1.0)

    sh_mix = nt.nodes.new("ShaderNodeMixShader")
    sh_mix.inputs["Fac"].default_value = 0.78
    nt.links.new(collagen_mix.outputs["Shader"], sh_mix.inputs[1])
    nt.links.new(transp.outputs["BSDF"], sh_mix.inputs[2])

    final_mix = nt.nodes.new("ShaderNodeMixShader")
    nt.links.new(lp.outputs["Is Shadow Ray"], final_mix.inputs["Fac"])
    nt.links.new(collagen_mix.outputs["Shader"], final_mix.inputs[1])
    nt.links.new(sh_mix.outputs["Shader"], final_mix.inputs[2])
    nt.links.new(final_mix.outputs["Shader"], out.inputs["Surface"])
    return mat


def build_iris(scene, parent_collection=None, seed=MASTER_SEED):
    """Build complete multi-layered serpentine spongy 3D glacier-ice iris assembly (v5 — luminous translucent fibrils)."""
    rng = np.random.default_rng(seed)

    iris_col = bpy.data.collections.new("IrisAssembly")
    if parent_collection is None:
        scene.collection.children.link(iris_col)
    else:
        parent_collection.children.link(iris_col)

    crypts = _generate_crypts(rng, n_major=18, n_minor=28, n_pupillary=12)

    back_obj = _create_pupil_chamber_and_backplate(iris_col)
    ruff_obj = _create_pupillary_ruff(iris_col)
    stroma_obj = _create_stroma_base(iris_col, crypts, rng)

    # Layer 2: ~960 fine sinuous translucent mid-stroma glacial trabeculae (color-matched to bright glacial blue stroma!)
    mid_mat = _create_trabeculae_material(
        "IrisTrabeculaeMidMat",
        stops=[
            (0.00, (0.34, 0.68, 0.92, 1.0)),
            (0.32, (0.14, 0.52, 0.92, 1.0)),
            (0.62, (0.025, 0.18, 0.50, 1.0)),
            (0.82, (0.002, 0.010, 0.030, 1.0)),
        ],
        translucency=0.40,
        roughness=0.74,
    )
    mid_fibres = _build_3d_fibre_curves(
        "IrisTrabeculaeMid",
        iris_col,
        crypts,
        rng,
        n_strands=960,
        z_layer_offset=-0.00010,
        radius_range=(0.000008, 0.000017),
        t_start_range=(0.022, 0.24),
        t_end_range=(0.64, 0.90),
        branch_prob=0.42,
        bridge_prob=0.14,
        material=mid_mat,
        is_collarette_crown=False,
    )

    # Layer 3: ~680 ultra-fine luminous pale glacier-ice anterior collagen threads & crypt bridges
    top_mat = _create_trabeculae_material(
        "IrisFibresTopMat",
        stops=[
            (0.00, (0.64, 0.85, 0.97, 1.0)),
            (0.30, (0.76, 0.92, 0.99, 1.0)),
            (0.56, (0.22, 0.60, 0.96, 1.0)),
            (0.80, (0.004, 0.018, 0.052, 1.0)),
        ],
        translucency=0.45,
        roughness=0.68,
    )
    top_fibres = _build_3d_fibre_curves(
        "IrisFibresTop",
        iris_col,
        crypts,
        rng,
        n_strands=680,
        z_layer_offset=-0.00001,
        radius_range=(0.000005, 0.000012),
        t_start_range=(0.022, 0.30),
        t_end_range=(0.50, 0.80),
        branch_prob=0.38,
        bridge_prob=0.22,
        material=top_mat,
        is_collarette_crown=True,
    )
    top_fibres.visible_shadow = False

    scene.cycles.curve_shape = "THICK"

    return {
        "collection": iris_col,
        "back_plate": back_obj,
        "pupil_ruff": ruff_obj,
        "stroma_base": stroma_obj,
        "trabeculae_mid": mid_fibres,
        "fibres_top": top_fibres,
    }
