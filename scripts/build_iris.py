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


def _create_pupil_chamber_and_backplate(collection):
    """Abyssal deep dark posterior pigment epithelium + light-trapping black pupil cavity."""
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
    # (Sclera is at z=-0.556 mm at r=6.75 mm, so z=-0.72 mm stays 164 um cleanly behind the sclera with zero poke-through!)
    outer_r = rings[-1]
    baffle_top = [bm.verts.new((v.co.x * 0.99, v.co.y * 0.99, -0.00072)) for v in outer_r]
    for iu in range(u_seg):
        jn = (iu + 1) % u_seg
        bm.faces.new((outer_r[iu], outer_r[jn], baffle_top[jn], baffle_top[iu]))

    # Deep velvet-black pupil cavity descending 6.5 mm behind pupil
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
    mix.inputs["A"].default_value = (0.0002, 0.0003, 0.0005, 1.0)
    mix.inputs["B"].default_value = (0.0015, 0.008, 0.028, 1.0)
    nt.links.new(mrange.outputs["Result"], mix.inputs["Factor"])
    nt.links.new(mix.outputs["Result"], bsdf.inputs["Base Color"])
    bsdf.inputs["Roughness"].default_value = 0.92
    bsdf.inputs["Specular IOR Level"].default_value = 0.01
    obj.data.materials.append(mat)
    obj.cycles.is_caustics_receiver = True
    return obj


def _create_pupillary_ruff(collection):
    """Delicate, finely crenulated dark pigment frill at the pupil edge (never a thick rubber ring)."""
    u_seg = 320
    v_seg = 10
    bm = bmesh.new()
    phis = np.linspace(0.0, 2.0 * math.pi, u_seg, endpoint=False)
    # Fine natural pigment-frill crenulation (tiny irregular velvet teeth)
    cren = (
        0.55
        + 0.22 * np.sin(53.0 * phis + 0.6)
        + 0.16 * np.sin(89.0 * phis + 2.1)
        + 0.12 * np.sin(31.0 * phis + 4.3)
        + 0.09 * np.sin(127.0 * phis + 1.2)
    )
    rp_base = pupil_radius_at(phis)
    rings = []

    for iv in range(v_seg + 1):
        u = iv / v_seg
        ang = u * math.pi
        # Delicate 0.075 mm width, tucked neatly into the pupil lip
        rad_offset = (-0.000025 + 0.000085 * u) * (0.65 + 0.65 * cren)
        z_offset = (
            IRIS_BASE_Z
            + 0.00005
            + 0.000035 * math.sin(ang) * (0.6 + 0.6 * cren)
            - 0.00035 * (1.0 - u) ** 2.4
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
    # Subtle natural dark-umber melanin pigment frill along the crenulated pupillary margin
    bsdf.inputs["Base Color"].default_value = (0.014, 0.007, 0.0045, 1.0)
    bsdf.inputs["Roughness"].default_value = 0.68
    bsdf.inputs["Specular IOR Level"].default_value = 0.03
    obj.data.materials.append(mat)
    obj.cycles.is_caustics_receiver = True
    return obj


def _create_stroma_base(collection, crypts, rng):
    """High-resolution displaced 3D glacier-ice stroma base with deeply carved crypts, radial fluting, furrows, and near-black rim."""
    u_seg = 420
    r_seg = 144

    phis = np.linspace(0.0, 2.0 * math.pi, u_seg, endpoint=False)
    ts = np.linspace(0.008, 1.0, r_seg + 1)
    T, PHI = np.meshgrid(ts, phis, indexing="ij")

    X, Y = iris_xy_from_polar(T, PHI)
    tc = collarette_t_at(PHI)

    # 1. Anatomical anterior iris cone (gently elevated at collarette, plunging back toward dark periphery)
    z_cone = 0.00024 * (1.0 - T) ** 1.25 - 0.00028 * (T ** 2.0)

    # 2. Raised ragged collarette ridge (organic undulating trabecular shelf)
    coll_bump = 0.00022 * np.exp(-((T - tc) / 0.052) ** 2)

    # 3. Crypt-deflected irregular organic radial ridges (NO periodic sine scallops at the outer rim!)
    defl = evaluate_crypt_deflection(T, PHI, crypts)
    warp = 0.032 * _fbm_polar(T, PHI, rng, octaves=4, base_ang_freq=10.0, base_rad_freq=3.0)
    phi_w = PHI - defl + warp
    # Irregular angular modulation kills any uniform pie-crust periodicity
    bundle_mod = 0.55 + 0.45 * _fbm_polar(T, PHI, rng, octaves=3, base_ang_freq=14.0, base_rad_freq=4.0)

    radial_ridges = (
        0.000080 * np.sin(53.0 * phi_w + 1.4 * T) * bundle_mod
        + 0.000055 * np.sin(97.0 * phi_w - 2.6 * T + 1.2)
        + 0.000038 * np.sin(163.0 * phi_w + 4.2 * T + 2.5)
        + 0.000024 * np.sin(257.0 * phi_w - 6.0 * T + 0.7)
    )
    # Taper ridge height smoothly down before outer rim so periphery is quiet dark velvet-indigo
    radial_env = np.clip(T / 0.09, 0.0, 1.0) * np.clip((0.88 - T) / 0.22, 0.0, 1.0)
    radial_ridges *= radial_env

    # 4. Faint, organically broken concentric contraction furrows (outer ciliary zone t in [0.58, 0.86])
    furrow_env = np.exp(-((T - 0.71) / 0.11) ** 2)
    furrow_break = np.clip(
        0.42 + 0.58 * _fbm_polar(T, PHI, rng, octaves=3, base_ang_freq=7.0, base_rad_freq=3.0),
        0.0,
        1.0,
    )
    furrows = -0.000046 * furrow_env * furrow_break * (
        0.5 + 0.5 * np.sin(2.0 * math.pi * 4.8 * (T - 0.56) + 0.48 * np.sin(7.0 * PHI) + 0.25 * np.cos(13.0 * PHI))
    )

    # 5. Deep carved Fuchs' crypt crevasses
    crypt_field = evaluate_crypt_field(T, PHI, crypts)
    crypt_carve = -0.00078 * (crypt_field ** 1.08)

    micro = 0.000024 * _fbm_polar(T, PHI, rng, octaves=4, base_ang_freq=40.0, base_rad_freq=16.0)
    Z = IRIS_BASE_Z - 0.00022 + z_cone + coll_bump + radial_ridges + furrows + crypt_carve + micro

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

    # Vertex color attribute: pale ice near pupil/collarette -> intense glacial blue -> almost black at rim!
    n_verts = len(mesh.vertices)
    col_attr = mesh.color_attributes.new(name="IrisColor", type="FLOAT_COLOR", domain="POINT")

    t_flat = T.ravel()
    tc_flat = tc.ravel()
    crypt_flat = crypt_field.ravel()
    ridge_norm = np.clip((radial_ridges.ravel() / 0.00012) * 0.5 + 0.5, 0.0, 1.0)
    furrow_flat = np.clip(-furrows.ravel() / 0.000046, 0.0, 1.0)

    het = 0.5 + 0.5 * _fbm_polar(T, PHI, rng, octaves=3, base_ang_freq=5.0, base_rad_freq=2.0).ravel()

    near_coll = np.exp(-((t_flat - tc_flat) / 0.14) ** 2)
    pupillary_zone = np.clip(1.0 - t_flat / np.maximum(tc_flat, 0.18), 0.0, 1.0)
    # Smooth, deep darkening toward the rim starting at t=0.54 -> almost black by t=0.82..1.0!
    limbal_dark = np.clip((t_flat - 0.54) / 0.28, 0.0, 1.0) ** 1.40

    # Higher physical collagen reflectance in bright glacial-blue ridges so refracted caustic blazes (zero emission!)
    r_c = 0.012 + 0.085 * (ridge_norm ** 1.4) + 0.22 * near_coll * (0.4 + 0.6 * ridge_norm) + 0.065 * pupillary_zone
    g_c = 0.075 + 0.280 * (ridge_norm ** 1.2) + 0.42 * near_coll * (0.4 + 0.6 * ridge_norm) + 0.165 * pupillary_zone + 0.025 * het
    b_c = 0.240 + 0.460 * (ridge_norm ** 1.05) + 0.50 * near_coll * (0.4 + 0.6 * ridge_norm) + 0.250 * pupillary_zone

    # Deep dark indigo inside Fuchs' crypt crevasses (dramatic glacier depth contrast!)
    crevasse_att = np.clip(1.0 - 0.93 * (crypt_flat ** 0.78), 0.03, 1.0)
    furrow_att = 1.0 - 0.24 * furrow_flat
    rim_att = np.clip(1.0 - 0.988 * limbal_dark, 0.006, 1.0)

    att = crevasse_att * furrow_att * rim_att
    r_c = np.clip(r_c * att * (1.0 - 0.45 * crypt_flat), 0.001, 0.85)
    g_c = np.clip(g_c * att * (1.0 - 0.22 * crypt_flat), 0.002, 0.92)
    b_c = np.clip(b_c * att, 0.005, 0.98)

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

    # Submerged collagen optics: virtually zero specular glare, rich Rayleigh-blue SSS!
    bsdf.subsurface_method = "BURLEY"
    bsdf.inputs["Subsurface Weight"].default_value = 0.38
    bsdf.inputs["Subsurface Scale"].default_value = 0.00045
    bsdf.inputs["Subsurface Radius"].default_value = (0.14, 0.52, 1.0)
    bsdf.inputs["Roughness"].default_value = 0.74
    bsdf.inputs["Specular IOR Level"].default_value = 0.02
    bsdf.inputs["Sheen Weight"].default_value = 0.0

    # Micro fibrous tissue grain bump
    tc_node = nt.nodes.new("ShaderNodeTexCoord")
    noise = nt.nodes.new("ShaderNodeTexNoise")
    noise.inputs["Scale"].default_value = 2400.0
    noise.inputs["Detail"].default_value = 8.0
    noise.inputs["Roughness"].default_value = 0.65
    nt.links.new(tc_node.outputs["Object"], noise.inputs["Vector"])
    bump = nt.nodes.new("ShaderNodeBump")
    bump.inputs["Strength"].default_value = 0.25
    bump.inputs["Distance"].default_value = 0.00003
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
    """Build ultra-fine, densely combed, crypt-deflected 3D collagen fibres with occasional gossamer bridges across crypts."""
    strand_points = []
    strand_radii = []

    for i in range(n_strands):
        # Natural uneven bundle clustering (real collagen trabeculae gather in sinewy streams!)
        base_phi = (2.0 * math.pi * i / n_strands) + rng.uniform(-0.018, 0.018)
        base_phi += 0.024 * math.sin(13.0 * base_phi + 0.5) + 0.015 * math.cos(23.0 * base_phi + 1.9)

        tc = float(collarette_t_at(np.array([base_phi]))[0])
        if is_collarette_crown:
            # Fine pale anterior ice fibres concentrated around pupillary zone, jagged collarette & mid ciliary ridges
            if rng.random() < 0.35:
                # Inner pupillary fine fibres reaching right to the crenulated pupil ruff!
                t0 = rng.uniform(0.012, 0.08)
                t1 = min(0.62, tc + rng.uniform(0.04, 0.24))
            else:
                t0 = max(0.06, tc + rng.uniform(-0.10, 0.06))
                t1 = min(0.84, tc + rng.uniform(0.16, 0.48))
        else:
            t0 = rng.uniform(*t_start_range)
            t1 = rng.uniform(*t_end_range)
            if t1 <= t0 + 0.12:
                t1 = min(0.92, t0 + rng.uniform(0.18, 0.42))

        n_pts = 18
        ts = np.linspace(t0, t1, n_pts)
        # Gentle organic sinuous radial flow (NOT wild sideways twigs!)
        wiggle_freq = rng.uniform(1.0, 2.2)
        wiggle_amp = rng.uniform(0.006, 0.020)
        wiggle_phase = rng.uniform(0.0, 2.0 * math.pi)
        drift = rng.uniform(-0.026, 0.026)

        phis_raw = base_phi + drift * (ts - t0) + wiggle_amp * np.sin(
            wiggle_freq * math.pi * (ts - t0) / max(t1 - t0, 0.1) + wiggle_phase
        )

        # Most strands flow gracefully AROUND crypt openings; a minority bridge straight across the dark abyss!
        is_bridge = rng.random() < bridge_prob
        if is_bridge:
            phis = phis_raw
        else:
            phis = phis_raw + evaluate_crypt_deflection(ts, phis_raw, crypts)

        xs, ys = iris_xy_from_polar(ts, phis)

        tc_arr = collarette_t_at(phis)
        z_cone = 0.00024 * (1.0 - ts) ** 1.25 - 0.00028 * (ts ** 2.0)
        coll_arch = (0.00020 if is_collarette_crown else 0.00014) * np.exp(-((ts - tc_arr) / 0.065) ** 2)
        z_weave = rng.uniform(0.000018, 0.000055) * np.sin(
            rng.uniform(1.8, 3.8) * math.pi * np.linspace(0, 1, n_pts) + rng.uniform(0, 6.28)
        )
        u_norm = np.linspace(0.0, 1.0, n_pts)
        tip_tuck = -0.00016 * ((1.0 - np.sin(u_norm * math.pi)) ** 2.0)
        c_val = evaluate_crypt_field(ts, phis, crypts)
        # Bridges stay elevated over crypts casting sharp shadows down into the crevasse!
        bridge_dip = (-0.00005 if is_bridge else -0.00022) * c_val

        zs = IRIS_BASE_Z + z_layer_offset + z_cone + coll_arch + z_weave + tip_tuck + bridge_dip

        r_mid = rng.uniform(*radius_range)
        # Organic fibrous bundle swell & pinch along each strand (kills cylindrical CAD-tube uniformity!)
        swell = 0.80 + 0.28 * np.sin(rng.uniform(3.0, 6.5) * math.pi * u_norm + rng.uniform(0.0, 6.28))
        swell += rng.normal(0.0, 0.09, size=n_pts)
        swell = np.clip(swell, 0.52, 1.38)
        r_prof = r_mid * swell * (0.20 + 0.80 * (np.sin(u_norm * math.pi) ** 0.55))
        if is_collarette_crown:
            r_prof *= (0.70 + 0.62 * np.exp(-((ts - tc_arr) / 0.075) ** 2))

        strand_points.append(np.stack([xs, ys, zs], axis=-1).astype(np.float32))
        strand_radii.append(r_prof.astype(np.float32))

        # Subtle narrow-angle anatomical Y-forking (15-28 deg organic collagen split)
        if rng.random() < branch_prob:
            fork_idx = int(rng.integers(4, n_pts - 5))
            t_f0 = ts[fork_idx]
            t_f1 = min(0.88, t_f0 + rng.uniform(0.12, 0.32))
            if t_f1 > t_f0 + 0.08:
                n_f = 11
                t_f = np.linspace(t_f0, t_f1, n_f)
                fork_dir = rng.choice([-1.0, 1.0]) * rng.uniform(0.016, 0.044)
                phi_f = phis[fork_idx] + fork_dir * ((t_f - t_f0) / max(t_f1 - t_f0, 0.1)) ** 0.85
                if not is_bridge:
                    phi_f = phi_f + 0.4 * evaluate_crypt_deflection(t_f, phi_f, crypts)
                xf, yf = iris_xy_from_polar(t_f, phi_f)
                xf[0], yf[0] = xs[fork_idx], ys[fork_idx]
                u_f = np.linspace(0.0, 1.0, n_f)
                z_f_cone = 0.00024 * (1.0 - t_f) ** 1.25 - 0.00028 * (t_f ** 2.0)
                z_f = IRIS_BASE_Z + z_layer_offset - 0.00002 + z_f_cone - 0.00014 * (u_f ** 1.9)
                z_f = z_f * (1.0 - (1.0 - u_f) ** 2) + zs[fork_idx] * ((1.0 - u_f) ** 2)
                rf = (r_prof[fork_idx] * 0.72) * (1.0 - 0.78 * (u_f ** 1.15))
                strand_points.append(np.stack([xf, yf, z_f], axis=-1).astype(np.float32))
                strand_radii.append(rf.astype(np.float32))

    # Woven oblique trabecular collarette convergences (NO floating circumferential wire fence!):
    # Short diagonal branching strands (20-48 deg from radial) woven right inside the collarette & crypt-rim depth!
    if is_collarette_crown:
        n_oblique = 140
        for k in range(n_oblique):
            phi_0 = rng.uniform(0.0, 2.0 * math.pi)
            tc0 = float(collarette_t_at(np.array([phi_0]))[0])
            t_start = float(np.clip(tc0 + rng.uniform(-0.11, 0.03), 0.12, 0.50))
            t_end = float(np.clip(t_start + rng.uniform(0.07, 0.17), 0.20, 0.64))
            side = float(rng.choice([-1.0, 1.0]))
            d_phi = side * rng.uniform(0.032, 0.078)
            n_o = 11
            u_o = np.linspace(0.0, 1.0, n_o)
            ts_o = np.linspace(t_start, t_end, n_o) + rng.uniform(-0.010, 0.010) * np.sin(u_o * math.pi)
            phis_o = phi_0 + d_phi * (u_o ** rng.uniform(0.8, 1.25)) + rng.uniform(-0.008, 0.008) * np.sin(2.0 * math.pi * u_o)
            xs_o, ys_o = iris_xy_from_polar(ts_o, phis_o)
            tc_o = collarette_t_at(phis_o)
            z_cone = 0.00024 * (1.0 - ts_o) ** 1.25 - 0.00028 * (ts_o ** 2.0)
            coll_arch = 0.00018 * np.exp(-((ts_o - tc_o) / 0.068) ** 2)
            # Woven right at the radial trabeculae Z-level, tucking gently into the stroma at both ends!
            zs_o = IRIS_BASE_Z + z_layer_offset - 0.00001 + z_cone + coll_arch - 0.00013 * ((1.0 - np.sin(u_o * math.pi)) ** 1.8)
            r_o = rng.uniform(0.000007, 0.000018) * (0.20 + 0.80 * (np.sin(u_o * math.pi) ** 0.65))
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


def _create_trabeculae_material(name: str, stops, sss_weight=0.50, roughness=0.62):
    """Submerged translucent glacier-ice collagen strand shader with fibrous 3D micro-bump & organic mineral variegation."""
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

    # High-frequency 3D fibrous collagen micro-noise (kills smooth plastic tube shading at 100% 4K pixels!)
    f_noise = nt.nodes.new("ShaderNodeTexNoise")
    f_noise.inputs["Scale"].default_value = 2400.0
    f_noise.inputs["Detail"].default_value = 6.0
    f_noise.inputs["Roughness"].default_value = 0.72
    nt.links.new(tc.outputs["Object"], f_noise.inputs["Vector"])

    f_bump = nt.nodes.new("ShaderNodeBump")
    f_bump.inputs["Strength"].default_value = 0.36
    f_bump.inputs["Distance"].default_value = 0.000018
    nt.links.new(f_noise.outputs["Fac"], f_bump.inputs["Height"])
    nt.links.new(f_bump.outputs["Normal"], bsdf.inputs["Normal"])

    # Per-strand + 3D spatial micro-mottling so trabeculae read as organic translucent ice/collagen tissue!
    hair_info = nt.nodes.new("ShaderNodeHairInfo")
    mottle_mix = nt.nodes.new("ShaderNodeMix")
    mottle_mix.data_type = "FLOAT"
    mottle_mix.inputs["Factor"].default_value = 0.42
    nt.links.new(hair_info.outputs["Random"], mottle_mix.inputs["A"])
    nt.links.new(f_noise.outputs["Fac"], mottle_mix.inputs["B"])

    val_map = nt.nodes.new("ShaderNodeMapRange")
    val_map.inputs["From Min"].default_value = 0.15
    val_map.inputs["From Max"].default_value = 0.85
    val_map.inputs["To Min"].default_value = 0.54
    val_map.inputs["To Max"].default_value = 1.22
    val_map.clamp = True
    nt.links.new(mottle_mix.outputs["Result"], val_map.inputs["Value"])

    hsv = nt.nodes.new("ShaderNodeHueSaturation")
    nt.links.new(ramp.outputs["Color"], hsv.inputs["Color"])
    nt.links.new(val_map.outputs["Result"], hsv.inputs["Value"])
    nt.links.new(hsv.outputs["Color"], bsdf.inputs["Base Color"])

    bsdf.subsurface_method = "BURLEY"
    bsdf.inputs["Subsurface Weight"].default_value = sss_weight
    bsdf.inputs["Subsurface Scale"].default_value = 0.00028
    bsdf.inputs["Subsurface Radius"].default_value = (0.16, 0.58, 1.0)
    bsdf.inputs["Roughness"].default_value = roughness
    bsdf.inputs["Specular IOR Level"].default_value = 0.02  # Submerged in aqueous humor!
    bsdf.inputs["Sheen Weight"].default_value = 0.0

    # Physical wet collagen / glacier-ice translucency for shadow & MNEE caustic rays:
    out = nt.nodes["Material Output"]
    lp = nt.nodes.new("ShaderNodeLightPath")
    transp = nt.nodes.new("ShaderNodeBsdfTransparent")
    transp.inputs["Color"].default_value = (0.48, 0.78, 0.96, 1.0)

    sh_mix = nt.nodes.new("ShaderNodeMixShader")
    sh_mix.inputs["Fac"].default_value = 0.72
    nt.links.new(bsdf.outputs["BSDF"], sh_mix.inputs[1])
    nt.links.new(transp.outputs["BSDF"], sh_mix.inputs[2])

    final_mix = nt.nodes.new("ShaderNodeMixShader")
    nt.links.new(lp.outputs["Is Shadow Ray"], final_mix.inputs["Fac"])
    nt.links.new(bsdf.outputs["BSDF"], final_mix.inputs[1])
    nt.links.new(sh_mix.outputs["Shader"], final_mix.inputs[2])
    nt.links.new(final_mix.outputs["Shader"], out.inputs["Surface"])
    return mat


def build_iris(scene, parent_collection=None, seed=MASTER_SEED):
    """Build complete multi-layered 3D glacier-ice iris assembly (v3 — organic fibrous trabeculae)."""
    rng = np.random.default_rng(seed)

    iris_col = bpy.data.collections.new("IrisAssembly")
    if parent_collection is None:
        scene.collection.children.link(iris_col)
    else:
        parent_collection.children.link(iris_col)

    crypts = _generate_crypts(rng, n_major=16, n_minor=26)

    back_obj = _create_pupil_chamber_and_backplate(iris_col)
    ruff_obj = _create_pupillary_ruff(iris_col)
    stroma_obj = _create_stroma_base(iris_col, crypts, rng)

    # Layer 2: ~1,280 dense, fine deep/mid glacial-sapphire trabeculae
    mid_mat = _create_trabeculae_material(
        "IrisTrabeculaeMidMat",
        stops=[
            (0.00, (0.24, 0.60, 0.88, 1.0)),   # pale ice-blue near pupil
            (0.32, (0.08, 0.44, 0.88, 1.0)),   # vivid intense glacial blue
            (0.62, (0.016, 0.14, 0.44, 1.0)),  # deep glacier crevasse cobalt
            (0.82, (0.001, 0.008, 0.026, 1.0)),# near-black peripheral rim
        ],
        sss_weight=0.58,
        roughness=0.64,
    )
    mid_fibres = _build_3d_fibre_curves(
        "IrisTrabeculaeMid",
        iris_col,
        crypts,
        rng,
        n_strands=1280,
        z_layer_offset=-0.00010,
        radius_range=(0.000010, 0.000023),
        t_start_range=(0.02, 0.26),
        t_end_range=(0.64, 0.94),
        branch_prob=0.40,
        bridge_prob=0.14,
        material=mid_mat,
        is_collarette_crown=False,
    )

    # Layer 3: ~820 ultra-fine anterior pale glacier-ice ridges & woven oblique collarette trabeculae
    top_mat = _create_trabeculae_material(
        "IrisFibresTopMat",
        stops=[
            (0.00, (0.56, 0.81, 0.95, 1.0)),   # pale frost ice near pupil
            (0.30, (0.68, 0.89, 0.98, 1.0)),   # luminous pale glacier ridge along ragged collarette
            (0.56, (0.14, 0.52, 0.92, 1.0)),   # burning intense glacial blue mid-ciliary
            (0.80, (0.003, 0.014, 0.045, 1.0)),# plunges into almost-black rim
        ],
        sss_weight=0.68,
        roughness=0.56,
    )
    top_fibres = _build_3d_fibre_curves(
        "IrisFibresTop",
        iris_col,
        crypts,
        rng,
        n_strands=820,
        z_layer_offset=0.00002,
        radius_range=(0.000007, 0.000016),
        t_start_range=(0.02, 0.32),
        t_end_range=(0.50, 0.83),
        branch_prob=0.35,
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
