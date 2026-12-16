"""Modular builder for the anatomical human sclera (24 mm eyeball, SSS, warmer corners, multi-depth branching capillaries).

Generates a deterministic procedural multi-depth capillary texture (superficial sharp capillaries + deep blurred episcleral vessels)
using pure Python/NumPy/PIL mathematical branching walks (zero external image generators).
"""
import math
import os
import bpy
import bmesh
import numpy as np
from mathutils import Vector
from constants import (
    CORNEA_CENTER_Z,
    CORNEA_LIMBUS_RADIUS,
    CORNEA_RADIUS,
    EYEBALL_RADIUS,
    MASTER_SEED,
    SCLERA_CENTER_Z,
)
from render_utils import orient_faces_outward

TEX_DIR = "/home/antigravity/raycoding1-collab/second-eye/assets/generated_maps"


def _box_blur_periodic_x(arr, radius=3, passes=3):
    """Fast separable Gaussian-like blur in pure NumPy (periodic along X/u, clamped along Y/v)."""
    out = arr.astype(np.float32, copy=True)
    k = 2 * radius + 1
    for _ in range(passes):
        # Periodic horizontal blur
        acc = np.zeros_like(out)
        for dx in range(-radius, radius + 1):
            acc += np.roll(out, dx, axis=1)
        out = acc / k
        # Clamped vertical blur
        pad = np.pad(out, ((radius, radius), (0, 0)), mode="edge")
        acc_y = np.zeros_like(out)
        for dy in range(k):
            acc_y += pad[dy : dy + out.shape[0], :]
        out = acc_y / k
    return out


def _linear_to_srgb(x):
    x = np.clip(x, 0.0, 1.0)
    return np.where(x <= 0.0031308, 12.92 * x, 1.055 * (np.maximum(x, 1e-8) ** (1.0 / 2.4)) - 0.055)


def _splat_vessel_segment(canvas, x0, y0, x1, y1, width, intensity):
    """Sub-pixel anti-aliased tapered capillary segment rasterizer in pure NumPy."""
    h, w = canvas.shape
    dist = math.hypot(x1 - x0, y1 - y0)
    steps = max(2, int(math.ceil(dist * 1.45)))
    rad = max(0.45, width * 0.5)
    irad = int(math.ceil(rad + 1.0))
    for s in range(steps + 1):
        t = s / steps
        cx = (x0 + (x1 - x0) * t) % w
        cy = y0 + (y1 - y0) * t
        if cy < -irad or cy >= h + irad:
            continue
        ix0, iy0 = int(round(cx)), int(round(cy))
        for dy in range(-irad, irad + 1):
            yy = iy0 + dy
            if yy < 0 or yy >= h:
                continue
            for dx in range(-irad, irad + 1):
                xx = (ix0 + dx) % w
                d = math.hypot((ix0 + dx) - cx, yy - cy)
                cov = max(0.0, min(1.0, (rad + 0.65 - d) / 1.05))
                if cov > 0.0:
                    val = intensity * cov
                    if val > canvas[yy, xx]:
                        canvas[yy, xx] = val


def _walk_connected_tree(canvas, fine_canvas, x0, y0, angle, length, width, intensity, rng, depth=0, max_depth=3, budget=None):
    """Strictly connected, smooth Murray's-Law tapering dichotomous conjunctival vascular tree.
    Gentle low-variance curvature strongly steered toward limbus -> ZERO polyline kinks or circular scribbles!
    """
    if budget is None:
        budget = [28]
    steps = max(18, int(length / 4.0))
    step_len = length / steps
    x, y = x0, y0
    ang = angle
    curv_bias = float(rng.normal(0.0, 0.018))
    phase = float(rng.uniform(0.0, 6.28))
    freq = float(rng.uniform(0.22, 0.48))
    target = fine_canvas if depth >= 2 else canvas
    for s in range(steps):
        frac = s / max(steps - 1, 1)
        # Strong gentle steering toward limbus (-pi/2) prevents looping back into circles!
        steer = -0.068 * math.sin(ang - (-math.pi * 0.5)) if depth <= 1 else -0.025 * math.sin(ang - (-math.pi * 0.5))
        ang += steer + curv_bias + float(rng.normal(0.0, 0.068)) + 0.055 * math.sin(s * freq + phase)
        curv_bias = curv_bias * 0.80 + float(rng.normal(0.0, 0.012))
        nx = x + math.cos(ang) * step_len
        ny = y + math.sin(ang) * step_len
        w_cur = max(0.55, width * (1.0 - 0.72 * (frac ** 0.85)))
        tip_fade = min(1.0, (1.0 - frac) / 0.25) ** 0.7
        i_cur = intensity * (0.35 + 0.65 * tip_fade)
        _splat_vessel_segment(target, x, y, nx, ny, w_cur, i_cur)
        x, y = nx, ny

        if y < canvas.shape[0] * 0.045:
            break

        branch_prob = 0.028 if depth == 0 else (0.022 if depth == 1 else 0.014)
        if depth < max_depth and budget[0] > 0 and 5 < s < steps - 5 and rng.random() < branch_prob:
            budget[0] -= 1
            side = float(rng.choice([-1.0, 1.0]))
            # Natural acute dichotomous bifurcation angle (22-48 deg)
            b_ang = ang + side * float(rng.uniform(0.38, 0.82))
            _walk_connected_tree(
                canvas,
                fine_canvas,
                x,
                y,
                b_ang,
                length * float(rng.uniform(0.45, 0.72)),
                max(0.60, width * 0.65),
                intensity * float(rng.uniform(0.74, 0.88)),
                rng,
                depth + 1,
                max_depth,
                budget,
            )


def _save_numpy_image_via_blender(arr_rgb_or_gray, filepath, is_gray=False, encode_srgb=False):
    """Save HxWx3 (or HxW) float32 [0..1] array to PNG cleanly with exact sRGB control (is_data=True)."""
    h, w = arr_rgb_or_gray.shape[:2]
    arr_clean = np.nan_to_num(arr_rgb_or_gray, nan=0.0, posinf=1.0, neginf=0.0)
    if encode_srgb:
        arr_clean = _linear_to_srgb(arr_clean)
    if is_gray:
        g = np.flipud(np.clip(arr_clean, 0.0, 1.0)).astype(np.float32)
        rgba = np.stack([g, g, g, np.ones_like(g)], axis=-1)
    else:
        rgb = np.flipud(np.clip(arr_clean, 0.0, 1.0)).astype(np.float32)
        rgba = np.concatenate([rgb, np.ones((h, w, 1), dtype=np.float32)], axis=-1)

    img = bpy.data.images.new(os.path.basename(filepath), width=w, height=h, alpha=False, is_data=True)
    img.pixels.foreach_set(rgba.ravel())
    img.filepath_raw = filepath
    img.file_format = "PNG"
    img.save()
    return img


def generate_sclera_textures(seed=MASTER_SEED + 101, force_regen=False):
    """Generate deterministic 4K (4096x2048, v8) smooth dichotomous sclera albedo & vessel/fold bump maps."""
    os.makedirs(TEX_DIR, exist_ok=True)
    albedo_path = os.path.join(TEX_DIR, "sclera_albedo_4k_v8.png")
    bump_path = os.path.join(TEX_DIR, "sclera_vessel_bump_4k_v8.png")
    if (not force_regen) and os.path.exists(albedo_path) and os.path.exists(bump_path):
        return albedo_path, bump_path

    w, h = 4096, 2048
    rng = np.random.default_rng(seed + 37)

    u_grid = np.linspace(0.0, 1.0, w, endpoint=False, dtype=np.float32)[None, :]
    v_uv = np.linspace(0.0, 1.0, h, dtype=np.float32)[:, None]
    v_grid = v_uv ** (1.0 / 0.55)
    phi = u_grid * (2.0 * math.pi)

    horiz_corner = np.cos(phi) ** 2
    nasal_bias = 0.5 * (1.0 - np.cos(phi))

    # Rich organic multi-scale translucent scleral & subconjunctival mottling (cool blue-grey depth + warm ivory + ochre pinguecula)
    mottle = (
        0.5
        + 0.22 * np.sin(7.0 * phi + 18.0 * v_grid + 0.5)
        + 0.18 * np.cos(15.0 * phi - 29.0 * v_grid + 2.1)
        + 0.14 * np.sin(33.0 * phi + 49.0 * v_grid + 1.3)
        + 0.10 * np.cos(67.0 * phi - 83.0 * v_grid + 0.4)
    ).astype(np.float32)
    amber_mottle = np.clip(
        0.46
        + 0.34 * np.sin(9.0 * phi + 31.0 * v_grid + 1.7) * np.cos(19.0 * phi - 39.0 * v_grid + 0.8)
        + 0.24 * np.sin(37.0 * phi + 73.0 * v_grid + 2.9)
        + 0.14 * np.cos(71.0 * phi - 107.0 * v_grid + 1.1),
        0.0,
        1.0,
    ).astype(np.float32)

    # Subtle cool translucent pearly off-white sclera linear reflectance (real human sclera is NEVER uniform beige!)
    base_r = 0.39 + 0.045 * mottle
    base_g = 0.385 + 0.040 * mottle
    base_b = 0.385 + 0.042 * mottle

    # Subtle irregular blue-grey episcleral translucent clouding near the limbus (gives real biological optical depth!)
    cool_cloud = np.clip(0.5 + 0.5 * np.sin(13.0 * phi - 23.0 * v_grid + 0.9) * np.cos(27.0 * phi + 41.0 * v_grid + 2.0), 0.0, 1.0)
    cloud_w = np.exp(-(((v_grid - 0.07) / 0.08) ** 2)) * cool_cloud * 0.22
    base_r = base_r * (1.0 - cloud_w) + 0.20 * cloud_w
    base_g = base_g * (1.0 - cloud_w) + 0.24 * cloud_w
    base_b = base_b * (1.0 - cloud_w) + 0.29 * cloud_w

    # Smooth organic smoky anatomical limbal transition (subtle non-periodic thickness variation — zero regular teeth!)
    limbal_n = 0.030 * (0.92 + 0.10 * cool_cloud + 0.06 * np.sin(3.0 * phi + 0.8) + 0.04 * np.sin(7.0 * phi + 2.3))
    limbal_w = np.exp(-((v_grid / np.maximum(limbal_n, 0.018)) ** 2))
    base_r = base_r * (1.0 - 0.80 * limbal_w) + 0.040 * (0.80 * limbal_w)
    base_g = base_g * (1.0 - 0.74 * limbal_w) + 0.065 * (0.74 * limbal_w)
    base_b = base_b * (1.0 - 0.64 * limbal_w) + 0.102 * (0.64 * limbal_w)

    # Organic blotchy yellowish-tan pinguecula thickening on nasal & temporal horizontal quadrants (like real macro ref!)
    ping_w = np.exp(-(((v_grid - 0.12) / 0.085) ** 2)) * (0.35 + 0.65 * (horiz_corner ** 1.4)) * (amber_mottle ** 1.35) * 0.52
    base_r = base_r * (1.0 - ping_w) + 0.39 * ping_w
    base_g = base_g * (1.0 - ping_w) + 0.25 * ping_w
    base_b = base_b * (1.0 - ping_w) + 0.14 * ping_w

    # Natural warmer vascularized blush toward far nasal/temporal corners
    corner_w = np.clip((v_grid - 0.07) / 0.38, 0.0, 1.0) * (0.30 + 0.70 * horiz_corner) * (0.85 + 0.30 * nasal_bias)
    base_r = base_r * (1.0 - 0.38 * corner_w) + 0.42 * (0.38 * corner_w)
    base_g = base_g * (1.0 - 0.38 * corner_w) + 0.19 * (0.38 * corner_w)
    base_b = base_b * (1.0 - 0.38 * corner_w) + 0.18 * (0.38 * corner_w)

    # Layer A: Deep softly blurred dusky violet-grey episcleral root vessels (originating strictly off-screen at y > 0.50h)
    deep_mask = np.zeros((h, w), dtype=np.float32)
    deep_fine = np.zeros((h, w), dtype=np.float32)
    for _ in range(36):
        u0 = ((0.0 if rng.random() < 0.5 else 0.5) + float(rng.normal(0.0, 0.11))) if rng.random() < 0.86 else float(rng.uniform(0, 1))
        x0 = (u0 % 1.0) * w
        y0 = float(rng.uniform(0.48, 0.76)) * h
        ang = -math.pi * 0.5 + float(rng.normal(0.0, 0.32))
        _walk_connected_tree(deep_mask, deep_fine, x0, y0, ang, float(rng.uniform(520, 1120)), float(rng.uniform(5.2, 8.4)), 0.52, rng, 0, 2, [18])
    deep_mask = _box_blur_periodic_x(np.maximum(deep_mask, deep_fine), radius=6, passes=3)

    # Layer B & C: Rich dichotomous branching conjunctival capillary arbors originating from nasal & temporal corners
    # Reaching organically across the visible temporal & nasal sclera right up to the perilimbal arcade!
    mid_mask = np.zeros((h, w), dtype=np.float32)
    fine_mask = np.zeros((h, w), dtype=np.float32)
    for _ in range(72):
        u0 = ((0.0 if rng.random() < 0.50 else 0.5) + float(rng.normal(0.0, 0.10))) if rng.random() < 0.88 else float(rng.uniform(0, 1))
        x0 = (u0 % 1.0) * w
        y0 = float(rng.uniform(0.42, 0.72)) * h
        ang = -math.pi * 0.5 + float(rng.normal(0.0, 0.38))
        _walk_connected_tree(
            mid_mask,
            fine_mask,
            x0,
            y0,
            ang,
            float(rng.uniform(680, 1380)),
            float(rng.uniform(3.2, 5.4)),
            float(rng.uniform(0.58, 0.90)),
            rng,
            0,
            3,
            [36],
        )

    fade = np.clip((v_grid - 0.015) / 0.025, 0.0, 1.0).astype(np.float32)
    deep_mask = np.clip(deep_mask * fade, 0.0, 0.38)
    mid_mask = np.clip(mid_mask * fade, 0.0, 0.78)
    fine_mask = np.clip(fine_mask * fade, 0.0, 0.68)

    # Natural muted translucent blood colors (dusky plum-violet deep -> venous crimson -> delicate arterial red)
    r_out = base_r * (1.0 - deep_mask) + 0.22 * deep_mask
    g_out = base_g * (1.0 - deep_mask) + 0.11 * deep_mask
    b_out = base_b * (1.0 - deep_mask) + 0.20 * deep_mask

    r_out = r_out * (1.0 - mid_mask) + 0.28 * mid_mask
    g_out = g_out * (1.0 - mid_mask) + 0.032 * mid_mask
    b_out = b_out * (1.0 - mid_mask) + 0.042 * mid_mask

    r_out = r_out * (1.0 - fine_mask) + 0.38 * fine_mask
    g_out = g_out * (1.0 - fine_mask) + 0.048 * fine_mask
    b_out = b_out * (1.0 - fine_mask) + 0.055 * fine_mask

    rgb = np.stack([r_out, g_out, b_out], axis=-1).astype(np.float32)

    # Conjunctival relief bump: raised vessels + pinguecula elevation + subtle concentric conjunctival micro-folds!
    conj_folds = (0.5 + 0.5 * np.sin(58.0 * v_grid + 2.5 * np.sin(11.0 * phi) + 1.4 * amber_mottle)) * np.clip((v_grid - 0.02) / 0.15, 0.0, 1.0)
    bump = np.clip(0.95 * mid_mask + 0.72 * fine_mask + 0.48 * ping_w + 0.22 * conj_folds, 0.0, 1.0).astype(np.float32)

    _save_numpy_image_via_blender(rgb, albedo_path, is_gray=False, encode_srgb=True)
    _save_numpy_image_via_blender(bump, bump_path, is_gray=True, encode_srgb=False)
    return albedo_path, bump_path


def build_sclera(scene, parent_collection=None, seed=MASTER_SEED + 101):
    """Build anatomically closed 24 mm sclera eyeball shell with anterior-dense zero-seam UV, crisp vessels & bumpy wet conjunctiva."""
    albedo_path, bump_path = generate_sclera_textures(seed=seed)

    col = bpy.data.collections.new("ScleraAssembly")
    if parent_collection is None:
        scene.collection.children.link(col)
    else:
        parent_collection.children.link(col)

    u_seg = 192
    v_seg = 76
    r_eye = EYEBALL_RADIUS
    z_c = SCLERA_CENTER_Z

    from build_cornea import smax_c2
    r_feath_in = 0.00535
    r_feath_out = 0.00675
    n_bevel = 18
    theta_in = math.asin(r_feath_in / r_eye)
    theta_min = math.asin(r_feath_out / r_eye)
    theta_max = math.pi * 0.96

    bm = bmesh.new()
    uv_layer = bm.loops.layers.uv.new("UVMap")

    rings = []
    ring_vs = []
    for ib in range(n_bevel):
        fb = ib / n_bevel
        r = r_feath_in + fb * (r_feath_out - r_feath_in)
        z_cornea = CORNEA_CENTER_Z + math.sqrt(max(CORNEA_RADIUS**2 - r**2, 1e-9))
        z_sclera = z_c + math.sqrt(max(r_eye**2 - r**2, 1e-9))
        z = smax_c2(z_cornea, z_sclera, k=0.00042) + 0.000045 * (1.0 - fb)
        th = math.asin(min(r / r_eye, 0.9999))
        v_phys = max(0.0, (th - theta_in) / (theta_max - theta_in))
        ring_vs.append(v_phys ** 0.55)
        ring = []
        for iu in range(u_seg):
            phi = 2.0 * math.pi * iu / u_seg
            ring.append(bm.verts.new((r * math.cos(phi), r * math.sin(phi), z)))
        rings.append(ring)

    for iv in range(v_seg + 1):
        f = iv / v_seg
        t = theta_min + f * (theta_max - theta_min)
        r = r_eye * math.sin(t)
        z = z_c + r_eye * math.cos(t)
        v_phys = max(0.0, (t - theta_in) / (theta_max - theta_in))
        ring_vs.append(v_phys ** 0.55)
        ring = []
        for iu in range(u_seg):
            phi = 2.0 * math.pi * iu / u_seg
            ring.append(bm.verts.new((r * math.cos(phi), r * math.sin(phi), z)))
        rings.append(ring)

    back_pole = bm.verts.new((0.0, 0.0, z_c - r_eye))
    total_rings = len(rings) - 1
    for ir in range(total_rings):
        r0, r1 = rings[ir], rings[ir + 1]
        v0 = ring_vs[ir]
        v1 = ring_vs[ir + 1]
        for iu in range(u_seg):
            jn = (iu + 1) % u_seg
            u0 = iu / u_seg
            u1 = (iu + 1) / u_seg
            face = bm.faces.new((r0[iu], r1[iu], r1[jn], r0[jn]))
            uvs = [(u0, 1.0 - v0), (u0, 1.0 - v1), (u1, 1.0 - v1), (u1, 1.0 - v0)]
            for loop, uv in zip(face.loops, uvs):
                loop[uv_layer].uv = uv

    last_ring = rings[-1]
    for iu in range(u_seg):
        jn = (iu + 1) % u_seg
        bm.faces.new((last_ring[iu], back_pole, last_ring[jn]))

    orient_faces_outward(bm, Vector((0.0, 0.0, z_c)))
    mesh = bpy.data.meshes.new("ScleraMesh")
    bm.to_mesh(mesh)
    bm.free()

    obj = bpy.data.objects.new("Sclera", mesh)
    col.objects.link(obj)
    for p in obj.data.polygons:
        p.use_smooth = True

    mat = bpy.data.materials.new("ScleraMat")
    mat.use_nodes = True
    nt = mat.node_tree
    bsdf = nt.nodes["Principled BSDF"]
    out = nt.nodes["Material Output"]

    albedo_img = bpy.data.images.load(albedo_path, check_existing=True)
    albedo_img.colorspace_settings.name = "sRGB"
    tex_alb = nt.nodes.new("ShaderNodeTexImage")
    tex_alb.image = albedo_img

    bump_img = bpy.data.images.load(bump_path, check_existing=True)
    bump_img.colorspace_settings.name = "Non-Color"
    tex_bmp = nt.nodes.new("ShaderNodeTexImage")
    tex_bmp.image = bump_img

    scl_hsv = nt.nodes.new("ShaderNodeHueSaturation")
    scl_hsv.inputs["Saturation"].default_value = 0.56
    scl_hsv.inputs["Value"].default_value = 1.06
    nt.links.new(tex_alb.outputs["Color"], scl_hsv.inputs["Color"])
    nt.links.new(scl_hsv.outputs["Color"], bsdf.inputs["Base Color"])

    bsdf.subsurface_method = "BURLEY"
    sss_mod = nt.nodes.new("ShaderNodeMapRange")
    sss_mod.inputs["From Min"].default_value = 0.0
    sss_mod.inputs["From Max"].default_value = 0.45
    sss_mod.inputs["To Min"].default_value = 0.28
    sss_mod.inputs["To Max"].default_value = 0.02
    sss_mod.clamp = True
    nt.links.new(tex_bmp.outputs["Color"], sss_mod.inputs["Value"])
    nt.links.new(sss_mod.outputs["Result"], bsdf.inputs["Subsurface Weight"])
    bsdf.inputs["Subsurface Scale"].default_value = 0.00025
    bsdf.inputs["Subsurface Radius"].default_value = (1.0, 0.36, 0.24)
    bsdf.inputs["Roughness"].default_value = 0.24
    bsdf.inputs["Specular IOR Level"].default_value = 0.32
    bsdf.inputs["Coat Weight"].default_value = 1.0
    bsdf.inputs["Coat Roughness"].default_value = 0.042
    bsdf.inputs["Coat IOR"].default_value = 1.376

    tc = nt.nodes.new("ShaderNodeTexCoord")

    c_macro = nt.nodes.new("ShaderNodeTexNoise")
    c_macro.inputs["Scale"].default_value = 480.0
    c_macro.inputs["Detail"].default_value = 5.0
    c_macro.inputs["Roughness"].default_value = 0.60
    nt.links.new(tc.outputs["Object"], c_macro.inputs["Vector"])

    c_micro = nt.nodes.new("ShaderNodeTexNoise")
    c_micro.inputs["Scale"].default_value = 1850.0
    c_micro.inputs["Detail"].default_value = 5.0
    c_micro.inputs["Roughness"].default_value = 0.64
    nt.links.new(tc.outputs["Object"], c_micro.inputs["Vector"])

    c_mix = nt.nodes.new("ShaderNodeMix")
    c_mix.data_type = "FLOAT"
    c_mix.inputs["Factor"].default_value = 0.40
    nt.links.new(c_macro.outputs["Fac"], c_mix.inputs["A"])
    nt.links.new(c_micro.outputs["Fac"], c_mix.inputs["B"])

    v_add = nt.nodes.new("ShaderNodeMath")
    v_add.operation = "ADD"
    nt.links.new(c_mix.outputs["Result"], v_add.inputs[0])
    v_mul = nt.nodes.new("ShaderNodeMath")
    v_mul.operation = "MULTIPLY"
    v_mul.inputs[1].default_value = 0.95
    nt.links.new(tex_bmp.outputs["Color"], v_mul.inputs[0])
    nt.links.new(v_mul.outputs["Value"], v_add.inputs[1])

    bump_v = nt.nodes.new("ShaderNodeBump")
    bump_v.inputs["Strength"].default_value = 0.68
    bump_v.inputs["Distance"].default_value = 0.00010
    nt.links.new(v_add.outputs["Value"], bump_v.inputs["Height"])
    nt.links.new(bump_v.outputs["Normal"], bsdf.inputs["Normal"])

    coat_bump = nt.nodes.new("ShaderNodeBump")
    coat_bump.inputs["Strength"].default_value = 0.85
    coat_bump.inputs["Distance"].default_value = 0.00024
    nt.links.new(v_add.outputs["Value"], coat_bump.inputs["Height"])
    nt.links.new(coat_bump.outputs["Normal"], bsdf.inputs["Coat Normal"])

    # Organic smoky anatomical limbal alpha feather across r = 5.38 -> 6.18 mm
    sep = nt.nodes.new("ShaderNodeSeparateXYZ")
    nt.links.new(tc.outputs["Object"], sep.inputs["Vector"])
    comb = nt.nodes.new("ShaderNodeCombineXYZ")
    nt.links.new(sep.outputs["X"], comb.inputs["X"])
    nt.links.new(sep.outputs["Y"], comb.inputs["Y"])
    vlen = nt.nodes.new("ShaderNodeVectorMath")
    vlen.operation = "LENGTH"
    nt.links.new(comb.outputs["Vector"], vlen.inputs[0])

    l_noise = nt.nodes.new("ShaderNodeTexNoise")
    l_noise.inputs["Scale"].default_value = 340.0
    l_noise.inputs["Detail"].default_value = 6.0
    nt.links.new(tc.outputs["Object"], l_noise.inputs["Vector"])
    ln_sub = nt.nodes.new("ShaderNodeMath")
    ln_sub.operation = "SUBTRACT"
    ln_sub.inputs[1].default_value = 0.5
    nt.links.new(l_noise.outputs["Fac"], ln_sub.inputs[0])
    ln_mul = nt.nodes.new("ShaderNodeMath")
    ln_mul.operation = "MULTIPLY"
    ln_mul.inputs[1].default_value = 0.00032
    nt.links.new(ln_sub.outputs["Value"], ln_mul.inputs[0])
    r_j = nt.nodes.new("ShaderNodeMath")
    r_j.operation = "ADD"
    nt.links.new(vlen.outputs["Value"], r_j.inputs[0])
    nt.links.new(ln_mul.outputs["Value"], r_j.inputs[1])

    is_front = nt.nodes.new("ShaderNodeMapRange")
    is_front.inputs["From Min"].default_value = 0.00556
    is_front.inputs["From Max"].default_value = 0.00604
    is_front.interpolation_type = "SMOOTHERSTEP"
    is_front.clamp = True
    nt.links.new(r_j.outputs["Value"], is_front.inputs["Value"])

    z_back = nt.nodes.new("ShaderNodeMath")
    z_back.operation = "LESS_THAN"
    z_back.inputs[1].default_value = -0.002
    nt.links.new(sep.outputs["Z"], z_back.inputs[0])
    opa_cam = nt.nodes.new("ShaderNodeMath")
    opa_cam.operation = "MAXIMUM"
    nt.links.new(is_front.outputs["Result"], opa_cam.inputs[0])
    nt.links.new(z_back.outputs["Value"], opa_cam.inputs[1])

    # Keep the translucent limbal bevel (r < 6.08 mm) transparent to shadow/MNEE rays so peripheral iris illumination is unblocked!
    lp = nt.nodes.new("ShaderNodeLightPath")
    is_opaque_zone = nt.nodes.new("ShaderNodeMapRange")
    is_opaque_zone.inputs["From Min"].default_value = 0.00605
    is_opaque_zone.inputs["From Max"].default_value = 0.00615
    is_opaque_zone.clamp = True
    nt.links.new(vlen.outputs["Value"], is_opaque_zone.inputs["Value"])
    opa_shd = nt.nodes.new("ShaderNodeMath")
    opa_shd.operation = "MAXIMUM"
    nt.links.new(is_opaque_zone.outputs["Result"], opa_shd.inputs[0])
    nt.links.new(z_back.outputs["Value"], opa_shd.inputs[1])

    opa_mix = nt.nodes.new("ShaderNodeMix")
    opa_mix.data_type = "FLOAT"
    nt.links.new(lp.outputs["Is Shadow Ray"], opa_mix.inputs["Factor"])
    nt.links.new(opa_cam.outputs["Value"], opa_mix.inputs["A"])
    nt.links.new(opa_shd.outputs["Value"], opa_mix.inputs["B"])

    transp = nt.nodes.new("ShaderNodeBsdfTransparent")
    mix_sh = nt.nodes.new("ShaderNodeMixShader")
    nt.links.new(opa_mix.outputs["Result"], mix_sh.inputs["Fac"])
    nt.links.new(transp.outputs["BSDF"], mix_sh.inputs["1"] if "1" in mix_sh.inputs else mix_sh.inputs[1])
    nt.links.new(bsdf.outputs["BSDF"], mix_sh.inputs["2"] if "2" in mix_sh.inputs else mix_sh.inputs[2])
    nt.links.new(mix_sh.outputs["Shader"], out.inputs["Surface"])

    obj.data.materials.append(mat)
    return {
        "collection": col,
        "sclera": obj,
        "albedo_path": albedo_path,
        "bump_path": bump_path,
    }
