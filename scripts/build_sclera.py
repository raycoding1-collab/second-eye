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


def _splat_vessel_segment(canvas, x0, y0, x1, y1, width, intensity):
    """Sub-pixel anti-aliased tapered capillary segment rasterizer in pure NumPy."""
    h, w = canvas.shape
    dist = math.hypot(x1 - x0, y1 - y0)
    steps = max(2, int(math.ceil(dist * 1.4)))
    rad = max(0.6, width * 0.5)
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
                cov = max(0.0, min(1.0, (rad + 0.7 - d) / 1.15))
                if cov > 0.0:
                    val = intensity * cov
                    if val > canvas[yy, xx]:
                        canvas[yy, xx] = val


def _walk_branching_vessel(canvas, x0, y0, angle, length, width, intensity, rng, depth=0, max_depth=3):
    """Recursive organic tortuous capillary walk with sub-pixel anti-aliased splatting."""
    steps = max(8, int(length / 5.5))
    step_len = length / steps
    x, y = x0, y0
    ang = angle
    for s in range(steps):
        frac = s / max(steps - 1, 1)
        ang += float(rng.normal(0.0, 0.21)) + 0.07 * math.sin(s * 0.75 + depth)
        nx = x + math.cos(ang) * step_len
        ny = y + math.sin(ang) * step_len
        w_cur = max(0.55, width * (1.0 - 0.65 * frac))
        i_cur = intensity * (1.0 - 0.35 * frac)
        _splat_vessel_segment(canvas, x, y, nx, ny, w_cur, i_cur)
        x, y = nx, ny

        if depth < max_depth and 3 < s < steps - 3 and rng.random() < 0.095:
            side = float(rng.choice([-1.0, 1.0]))
            b_ang = ang + side * float(rng.uniform(0.32, 0.78))
            _walk_branching_vessel(
                canvas, x, y, b_ang,
                length * float(rng.uniform(0.38, 0.66)),
                max(0.65, width * 0.66),
                intensity * 0.82,
                rng, depth + 1, max_depth,
            )


def _save_numpy_image_via_blender(arr_rgb_or_gray, filepath, is_gray=False):
    """Save HxWx3 (or HxW) float32 [0..1] array to PNG cleanly via Blender's native image I/O."""
    h, w = arr_rgb_or_gray.shape[:2]
    # Blender image buffers are bottom-up (row 0 = bottom), so flip vertically on write
    if is_gray:
        g = np.flipud(np.clip(arr_rgb_or_gray, 0.0, 1.0)).astype(np.float32)
        rgba = np.stack([g, g, g, np.ones_like(g)], axis=-1)
    else:
        rgb = np.flipud(np.clip(arr_rgb_or_gray, 0.0, 1.0)).astype(np.float32)
        rgba = np.concatenate([rgb, np.ones((h, w, 1), dtype=np.float32)], axis=-1)

    img = bpy.data.images.new(os.path.basename(filepath), width=w, height=h, alpha=False)
    img.pixels.foreach_set(rgba.ravel())
    img.filepath_raw = filepath
    img.file_format = "PNG"
    img.save()
    return img


def generate_sclera_textures(seed=MASTER_SEED + 101, force_regen=False):
    """Generate deterministic high-res multi-depth sclera albedo & vessel bump maps (2048x1024, anterior-dense).
    UV: u = phi/(2*pi), v = 0 at limbus -> 1 at back equator.
    """
    os.makedirs(TEX_DIR, exist_ok=True)
    albedo_path = os.path.join(TEX_DIR, "sclera_albedo_2k.png")
    bump_path = os.path.join(TEX_DIR, "sclera_vessel_bump_2k.png")
    if (not force_regen) and os.path.exists(albedo_path) and os.path.exists(bump_path):
        return albedo_path, bump_path

    w, h = 2048, 1024
    rng = np.random.default_rng(seed)

    u_grid = np.linspace(0.0, 1.0, w, endpoint=False)[None, :]
    v_grid = np.linspace(0.0, 1.0, h)[:, None]
    phi = u_grid * 2.0 * math.pi

    horiz_corner = np.cos(phi) ** 2
    nasal_bias = 0.5 * (1.0 - np.cos(phi))

    mottle = (
        0.5
        + 0.22 * np.sin(7.0 * phi + 12.0 * v_grid + 0.5)
        + 0.18 * np.cos(13.0 * phi - 19.0 * v_grid + 2.1)
        + 0.12 * np.sin(29.0 * phi + 34.0 * v_grid + 1.3)
        + 0.08 * np.cos(47.0 * phi - 53.0 * v_grid + 0.4)
    )

    # Off-white quiet warm-ivory-grey base (NEVER pure white; lets the glacial blue iris burn brightest!)
    base_r = 0.63 + 0.022 * mottle
    base_g = 0.595 + 0.020 * mottle
    base_b = 0.562 + 0.018 * mottle

    # Soft cool bluish-slate limbal transition (v in [0, 0.12])
    limbal_w = np.exp(-((v_grid / 0.085) ** 2))
    base_r = base_r * (1.0 - 0.34 * limbal_w) + 0.34 * (0.34 * limbal_w)
    base_g = base_g * (1.0 - 0.28 * limbal_w) + 0.39 * (0.28 * limbal_w)
    base_b = base_b * (1.0 - 0.22 * limbal_w) + 0.46 * (0.22 * limbal_w)

    # Warm fleshy-rosy corner flush (strongest horizontally & toward nasal caruncle)
    corner_w = np.clip((v_grid - 0.06) / 0.44, 0.0, 1.0) * (0.38 + 0.62 * horiz_corner) * (0.85 + 0.30 * nasal_bias)
    base_r = base_r * (1.0 - 0.44 * corner_w) + 0.64 * (0.44 * corner_w)
    base_g = base_g * (1.0 - 0.44 * corner_w) + 0.36 * (0.44 * corner_w)
    base_b = base_b * (1.0 - 0.44 * corner_w) + 0.32 * (0.44 * corner_w)

    # Subtle natural warm yellowish pinguecula hint along horizontal mid-sclera
    ping_w = np.exp(-(((v_grid - 0.18) / 0.09) ** 2)) * (horiz_corner ** 2) * 0.18
    base_r += 0.045 * ping_w
    base_g += 0.012 * ping_w
    base_b -= 0.065 * ping_w

    # Layer A: Deep blurred episcleral vessels (concentrated in visible anterior sclera v = 0.04..0.55)
    deep_mask = np.zeros((h, w), dtype=np.float32)
    for _ in range(58):
        u0 = ((0.0 if rng.random() < 0.5 else 0.5) + float(rng.normal(0.0, 0.12))) if rng.random() < 0.82 else float(rng.uniform(0, 1))
        x0 = (u0 % 1.0) * w
        y0 = float(rng.uniform(0.14, 0.58)) * h
        ang = -math.pi * 0.5 + float(rng.normal(0.0, 0.62))
        _walk_branching_vessel(deep_mask, x0, y0, ang, float(rng.uniform(130, 340)), float(rng.uniform(3.2, 6.2)), 0.62, rng, 0, 3)
    deep_mask = _box_blur_periodic_x(deep_mask, radius=4, passes=3)

    # Layer B: Superficial sharp conjunctival capillaries (tortuous crimson threads reaching gently to v ~ 0.02!)
    sup_mask = np.zeros((h, w), dtype=np.float32)
    for _ in range(95):
        u0 = ((0.0 if rng.random() < 0.48 else 0.5) + float(rng.normal(0.0, 0.13))) if rng.random() < 0.85 else float(rng.uniform(0, 1))
        x0 = (u0 % 1.0) * w
        y0 = float(rng.uniform(0.09, 0.52)) * h
        ang = -math.pi * 0.5 + float(rng.normal(0.0, 0.58))
        _walk_branching_vessel(sup_mask, x0, y0, ang, float(rng.uniform(100, 290)), float(rng.uniform(1.3, 2.7)), float(rng.uniform(0.58, 0.92)), rng, 0, 3)

    # Layer C: Ultra-fine perilimbal capillary arcades (micro red-pink wisps right outside the limbus, v = 0.015..0.14)
    for _ in range(70):
        u0 = ((0.0 if rng.random() < 0.5 else 0.5) + float(rng.normal(0.0, 0.15))) if rng.random() < 0.78 else float(rng.uniform(0, 1))
        x0 = (u0 % 1.0) * w
        y0 = float(rng.uniform(0.04, 0.18)) * h
        ang = -math.pi * 0.5 + float(rng.normal(0.0, 0.85))
        _walk_branching_vessel(sup_mask, x0, y0, ang, float(rng.uniform(35, 110)), float(rng.uniform(0.95, 1.8)), float(rng.uniform(0.42, 0.72)), rng, 0, 2)

    # Fade all vessels smoothly to zero right at the corneal border (v < 0.018)
    fade = np.clip((v_grid - 0.012) / 0.032, 0.0, 1.0).astype(np.float32)
    deep_mask = np.clip(deep_mask * fade, 0.0, 0.72)
    sup_mask = np.clip(sup_mask * fade, 0.0, 0.92)

    # Composite multi-depth vessels onto sclera base color
    # Deep vessels: muted dusky rose-violet; Superficial: vivid fine crimson capillaries
    r_out = base_r * (1.0 - deep_mask) + 0.50 * deep_mask
    g_out = base_g * (1.0 - deep_mask) + 0.19 * deep_mask
    b_out = base_b * (1.0 - deep_mask) + 0.25 * deep_mask

    r_out = r_out * (1.0 - sup_mask) + 0.58 * sup_mask
    g_out = g_out * (1.0 - sup_mask) + 0.065 * sup_mask
    b_out = b_out * (1.0 - sup_mask) + 0.080 * sup_mask

    rgb = np.stack([r_out, g_out, b_out], axis=-1)
    bump = _box_blur_periodic_x(sup_mask, radius=1, passes=1)

    _save_numpy_image_via_blender(rgb, albedo_path, is_gray=False)
    _save_numpy_image_via_blender(bump, bump_path, is_gray=True)
    return albedo_path, bump_path


def build_sclera(scene, parent_collection=None, seed=MASTER_SEED + 101):
    """Build anatomically closed 24 mm sclera eyeball shell with procedural multi-depth vessels and wet SSS."""
    albedo_path, bump_path = generate_sclera_textures(seed=seed)

    col = bpy.data.collections.new("ScleraAssembly")
    if parent_collection is None:
        scene.collection.children.link(col)
    else:
        parent_collection.children.link(col)

    u_seg = 192
    v_seg = 76
    r_eye = EYEBALL_RADIUS
    r_limbus = CORNEA_LIMBUS_RADIUS
    z_c = SCLERA_CENTER_Z

    # Anatomical watch-crystal limbal bevel:
    # Sclera starts at r = 5.35 mm and follows the strictly convex C2 smooth-max (smax_c2)
    # of cornea & sclera spheres (+45 um clearance), ramping seamlessly 0% -> 100% opacity across r = 5.42..6.04 mm!
    # Result: ZERO exposed glass rim, ZERO hard contact-lens ring, FULL warm SSS & capillaries on sclera!
    from build_cornea import smax_c2
    r_feath_in = 0.00535
    r_feath_out = 0.00675
    n_bevel = 18
    theta_min = math.asin(r_feath_out / r_eye)
    theta_max = math.pi * 0.96

    bm = bmesh.new()
    uv_layer = bm.loops.layers.uv.new("UVMap")

    rings = []
    for ib in range(n_bevel):
        fb = ib / n_bevel
        r = r_feath_in + fb * (r_feath_out - r_feath_in)
        z_cornea = CORNEA_CENTER_Z + math.sqrt(max(CORNEA_RADIUS**2 - r**2, 1e-9))
        z_sclera = z_c + math.sqrt(max(r_eye**2 - r**2, 1e-9))
        z = smax_c2(z_cornea, z_sclera, k=0.00042) + 0.000045 * (1.0 - fb)
        ring = []
        for iu in range(u_seg):
            phi = 2.0 * math.pi * iu / u_seg
            ring.append(bm.verts.new((r * math.cos(phi), r * math.sin(phi), z)))
        rings.append(ring)

    # Main sclera sphere rings from end of C2 fillet (r = 6.75 mm) around to back pole
    for iv in range(v_seg + 1):
        f = iv / v_seg
        t = theta_min + f * (theta_max - theta_min)
        r = r_eye * math.sin(t)
        z = z_c + r_eye * math.cos(t)
        ring = []
        for iu in range(u_seg):
            phi = 2.0 * math.pi * iu / u_seg
            ring.append(bm.verts.new((r * math.cos(phi), r * math.sin(phi), z)))
        rings.append(ring)

    back_pole = bm.verts.new((0.0, 0.0, z_c - r_eye))
    total_rings = len(rings) - 1
    for ir in range(total_rings):
        r0, r1 = rings[ir], rings[ir + 1]
        v0 = max(0.0, (ir - n_bevel) / v_seg)
        v1 = max(0.0, (ir + 1 - n_bevel) / v_seg)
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

    nt.links.new(tex_alb.outputs["Color"], bsdf.inputs["Base Color"])

    bsdf.subsurface_method = "BURLEY"
    # Modulate SSS down along superficial conjunctival capillaries (which sit inside the thin transparent conjunctiva ON TOP of the white sclera!)
    sss_mod = nt.nodes.new("ShaderNodeMapRange")
    sss_mod.inputs["From Min"].default_value = 0.0
    sss_mod.inputs["From Max"].default_value = 0.75
    sss_mod.inputs["To Min"].default_value = 0.62
    sss_mod.inputs["To Max"].default_value = 0.14
    sss_mod.clamp = True
    nt.links.new(tex_bmp.outputs["Color"], sss_mod.inputs["Value"])
    nt.links.new(sss_mod.outputs["Result"], bsdf.inputs["Subsurface Weight"])
    bsdf.inputs["Subsurface Scale"].default_value = 0.00095
    bsdf.inputs["Subsurface Radius"].default_value = (1.0, 0.34, 0.22)
    bsdf.inputs["Roughness"].default_value = 0.24
    bsdf.inputs["Specular IOR Level"].default_value = 0.24
    # Continuous glossy wet tear film matching CorneaDome IOR & smoothness across the C2 limbal fillet!
    bsdf.inputs["Coat Weight"].default_value = 1.0
    bsdf.inputs["Coat Roughness"].default_value = 0.010
    bsdf.inputs["Coat IOR"].default_value = 1.376

    bump_v = nt.nodes.new("ShaderNodeBump")
    bump_v.inputs["Strength"].default_value = 0.38
    bump_v.inputs["Distance"].default_value = 0.000045
    nt.links.new(tex_bmp.outputs["Color"], bump_v.inputs["Height"])
    nt.links.new(bump_v.outputs["Normal"], bsdf.inputs["Normal"])

    # Ultra-fine wet tear-film micro-ripple on Coat Normal (subtle organic meniscus sheen)
    tc = nt.nodes.new("ShaderNodeTexCoord")
    t_noise = nt.nodes.new("ShaderNodeTexNoise")
    t_noise.inputs["Scale"].default_value = 380.0
    t_noise.inputs["Detail"].default_value = 4.0
    nt.links.new(tc.outputs["Object"], t_noise.inputs["Vector"])
    coat_bump = nt.nodes.new("ShaderNodeBump")
    coat_bump.inputs["Strength"].default_value = 0.022
    coat_bump.inputs["Distance"].default_value = 0.000018
    nt.links.new(t_noise.outputs["Fac"], coat_bump.inputs["Height"])
    nt.links.new(coat_bump.outputs["Normal"], bsdf.inputs["Coat Normal"])

    # Organic wide feathered alpha fade across r = 5.26 -> 6.18 mm (silky anatomical limbus, ZERO hard outline!)
    sep = nt.nodes.new("ShaderNodeSeparateXYZ")
    nt.links.new(tc.outputs["Object"], sep.inputs["Vector"])
    comb = nt.nodes.new("ShaderNodeCombineXYZ")
    nt.links.new(sep.outputs["X"], comb.inputs["X"])
    nt.links.new(sep.outputs["Y"], comb.inputs["Y"])
    vlen = nt.nodes.new("ShaderNodeVectorMath")
    vlen.operation = "LENGTH"
    nt.links.new(comb.outputs["Vector"], vlen.inputs[0])

    l_noise = nt.nodes.new("ShaderNodeTexNoise")
    l_noise.inputs["Scale"].default_value = 320.0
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
    is_front.inputs["From Min"].default_value = 0.00526
    is_front.inputs["From Max"].default_value = 0.00618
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
