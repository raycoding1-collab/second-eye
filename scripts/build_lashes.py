"""Modular builder for anatomically irregular human eyelashes (2-3 rows, tapered, curved, clumped, crossed)
and translucent macro skin vellus hair (peach fuzz), using Blender 4.5 hair_curves + HUANG Principled Hair BSDF.

Lashes erupt cleanly from the anterior eyelid edge (sample_anterior_lash_edge) leaving the wet 1.8 mm waterline visible,
cast real shadows across the eye, reflect in the cornea, and fall softly out of focus toward their nearest tips.
"""
import math
import bpy
import numpy as np
from mathutils import Vector

from constants import MASTER_SEED
from build_lids_and_skin import (
    eyeball_front_z,
    lid_margin_thickness,
    lower_lid_xy,
    sample_anterior_lash_edge,
    upper_lid_xy,
)


def _create_lash_material(name: str):
    """Macro-accurate dark human eyelash material using Blender 4.5 HUANG elliptical hair model."""
    mat = bpy.data.materials.new(name)
    mat.use_nodes = True
    nt = mat.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    hair = nt.nodes.new("ShaderNodeBsdfHairPrincipled")
    hair.model = "HUANG"
    hair.parametrization = "MELANIN"
    # Rich dark charcoal-espresso (real lashes aren't pure RGB 0,0,0 — thin tips transmit warm amber-brown!)
    hair.inputs["Melanin"].default_value = 0.98
    hair.inputs["Melanin Redness"].default_value = 0.25
    hair.inputs["Roughness"].default_value = 0.26
    if "Radial Roughness" in hair.inputs:
        hair.inputs["Radial Roughness"].default_value = 0.32
    if "Coat" in hair.inputs:
        hair.inputs["Coat"].default_value = 0.14
    hair.inputs["IOR"].default_value = 1.55
    if "Aspect Ratio" in hair.inputs:
        hair.inputs["Aspect Ratio"].default_value = 0.85
    hair.inputs["Random Color"].default_value = 0.12
    hair.inputs["Random Roughness"].default_value = 0.24
    nt.links.new(hair.outputs["BSDF"], out.inputs["Surface"])
    return mat


def _create_vellus_material(name: str):
    """Translucent pale micro vellus hair ('peach fuzz') that catches raking warm macro light."""
    mat = bpy.data.materials.new(name)
    mat.use_nodes = True
    nt = mat.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    hair = nt.nodes.new("ShaderNodeBsdfHairPrincipled")
    hair.model = "HUANG"
    hair.parametrization = "MELANIN"
    hair.inputs["Melanin"].default_value = 0.16
    hair.inputs["Melanin Redness"].default_value = 0.25
    hair.inputs["Roughness"].default_value = 0.36
    if "Radial Roughness" in hair.inputs:
        hair.inputs["Radial Roughness"].default_value = 0.42
    if "Coat" in hair.inputs:
        hair.inputs["Coat"].default_value = 0.10
    hair.inputs["IOR"].default_value = 1.54
    hair.inputs["Random Color"].default_value = 0.25
    nt.links.new(hair.outputs["BSDF"], out.inputs["Surface"])
    return mat


def _generate_lash_row_curves(is_upper: bool, rng):
    """Generate 2-3 irregular staggered rows of tapered, curved, naturally clumped & occasionally crossed lashes."""
    strand_points = []
    strand_radii = []

    if is_upper:
        n_total = 185
        n_rows = 3
        u_min, u_max = 0.06, 0.97
    else:
        n_total = 84
        n_rows = 2
        u_min, u_max = 0.12, 0.95

    n_clumps = 26 if is_upper else 16
    clump_us = np.sort(rng.uniform(u_min + 0.03, u_max - 0.03, size=n_clumps))
    clump_pitch = rng.normal(0.0, 0.10, size=n_clumps)

    for i in range(n_total):
        u_base = u_min + (u_max - u_min) * (i / max(n_total - 1, 1))
        u = float(np.clip(u_base + rng.normal(0.0, 0.011), u_min, u_max))

        row = int(rng.integers(0, n_rows))
        root = sample_anterior_lash_edge(u, is_upper)
        row_y_off = (0.00022 * row if is_upper else -0.00020 * row) + rng.normal(0.0, 0.00006)
        # Plant root cleanly tucked 0.05 mm inside anterior margin skin (zero floating gap!)
        row_z_off = -0.00005 - 0.00008 * row + rng.normal(0.0, 0.00003)
        root = Vector((root.x + rng.normal(0.0, 0.00005), root.y + row_y_off, root.z + row_z_off))

        span_curve = math.sin(math.pi * ((u - u_min) / (u_max - u_min))) ** 0.48
        temp_boost = 0.72 + 0.46 * u
        is_baby = rng.random() < 0.20
        if is_upper:
            length = rng.uniform(0.0068, 0.0105) * span_curve * temp_boost
            if is_baby:
                length *= rng.uniform(0.38, 0.62)
            r_root = rng.uniform(0.000058, 0.000088) * (0.68 if is_baby else 1.0)
        else:
            length = rng.uniform(0.0034, 0.0056) * span_curve * (0.78 + 0.34 * u)
            if is_baby:
                length *= rng.uniform(0.42, 0.68)
            r_root = rng.uniform(0.000032, 0.000052) * (0.70 if is_baby else 1.0)

        c_idx = int(np.argmin(np.abs(clump_us - u)))
        d_clump = clump_us[c_idx] - u
        clump_pull = 0.0
        if abs(d_clump) < 0.036 and rng.random() < 0.68:
            clump_pull = d_clump * rng.uniform(0.55, 0.95)

        fan_x = (u - 0.35) * (0.82 if is_upper else 0.72) + rng.normal(0.0, 0.14)
        if rng.random() < 0.10:
            fan_x += rng.choice([-1.0, 1.0]) * rng.uniform(0.28, 0.52)

        n_pts = 14
        pts = np.zeros((n_pts, 3), dtype=np.float32)
        rads = np.zeros(n_pts, dtype=np.float32)

        curl_strength = rng.uniform(0.88, 1.42) if is_upper else rng.uniform(0.65, 1.12)
        droop = rng.uniform(-0.42, -0.14) if is_upper else rng.uniform(-0.22, 0.04)
        wiggle_x = rng.normal(0.0, 0.00016)

        pos = root.copy()
        ds = length / (n_pts - 1)
        for k in range(n_pts):
            t = k / (n_pts - 1)
            pts[k] = (pos.x, pos.y, pos.z)
            rads[k] = r_root * ((1.0 - t) ** 0.75 * 0.92 + 0.08 * (1.0 - t))

            if is_upper:
                # Dip gently down across top of corneal dome first (casting crisp diagonal lash shadows on the iris!)
                # then sweep upward and gracefully out-of-focus toward camera
                pitch = droop + curl_strength * (t ** 1.38) * 1.28 + clump_pitch[c_idx] * 0.25 * t
                dx = fan_x + clump_pull * 14.0 * (t ** 1.2)
                dy = math.sin(pitch)
                dz = math.cos(pitch) * (0.72 - 0.28 * t)
            else:
                pitch = -0.35 + droop - curl_strength * (t ** 1.22) * 0.72 + clump_pitch[c_idx] * 0.2 * t
                dx = fan_x + clump_pull * 10.0 * (t ** 1.2)
                dy = math.sin(pitch)
                dz = math.cos(pitch) * (0.72 - 0.24 * t)

            step_dir = Vector((dx, dy, dz)).normalized()
            pos += step_dir * ds
            pos.x += wiggle_x * math.sin(t * math.pi)

        strand_points.append(pts)
        strand_radii.append(rads)

    return strand_points, strand_radii


def _build_vellus_hairs(collection, skin_obj, rng, n_hairs=1100):
    """Scatter ~1,100 ultra-fine translucent vellus ('peach fuzz') micro-hairs across the eyelid & cheek macro skin."""
    # Evaluate skin mesh (base mesh vertices outside the wet waterline)
    mesh = skin_obj.data
    w_attr = mesh.attributes.get("WaterlineMask")
    verts = mesh.vertices

    candidates = []
    for i, v in enumerate(verts):
        wm = w_attr.data[i].value if w_attr else 0.0
        # Plant vellus hairs on dry skin outside immediate lash line (within macro camera view!)
        if wm < 0.05 and abs(v.co.x) < 0.022 and abs(v.co.y) < 0.015 and v.co.z > -0.008:
            # Avoid the very thin pretarsal mobile lid right next to lashes; focus on lower cheek, brow, and corners
            if (v.co.y < -0.0068) or (v.co.y > 0.0072) or (abs(v.co.x) > 0.0135):
                candidates.append((v.co.copy(), v.normal.copy()))

    if not candidates:
        return None

    strand_points = []
    strand_radii = []
    n_pts = 5

    for _ in range(n_hairs):
        idx = int(rng.integers(0, len(candidates)))
        base_co, base_n = candidates[idx]
        # Random jitter on tangent plane so hairs don't sit strictly on mesh vertices
        tang_x = Vector((1.0, 0.0, 0.0))
        tang_y = Vector((0.0, 1.0, 0.0))
        jitter = tang_x * rng.normal(0.0, 0.00035) + tang_y * rng.normal(0.0, 0.00035)
        root = base_co + jitter - base_n * 0.00005

        length = rng.uniform(0.00055, 0.00145)  # 0.55 - 1.45 mm real peach fuzz!
        r_root = rng.uniform(0.000005, 0.0000095)  # 5 - 9.5 microns!

        # Vellus hairs lie closely along the skin (sweeping outward/downward toward cheek/temple)
        sweep = Vector((0.55 if root.x >= 0 else -0.35, -0.55 if root.y < 0 else 0.25, 0.18))
        sweep += Vector((rng.normal(0, 0.25), rng.normal(0, 0.25), rng.uniform(0.05, 0.35)))
        grow_dir = (base_n * 0.38 + sweep.normalized() * 0.78).normalized()

        pts = np.zeros((n_pts, 3), dtype=np.float32)
        rads = np.zeros(n_pts, dtype=np.float32)
        pos = root.copy()
        ds = length / (n_pts - 1)
        cur_dir = grow_dir.copy()
        for k in range(n_pts):
            t = k / (n_pts - 1)
            pts[k] = (pos.x, pos.y, pos.z)
            rads[k] = r_root * (1.0 - 0.85 * t)
            # Gentle lay-down curve toward skin tangent
            cur_dir = (cur_dir + Vector((0.0, -0.15, -0.08))).normalized()
            pos += cur_dir * ds

        strand_points.append(pts)
        strand_radii.append(rads)

    curves_data = bpy.data.hair_curves.new("VellusHairData")
    curves_data.add_curves([len(p) for p in strand_points])
    curves_data.attributes["position"].data.foreach_set("vector", np.concatenate(strand_points, axis=0).ravel())
    if "radius" not in curves_data.attributes:
        curves_data.attributes.new(name="radius", type="FLOAT", domain="POINT")
    curves_data.attributes["radius"].data.foreach_set("value", np.concatenate(strand_radii, axis=0).ravel())

    obj = bpy.data.objects.new("VellusHair", curves_data)
    collection.objects.link(obj)
    obj.data.materials.append(_create_vellus_material("VellusHairMat"))
    return obj


def build_lashes_and_vellus(scene, skin_obj=None, parent_collection=None, seed=MASTER_SEED + 303):
    """Build upper lashes, lower lashes, and macro skin vellus hair."""
    rng = np.random.default_rng(seed)
    col = bpy.data.collections.new("LashesAndVellusAssembly")
    if parent_collection is None:
        scene.collection.children.link(col)
    else:
        parent_collection.children.link(col)

    lash_mat = _create_lash_material("EyelashMat")

    up_pts, up_rad = _generate_lash_row_curves(True, rng)
    lo_pts, lo_rad = _generate_lash_row_curves(False, rng)
    all_pts = up_pts + lo_pts
    all_rad = lo_rad if False else (up_rad + lo_rad)

    curves_data = bpy.data.hair_curves.new("EyelashesData")
    curves_data.add_curves([len(p) for p in all_pts])
    curves_data.attributes["position"].data.foreach_set("vector", np.concatenate(all_pts, axis=0).ravel())
    if "radius" not in curves_data.attributes:
        curves_data.attributes.new(name="radius", type="FLOAT", domain="POINT")
    curves_data.attributes["radius"].data.foreach_set("value", np.concatenate(all_rad, axis=0).ravel())

    lash_obj = bpy.data.objects.new("Eyelashes", curves_data)
    col.objects.link(lash_obj)
    lash_obj.data.materials.append(lash_mat)

    vellus_obj = _build_vellus_hairs(col, skin_obj, rng) if skin_obj is not None else None
    scene.cycles.curve_shape = "THICK"

    return {
        "collection": col,
        "eyelashes": lash_obj,
        "vellus_hair": vellus_obj,
    }
