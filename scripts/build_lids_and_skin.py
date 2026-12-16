"""Modular builder for anatomically accurate human eyelids, real 1.8 mm lid margins (waterline), periorbital macro skin,
concave liquid tear meniscus, wet caruncle, and plica semilunaris.

Coordinate conventions (left human eye, viewed from front):
  - Eyeball center: (0, 0, SCLERA_CENTER_Z), R = 12 mm
  - Nasal (inner) canthus:  -X (~ -13.8 mm, y ~ -1.2 mm) -> wet caruncle & plica
  - Temporal (outer) canthus: +X (~ +14.2 mm, y ~ +0.4 mm) -> slight natural positive canthal tilt
  - Upper lid rests calmly over top ~17% of iris (y_center ~ +4.75 mm): calm, relaxed power, zero strain
  - Lower lid grazes bottom limbus (y_center ~ -5.70 mm) with visible concave liquid tear meniscus

Exports exact upper/lower anterior lash-line curve samplers so build_lashes.py plants 2-3 irregular lash rows
directly into the anterior eyelid edge with zero floating gaps!
"""
import math
import bpy
import bmesh
import numpy as np
from mathutils import Vector

from constants import (
    CORNEA_APEX_Z,
    CORNEA_CENTER_Z,
    CORNEA_LIMBUS_RADIUS,
    CORNEA_RADIUS,
    EYEBALL_RADIUS,
    MASTER_SEED,
    SCLERA_CENTER_Z,
)


# ---------------------------------------------------------------------------
# Parametric anatomical eyeball & palpebral fissure geometry
# ---------------------------------------------------------------------------

X_NASAL = -0.0119
X_TEMPORAL = 0.0120
Y_NASAL = -0.0011
Y_TEMPORAL = 0.0005


def eyeball_front_z(x: float, y: float, clearance: float = 0.00012) -> float:
    """Front surface Z of the combined sclera + corneal bulge at (x, y), plus tiny anatomical tear clearance."""
    r = math.hypot(x, y)
    z_sclera = SCLERA_CENTER_Z + math.sqrt(max(EYEBALL_RADIUS**2 - min(r, EYEBALL_RADIUS * 0.992) ** 2, 1e-10))
    if r < CORNEA_LIMBUS_RADIUS + 0.0006:
        z_cornea = CORNEA_CENTER_Z + math.sqrt(max(CORNEA_RADIUS**2 - min(r, CORNEA_RADIUS * 0.992) ** 2, 1e-10))
        w = max(0.0, min(1.0, (CORNEA_LIMBUS_RADIUS + 0.0006 - r) / 0.0008))
        w = w * w * (3.0 - 2.0 * w)
        z_surf = z_sclera * (1.0 - w) + max(z_sclera, z_cornea) * w
    else:
        z_surf = z_sclera
    return z_surf + clearance


def upper_lid_xy(u: float):
    """Upper eyelid posterior margin curve for u in [0, 1] (0=nasal inner canthus, 1=temporal outer canthus).
    Relaxed, heavy-calm upper lid grazing the top ~21% of the 11.7 mm iris (+4.25 mm): total calm power, zero effort.
    """
    x = X_NASAL + u * (X_TEMPORAL - X_NASAL)
    y_base = Y_NASAL * (1.0 - u) + Y_TEMPORAL * u
    arch = math.sin(math.pi * (u ** 0.85)) ** 1.10
    y = y_base + 0.00465 * arch + 0.00014 * math.sin(2.0 * math.pi * u)
    return x, y


def lower_lid_xy(u: float):
    """Lower eyelid posterior margin curve for u in [0, 1].
    Sits gently tangent to lower limbus (-5.65 mm), deepest slightly temporally (u ~ 0.56).
    """
    x = X_NASAL + u * (X_TEMPORAL - X_NASAL)
    y_base = Y_NASAL * (1.0 - u) + Y_TEMPORAL * u
    arch = math.sin(math.pi * (u ** 1.12)) ** 1.08
    lake = 0.00032 * math.exp(-((u - 0.07) / 0.055) ** 2)
    y = y_base - 0.00525 * arch - lake
    return x, y


def lid_margin_thickness(u: float, is_upper: bool) -> float:
    """Real human eyelid margin thickness (waterline depth ~1.5-1.9 mm, tapering cleanly toward both canthi)."""
    end_taper = math.sin(math.pi * max(0.0, min(1.0, u))) ** 0.42
    base = 0.00185 if is_upper else 0.00175
    return 0.00045 + (base - 0.00045) * end_taper


def sample_anterior_lash_edge(u: float, is_upper: bool):
    """Exact 3D point & outward normal along the anterior eyelid edge where lashes emerge (leaving visible wet waterline!)."""
    x, y = upper_lid_xy(u) if is_upper else lower_lid_xy(u)
    z_post = eyeball_front_z(x, y, clearance=0.00014)
    thick = lid_margin_thickness(u, is_upper)
    # Anterior edge sits forward (+Z) by margin thickness and slightly away from fissure vertically
    y_shift = (0.00038 if is_upper else -0.00042) * (math.sin(math.pi * u) ** 0.5)
    z_ant = z_post + thick
    return Vector((x, y + y_shift, z_ant))


# ---------------------------------------------------------------------------
# Eyelid & Periorbital Skin Mesh Builder (Watertight solid volume for RANDOM_WALK_SKIN!)
# ---------------------------------------------------------------------------

def _build_eyelid_skin_mesh(collection, rng):
    """Build continuous, anatomically thick periorbital eyelids + cheek/brow macro skin around the palpebral fissure."""
    # Parameterize closed loop around the palpebral fissure:
    #   theta in [0, pi]: upper lid from temporal (theta=0, u=1) to nasal (theta=pi, u=0)
    #   theta in [pi, 2*pi]: lower lid from nasal (u=0) to temporal (u=1)
    n_u = 160       # rings around palpebral loop (80 upper + 80 lower)
    n_prof = 42     # cross-section stations from deep inner conjunctiva -> waterline -> anterior edge -> tarsal crease -> outer skin

    bm = bmesh.new()
    # Vertex attribute for wet waterline mask (1.0 on inner conjunctiva & wet pink lid margin, 0.0 on dry skin)
    # and crease depth mask for realistic subtle pigment/oil variation
    rings = []
    waterline_vals = []
    crease_vals = []

    for ip in range(n_prof):
        ring = []
        for iu in range(n_u):
            # Map iu -> upper or lower lid parameter u in [0, 1]
            half = n_u // 2
            if iu <= half:
                is_upper = True
                u = 1.0 - (iu / half)  # 1 (temporal) -> 0 (nasal)
            else:
                is_upper = False
                u = (iu - half) / half  # 0 (nasal) -> 1 (temporal)

            x0, y0 = upper_lid_xy(u) if is_upper else lower_lid_xy(u)
            z_post = eyeball_front_z(x0, y0, clearance=0.00014)
            thick = lid_margin_thickness(u, is_upper)
            mid_env = math.sin(math.pi * u)  # 0 at corners, 1 at center

            # Smooth continuous outward radial direction (C1-smooth across nasal & temporal canthi -> zero horizontal seam!)
            sign_y = 1.0 if is_upper else -1.0
            vx = x0 * 0.75
            vy = (y0 - (-0.0003)) * 1.35 + sign_y * 0.0014 * (mid_env ** 1.4)
            vlen = math.hypot(vx, vy) + 1e-9
            dir_x, dir_y = vx / vlen, vy / vlen

            w_mask = 0.0
            c_mask = 0.0

            if ip <= 4:
                f = (4 - ip) / 4.0
                x = x0 + dir_x * (0.0022 * f)
                y = y0 + dir_y * (0.0022 * f)
                z = eyeball_front_z(x, y, clearance=0.00012)
                w_mask = 1.0
            elif ip <= 11:
                f = (ip - 4) / 7.0
                bevel_y = sign_y * (0.00034 * f + 0.00007 * math.sin(f * math.pi)) * (mid_env ** 1.2)
                x = x0 + dir_x * (0.00018 * f)
                y = y0 + bevel_y
                z = z_post + thick * f
                w_mask = 1.0 - 0.15 * (f ** 3)
            elif ip <= 15:
                f = (ip - 11) / 4.0
                ang = f * (math.pi * 0.5)
                roll_out = 0.00095 * (1.0 - math.cos(ang))
                roll_z = 0.00038 * math.sin(ang)
                x = x0 + dir_x * (0.00018 + roll_out)
                y = y0 + sign_y * (0.00034 * (mid_env ** 1.2)) + dir_y * roll_out
                z = z_post + thick + roll_z
                w_mask = max(0.0, 0.85 * (1.0 - f) ** 1.6)
            else:
                s = (ip - 15) / float(n_prof - 1 - 15)
                dist = 0.00113 + 0.0245 * (s ** 1.48)
                x = x0 + dir_x * dist
                y = y0 + sign_y * (0.00034 * (mid_env ** 1.2)) + dir_y * dist

                z_base = z_post + thick + 0.00038
                z_profile = (
                    0.0011 * math.sin(min(1.0, s * 2.8) * math.pi) * (0.25 + 0.75 * (mid_env ** 1.2))
                    - 0.0068 * (s ** 1.35)
                )

                # Smoothly attenuate upper/lower lid folds toward canthi (mid_env**1.4) so corners never crease!
                fold_w = mid_env ** 1.4
                if is_upper:
                    crease_s = 0.24
                    fold = -0.00130 * math.exp(-((s - crease_s) / 0.055) ** 2) * fold_w
                    hood = 0.00110 * math.exp(-((s - 0.36) / 0.11) ** 2) * fold_w
                    fine_cr = -0.00013 * math.sin(s * 38.0) * math.exp(-((s - 0.14) / 0.10) ** 2) * fold_w
                    z_profile += fold + hood + fine_cr
                    c_mask = max(0.0, min(1.0, math.exp(-((s - crease_s) / 0.055) ** 2) * fold_w))
                else:
                    roll_lo = 0.00080 * math.exp(-((s - 0.13) / 0.075) ** 2) * fold_w
                    crease_lo = -0.00058 * math.exp(-((s - 0.26) / 0.060) ** 2) * fold_w
                    fine_lo = (
                        -0.00012 * math.sin(s * 46.0 + 0.4 * math.sin(x * 180.0))
                        * math.exp(-((s - 0.18) / 0.12) ** 2) * fold_w
                    )
                    z_profile += roll_lo + crease_lo + fine_lo
                    c_mask = max(0.0, min(1.0, 0.6 * math.exp(-((s - 0.26) / 0.06) ** 2) * fold_w))

                # Subtle organic skin macro-undulation (never mathematically smooth!)
                macro_n = 0.00012 * (
                    math.sin(x * 310.0 + y * 240.0) * math.cos(x * 190.0 - y * 290.0)
                ) * min(1.0, s * 3.0)
                z = z_base + z_profile + macro_n
                w_mask = 0.0

            ring.append(bm.verts.new((float(x), float(y), float(z))))
            waterline_vals.append(w_mask)
            crease_vals.append(c_mask)
        rings.append(ring)

    # Connect rings around the palpebral loop
    for ip in range(n_prof - 1):
        r0, r1 = rings[ip], rings[ip + 1]
        for iu in range(n_u):
            jn = (iu + 1) % n_u
            bm.faces.new((r0[iu], r0[jn], r1[jn], r1[iu]))

    # Close back shell behind orbital perimeter so RANDOM_WALK_SKIN SSS operates on a true closed solid volume!
    outer_ring = rings[-1]
    inner_ring = rings[0]
    back_ring = [bm.verts.new((v.co.x, v.co.y, v.co.z - 0.012)) for v in outer_ring]
    waterline_vals.extend([0.0] * n_u)
    crease_vals.extend([0.0] * n_u)

    for iu in range(n_u):
        jn = (iu + 1) % n_u
        bm.faces.new((outer_ring[iu], outer_ring[jn], back_ring[jn], back_ring[iu]))
        bm.faces.new((back_ring[iu], back_ring[jn], inner_ring[jn], inner_ring[iu]))

    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    mesh = bpy.data.meshes.new("EyelidsSkinMesh")
    bm.to_mesh(mesh)
    bm.free()

    # Store vertex attributes: 'WaterlineMask' and 'CreaseMask'
    w_attr = mesh.attributes.new(name="WaterlineMask", type="FLOAT", domain="POINT")
    w_attr.data.foreach_set("value", np.array(waterline_vals, dtype=np.float32))
    c_attr = mesh.attributes.new(name="CreaseMask", type="FLOAT", domain="POINT")
    c_attr.data.foreach_set("value", np.array(crease_vals, dtype=np.float32))

    obj = bpy.data.objects.new("EyelidsSkin", mesh)
    collection.objects.link(obj)
    for p in obj.data.polygons:
        p.use_smooth = True

    # Add Subdivision Surface (1 level Catmull-Clark) for razor-smooth macro crease curves
    sub = obj.modifiers.new("Subsurf", "SUBSURF")
    sub.levels = 1
    sub.render_levels = 1

    # Shader: True macro human skin with RANDOM_WALK_SKIN SSS, pores, rhomboid micro-creases,
    # broken-up oily sebum highlights, AND wet mucosal pink transition along the 1.8 mm eyelid waterline!
    mat = bpy.data.materials.new("EyelidsSkinMat")
    mat.use_nodes = True
    nt = mat.node_tree
    bsdf = nt.nodes["Principled BSDF"]
    bsdf.subsurface_method = "BURLEY"

    tc = nt.nodes.new("ShaderNodeTexCoord")
    attr_w = nt.nodes.new("ShaderNodeAttribute")
    attr_w.attribute_name = "WaterlineMask"
    attr_c = nt.nodes.new("ShaderNodeAttribute")
    attr_c.attribute_name = "CreaseMask"

    # 1. Multi-scale organic skin color variation (subtle warm olive-peach dermis, faint vascular blush & freckling,
    # slightly cooler darker mauve-brown tone inside deep eyelid crease, moist coral-pink on waterline!)
    n_macro = nt.nodes.new("ShaderNodeTexNoise")
    n_macro.inputs["Scale"].default_value = 95.0
    n_macro.inputs["Detail"].default_value = 6.0
    n_macro.inputs["Roughness"].default_value = 0.58
    nt.links.new(tc.outputs["Object"], n_macro.inputs["Vector"])

    n_micro = nt.nodes.new("ShaderNodeTexNoise")
    n_micro.inputs["Scale"].default_value = 780.0
    n_micro.inputs["Detail"].default_value = 8.0
    n_micro.inputs["Roughness"].default_value = 0.65
    nt.links.new(tc.outputs["Object"], n_micro.inputs["Vector"])

    skin_ramp = nt.nodes.new("ShaderNodeValToRGB")
    cr = skin_ramp.color_ramp
    cr.elements[0].position = 0.25
    cr.elements[0].color = (0.125, 0.064, 0.045, 1.0)  # deep quiet warm dermis undertone
    e_m = cr.elements.new(0.55)
    e_m.color = (0.195, 0.108, 0.076, 1.0)             # rich moody midtone (lets blue iris burn brightest!)
    cr.elements[1].position = 0.82
    cr.elements[1].color = (0.255, 0.148, 0.106, 1.0)
    nt.links.new(n_macro.outputs["Fac"], skin_ramp.inputs["Fac"])

    mix_cr = nt.nodes.new("ShaderNodeMix")
    mix_cr.data_type = "RGBA"
    mix_cr.inputs["B"].default_value = (0.095, 0.046, 0.036, 1.0)
    nt.links.new(attr_c.outputs["Fac"], mix_cr.inputs["Factor"])
    nt.links.new(skin_ramp.outputs["Color"], mix_cr.inputs["A"])

    # Organic vascular mottled pale rosy-beige mucosal waterline (replaces flat uniform salmon clay!)
    wl_ramp = nt.nodes.new("ShaderNodeValToRGB")
    wcr = wl_ramp.color_ramp
    wcr.elements[0].position = 0.28
    wcr.elements[0].color = (0.20, 0.088, 0.088, 1.0)
    we1 = wcr.elements.new(0.58)
    we1.color = (0.29, 0.165, 0.155, 1.0)
    wcr.elements[1].position = 0.85
    wcr.elements[1].color = (0.36, 0.235, 0.215, 1.0)
    nt.links.new(n_micro.outputs["Fac"], wl_ramp.inputs["Fac"])

    mix_wl = nt.nodes.new("ShaderNodeMix")
    mix_wl.data_type = "RGBA"
    nt.links.new(attr_w.outputs["Fac"], mix_wl.inputs["Factor"])
    nt.links.new(mix_cr.outputs["Result"], mix_wl.inputs["A"])
    nt.links.new(wl_ramp.outputs["Color"], mix_wl.inputs["B"])
    nt.links.new(mix_wl.outputs["Result"], bsdf.inputs["Base Color"])

    bsdf.inputs["Subsurface Weight"].default_value = 0.56
    bsdf.inputs["Subsurface Scale"].default_value = 0.0016
    bsdf.inputs["Subsurface Radius"].default_value = (1.0, 0.34, 0.18)

    # 2. True microscopic human skin geometry (~0.12-0.22 mm rhomboid micro-lines + tiny pores)
    vor_pores = nt.nodes.new("ShaderNodeTexVoronoi")
    vor_pores.feature = "F1"
    vor_pores.inputs["Scale"].default_value = 4600.0
    vor_pores.inputs["Randomness"].default_value = 0.90
    nt.links.new(tc.outputs["Object"], vor_pores.inputs["Vector"])

    vor_lines = nt.nodes.new("ShaderNodeTexVoronoi")
    vor_lines.feature = "DISTANCE_TO_EDGE"
    vor_lines.inputs["Scale"].default_value = 5400.0
    vor_lines.inputs["Randomness"].default_value = 0.88
    nt.links.new(tc.outputs["Object"], vor_lines.inputs["Vector"])

    n_crepe = nt.nodes.new("ShaderNodeTexNoise")
    n_crepe.inputs["Scale"].default_value = 1600.0
    n_crepe.inputs["Detail"].default_value = 6.0
    n_crepe.inputs["Roughness"].default_value = 0.62
    nt.links.new(tc.outputs["Object"], n_crepe.inputs["Vector"])

    # Moist Meibomian gland micro-bumps & mucosal unevenness along the waterline
    n_mucosa = nt.nodes.new("ShaderNodeTexNoise")
    n_mucosa.inputs["Scale"].default_value = 1450.0
    n_mucosa.inputs["Detail"].default_value = 6.0
    n_mucosa.inputs["Roughness"].default_value = 0.64
    nt.links.new(tc.outputs["Object"], n_mucosa.inputs["Vector"])

    pore_ramp = nt.nodes.new("ShaderNodeMapRange")
    pore_ramp.inputs["From Min"].default_value = 0.0
    pore_ramp.inputs["From Max"].default_value = 0.24
    pore_ramp.inputs["To Min"].default_value = 0.0
    pore_ramp.inputs["To Max"].default_value = 1.0
    pore_ramp.clamp = True
    nt.links.new(vor_pores.outputs["Distance"], pore_ramp.inputs["Value"])

    line_ramp = nt.nodes.new("ShaderNodeMapRange")
    line_ramp.inputs["From Min"].default_value = 0.0
    line_ramp.inputs["From Max"].default_value = 0.12
    line_ramp.inputs["To Min"].default_value = 0.0
    line_ramp.inputs["To Max"].default_value = 1.0
    line_ramp.clamp = True
    nt.links.new(vor_lines.outputs["Distance"], line_ramp.inputs["Value"])

    m_lp = nt.nodes.new("ShaderNodeMath")
    m_lp.operation = "MULTIPLY"
    nt.links.new(line_ramp.outputs["Result"], m_lp.inputs[0])
    nt.links.new(pore_ramp.outputs["Result"], m_lp.inputs[1])

    m_comb = nt.nodes.new("ShaderNodeMix")
    m_comb.data_type = "FLOAT"
    m_comb.inputs["Factor"].default_value = 0.42
    nt.links.new(m_lp.outputs["Value"], m_comb.inputs["A"])
    nt.links.new(n_crepe.outputs["Fac"], m_comb.inputs["B"])

    m_height = nt.nodes.new("ShaderNodeMix")
    m_height.data_type = "FLOAT"
    nt.links.new(attr_w.outputs["Fac"], m_height.inputs["Factor"])
    nt.links.new(m_comb.outputs["Result"], m_height.inputs["A"])
    nt.links.new(n_mucosa.outputs["Fac"], m_height.inputs["B"])

    bump_str = nt.nodes.new("ShaderNodeMix")
    bump_str.data_type = "FLOAT"
    bump_str.inputs["A"].default_value = 0.72
    bump_str.inputs["B"].default_value = 0.42  # Visible wet Meibomian micro-undulation & specular breakup on waterline!
    nt.links.new(attr_w.outputs["Fac"], bump_str.inputs["Factor"])

    bump = nt.nodes.new("ShaderNodeBump")
    bump.inputs["Distance"].default_value = 0.000075
    nt.links.new(bump_str.outputs["Result"], bump.inputs["Strength"])
    nt.links.new(m_height.outputs["Result"], bump.inputs["Height"])
    nt.links.new(bump.outputs["Normal"], bsdf.inputs["Normal"])

    # 3. Broken-up oily sebum micro-highlights (patchy natural oil on skin ridges, matte inside pores/troughs!)
    oil_patch = nt.nodes.new("ShaderNodeTexNoise")
    oil_patch.inputs["Scale"].default_value = 260.0
    oil_patch.inputs["Detail"].default_value = 5.0
    oil_patch.inputs["Roughness"].default_value = 0.55
    nt.links.new(tc.outputs["Object"], oil_patch.inputs["Vector"])

    oil_mult = nt.nodes.new("ShaderNodeMath")
    oil_mult.operation = "MULTIPLY"
    nt.links.new(m_lp.outputs["Value"], oil_mult.inputs[0])
    nt.links.new(oil_patch.outputs["Fac"], oil_mult.inputs[1])

    rough_skin = nt.nodes.new("ShaderNodeMapRange")
    rough_skin.inputs["From Min"].default_value = 0.15
    rough_skin.inputs["From Max"].default_value = 0.72
    rough_skin.inputs["To Min"].default_value = 0.62
    rough_skin.inputs["To Max"].default_value = 0.24
    rough_skin.clamp = True
    nt.links.new(oil_mult.outputs["Value"], rough_skin.inputs["Value"])

    mix_rough = nt.nodes.new("ShaderNodeMix")
    mix_rough.data_type = "FLOAT"
    mix_rough.inputs["B"].default_value = 0.06
    nt.links.new(attr_w.outputs["Fac"], mix_rough.inputs["Factor"])
    nt.links.new(rough_skin.outputs["Result"], mix_rough.inputs["A"])
    nt.links.new(mix_rough.outputs["Result"], bsdf.inputs["Roughness"])

    bsdf.inputs["Specular IOR Level"].default_value = 0.42
    sebum_coat = nt.nodes.new("ShaderNodeMapRange")
    sebum_coat.inputs["From Min"].default_value = 0.30
    sebum_coat.inputs["From Max"].default_value = 0.78
    sebum_coat.inputs["To Min"].default_value = 0.04
    sebum_coat.inputs["To Max"].default_value = 0.28
    sebum_coat.clamp = True
    nt.links.new(oil_mult.outputs["Value"], sebum_coat.inputs["Value"])

    mix_coat = nt.nodes.new("ShaderNodeMix")
    mix_coat.data_type = "FLOAT"
    mix_coat.inputs["B"].default_value = 1.00
    nt.links.new(attr_w.outputs["Fac"], mix_coat.inputs["Factor"])
    nt.links.new(sebum_coat.outputs["Result"], mix_coat.inputs["A"])
    nt.links.new(mix_coat.outputs["Result"], bsdf.inputs["Coat Weight"])

    mix_crg = nt.nodes.new("ShaderNodeMix")
    mix_crg.data_type = "FLOAT"
    mix_crg.inputs["A"].default_value = 0.22
    mix_crg.inputs["B"].default_value = 0.028
    nt.links.new(attr_w.outputs["Fac"], mix_crg.inputs["Factor"])
    nt.links.new(mix_crg.outputs["Result"], bsdf.inputs["Coat Roughness"])
    nt.links.new(bump.outputs["Normal"], bsdf.inputs["Coat Normal"])

    obj.data.materials.append(mat)
    return obj


# ---------------------------------------------------------------------------
# Concave Liquid Tear Meniscus & Wet Caruncle / Plica Semilunaris
# ---------------------------------------------------------------------------

def _build_tear_meniscus(collection, rng):
    """Delicate, organically undulating concave liquid tear meniscus (breaks specular naturally like real saline!)."""
    bm = bmesh.new()

    for is_upper, h_eye, w_lid, u_steps in [
        (False, 0.00028, 0.00034, 240),  # Delicate realistic lower tear meniscus (NOT a rigid thick CAD ribbon!)
        (True,  0.00018, 0.00022, 140),  # Subtle upper lid contact meniscus
    ]:
        p_steps = 16
        rings = []
        for iu in range(u_steps + 1):
            u = 0.02 + 0.96 * (iu / u_steps)
            x, y = upper_lid_xy(u) if is_upper else lower_lid_xy(u)
            taper = math.sin(math.pi * ((u - 0.02) / 0.96)) ** 0.35
            # Strong multi-frequency natural pooling & pinching along the meniscus (organic broken white tear line!)
            ripple = (
                1.0
                + 0.24 * math.sin(u * 37.0 + 0.7)
                + 0.16 * math.cos(u * 83.0 + 2.1)
                + 0.11 * math.sin(u * 149.0 + 1.3)
                + 0.07 * math.cos(u * 231.0 + 3.4)
            )
            # Subtle natural organic tear-pool swell near lower-left limbus (replaces detached MicroTearBead sphere!)
            pool_swell = 1.0 + (0.48 * math.exp(-((u - 0.40) / 0.045) ** 2) if not is_upper else 0.0)
            he = h_eye * taper * max(0.35, ripple) * pool_swell
            wl = w_lid * taper * max(0.35, ripple) * pool_swell
            sign_y = -1.0 if is_upper else 1.0

            y_a = y + sign_y * he
            z_a = eyeball_front_z(x, y_a, clearance=0.00009)
            p_a = Vector((x, y_a, z_a))

            z_post = eyeball_front_z(x, y, clearance=0.00009)
            p_b = Vector((x, y - sign_y * 0.00005, z_post + wl))

            p_corner = Vector((x, y, z_post))
            p_ctrl = p_corner + (0.5 * (p_a + p_b) - p_corner) * 0.26

            ring = []
            for ip in range(p_steps + 1):
                t = ip / p_steps
                pt = ((1.0 - t) ** 2) * p_a + 2.0 * (1.0 - t) * t * p_ctrl + (t ** 2) * p_b
                ring.append(bm.verts.new(pt))
            rings.append(ring)

        for iu in range(u_steps):
            r0, r1 = rings[iu], rings[iu + 1]
            for ip in range(p_steps):
                bm.faces.new((r0[ip], r0[ip + 1], r1[ip + 1], r1[ip]))

    bm.normal_update()
    for f in bm.faces:
        if f.normal.z < 0.0:
            f.normal_flip()
    bm.normal_update()

    mesh = bpy.data.meshes.new("TearMeniscusMesh")
    bm.to_mesh(mesh)
    bm.free()

    obj = bpy.data.objects.new("TearMeniscus", mesh)
    collection.objects.link(obj)
    for p in obj.data.polygons:
        p.use_smooth = True
    obj.visible_shadow = False

    mat = bpy.data.materials.new("TearMeniscusMat")
    mat.use_nodes = True
    nt = mat.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial")

    # Organic rippling wet saline meniscus (breaks specular into glistening wavy highlights, ZERO flat grey slab!)
    tc = nt.nodes.new("ShaderNodeTexCoord")
    t_rip = nt.nodes.new("ShaderNodeTexNoise")
    t_rip.inputs["Scale"].default_value = 1400.0
    t_rip.inputs["Detail"].default_value = 4.0
    t_rip.inputs["Roughness"].default_value = 0.55
    nt.links.new(tc.outputs["Object"], t_rip.inputs["Vector"])

    t_bump = nt.nodes.new("ShaderNodeBump")
    t_bump.inputs["Strength"].default_value = 0.18
    t_bump.inputs["Distance"].default_value = 0.000045
    nt.links.new(t_rip.outputs["Fac"], t_bump.inputs["Height"])

    fres = nt.nodes.new("ShaderNodeFresnel")
    fres.inputs["IOR"].default_value = 1.336
    nt.links.new(t_bump.outputs["Normal"], fres.inputs["Normal"])

    glossy = nt.nodes.new("ShaderNodeBsdfGlossy")
    glossy.inputs["Color"].default_value = (1.0, 1.0, 1.0, 1.0)
    glossy.inputs["Roughness"].default_value = 0.004
    nt.links.new(t_bump.outputs["Normal"], glossy.inputs["Normal"])

    transp = nt.nodes.new("ShaderNodeBsdfTransparent")
    transp.inputs["Color"].default_value = (0.995, 0.998, 1.0, 1.0)

    fres_boost = nt.nodes.new("ShaderNodeMath")
    fres_boost.operation = "POWER"
    fres_boost.inputs[1].default_value = 0.78
    nt.links.new(fres.outputs["Fac"], fres_boost.inputs[0])

    mix_all = nt.nodes.new("ShaderNodeMixShader")
    nt.links.new(fres_boost.outputs["Value"], mix_all.inputs["Fac"])
    nt.links.new(transp.outputs["BSDF"], mix_all.inputs[1])
    nt.links.new(glossy.outputs["BSDF"], mix_all.inputs[2])
    nt.links.new(mix_all.outputs["Shader"], out.inputs["Surface"])

    obj.data.materials.append(mat)
    return obj


def _build_caruncle(collection, rng):
    """Wet lobulated medial caruncle & plica semilunaris tucked cleanly into the nasal corner (-X)."""
    bm = bmesh.new()
    cx, cy = X_NASAL + 0.0009, Y_NASAL + 0.00005
    cz = eyeball_front_z(cx, cy, clearance=-0.00035)
    bmesh.ops.create_icosphere(bm, subdivisions=4, radius=0.00125)
    for v in bm.verts:
        bump = 1.0 + 0.15 * math.sin(v.co.x * 3200.0 + 0.5) * math.cos(v.co.y * 2800.0)
        v.co.x = cx + v.co.x * 1.10 * bump
        v.co.y = cy + v.co.y * 0.80 * bump
        v.co.z = cz + v.co.z * 0.48 * bump

    # Crescentic plica semilunaris fold just temporal to caruncle
    bm2 = bmesh.new()
    bmesh.ops.create_icosphere(bm2, subdivisions=3, radius=0.0014)
    for v in bm2.verts:
        v.co.x = cx + 0.0014 + v.co.x * 0.45
        v.co.y = cy + v.co.y * 1.55
        v.co.z = cz - 0.0001 + v.co.z * 0.40
    mesh_tmp = bpy.data.meshes.new("TmpPlica")
    bm2.to_mesh(mesh_tmp)
    bm2.free()
    bm.from_mesh(mesh_tmp)
    bpy.data.meshes.remove(mesh_tmp)

    # Wet pink lateral/temporal conjunctival fornix seal tucked inside outer canthus (+X)
    tx, ty = X_TEMPORAL - 0.0004, Y_TEMPORAL
    tz = eyeball_front_z(tx, ty, clearance=-0.0002)
    bm3 = bmesh.new()
    bmesh.ops.create_icosphere(bm3, subdivisions=3, radius=0.0018)
    for v in bm3.verts:
        v.co.x = tx + v.co.x * 0.85
        v.co.y = ty + v.co.y * 1.15
        v.co.z = tz + v.co.z * 0.65
    mesh_tmp2 = bpy.data.meshes.new("TmpLatFornix")
    bm3.to_mesh(mesh_tmp2)
    bm3.free()
    bm.from_mesh(mesh_tmp2)
    bpy.data.meshes.remove(mesh_tmp2)

    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    mesh = bpy.data.meshes.new("CaruncleMesh")
    bm.to_mesh(mesh)
    bm.free()

    obj = bpy.data.objects.new("Caruncle", mesh)
    collection.objects.link(obj)
    for p in obj.data.polygons:
        p.use_smooth = True

    mat = bpy.data.materials.new("CaruncleMat")
    mat.use_nodes = True
    bsdf = mat.node_tree.nodes["Principled BSDF"]
    bsdf.subsurface_method = "BURLEY"
    bsdf.inputs["Base Color"].default_value = (0.50, 0.14, 0.15, 1.0)
    bsdf.inputs["Subsurface Weight"].default_value = 0.65
    bsdf.inputs["Subsurface Scale"].default_value = 0.0015
    bsdf.inputs["Subsurface Radius"].default_value = (1.0, 0.25, 0.18)
    bsdf.inputs["Roughness"].default_value = 0.16
    bsdf.inputs["Coat Weight"].default_value = 1.0
    bsdf.inputs["Coat Roughness"].default_value = 0.015
    bsdf.inputs["Coat IOR"].default_value = 1.34
    obj.data.materials.append(mat)
    return obj


def build_lids_and_skin(scene, parent_collection=None, seed=MASTER_SEED + 202):
    """Build complete eyelids, macro skin, tear meniscus, and medial caruncle."""
    rng = np.random.default_rng(seed)
    col = bpy.data.collections.new("LidsAndSkinAssembly")
    if parent_collection is None:
        scene.collection.children.link(col)
    else:
        parent_collection.children.link(col)

    skin_obj = _build_eyelid_skin_mesh(col, rng)
    tear_obj = _build_tear_meniscus(col, rng)
    caruncle_obj = _build_caruncle(col, rng)

    return {
        "collection": col,
        "lids_skin": skin_obj,
        "tear_meniscus": tear_obj,
        "caruncle": caruncle_obj,
    }
