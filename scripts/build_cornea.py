"""Modular builder for the anatomical human cornea (11.7 mm wide, R=7.8 mm, 2.64 mm bulge, IOR 1.376) and soft optical limbus transition.

Follows all Blender 4.5.18 MNEE shadow caustics constraints:
  - Smooth outward normals (explicitly oriented, never relying on open-shell recalc)
  - Single clean Glass BSDF on CorneaDome (IOR = 1.376)
  - Separate non-shadow-casting LimbusVeil for the real smoky corneoscleral optical bevel (no hard CAD outline)
"""
import math
import bpy
import bmesh
from mathutils import Vector

from constants import (
    CORNEA_APEX_Z,
    CORNEA_CENTER_Z,
    CORNEA_IOR,
    CORNEA_LIMBUS_RADIUS,
    CORNEA_RADIUS,
    EYEBALL_RADIUS,
    SCLERA_CENTER_Z,
)
from render_utils import orient_faces_outward


def _create_cornea_dome(collection, u_seg=192, v_seg=64):
    """Smooth refractive corneal dome (R = 7.8 mm, bulge 2.64 mm, smooth fillet into sclera at r = 5.85..6.15 mm)."""
    r_sph = CORNEA_RADIUS
    r_limb = CORNEA_LIMBUS_RADIUS
    z_c = CORNEA_CENTER_Z
    # Extend 4 degrees past limbus along the true smooth R=7.8mm sphere (tucks cleanly behind sclera -> zero light leak!)
    theta_max = math.asin(r_limb / r_sph) + math.radians(4.5)

    bm = bmesh.new()
    apex = bm.verts.new((0.0, 0.0, CORNEA_APEX_Z))
    rings = []

    for iv in range(1, v_seg + 1):
        u = iv / v_seg
        t = u * theta_max
        r = r_sph * math.sin(t)
        z = z_c + r_sph * math.cos(t)
        ring = []
        for iu in range(u_seg):
            phi = 2.0 * math.pi * iu / u_seg
            ring.append(bm.verts.new((r * math.cos(phi), r * math.sin(phi), z)))
        rings.append(ring)

    first = rings[0]
    for iu in range(u_seg):
        bm.faces.new((apex, first[iu], first[(iu + 1) % u_seg]))
    for ir in range(len(rings) - 1):
        r0, r1 = rings[ir], rings[ir + 1]
        for iu in range(u_seg):
            jn = (iu + 1) % u_seg
            bm.faces.new((r0[iu], r1[iu], r1[jn], r0[jn]))

    orient_faces_outward(bm, Vector((0.0, 0.0, z_c)))
    mesh = bpy.data.meshes.new("CorneaDomeMesh")
    bm.to_mesh(mesh)
    bm.free()

    obj = bpy.data.objects.new("CorneaDome", mesh)
    collection.objects.link(obj)
    for p in obj.data.polygons:
        p.use_smooth = True

    # Single pure Glass BSDF (IOR 1.376) — required for exact Cycles MNEE shadow caustics!
    mat = bpy.data.materials.new("CorneaMat")
    mat.use_nodes = True
    nt = mat.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    glass = nt.nodes.new("ShaderNodeBsdfGlass")
    glass.inputs["Color"].default_value = (0.994, 0.997, 1.0, 1.0)
    glass.inputs["Roughness"].default_value = 0.0025
    glass.inputs["IOR"].default_value = CORNEA_IOR
    nt.links.new(glass.outputs["BSDF"], out.inputs["Surface"])

    obj.data.materials.append(mat)
    obj.cycles.is_caustics_caster = True
    return obj


def _create_limbus_veil(collection, u_seg=192, r_seg=22):
    """Soft, feathery optical corneoscleral limbus bevel (eliminates any hard CG iris outline without disturbing MNEE).
    Models the real overhanging translucent scleral collagen bevel (0.85 mm wide) that softly blurs the dark iris rim into the sclera.
    """
    r_in = 0.00500
    r_out = 0.00630
    bm = bmesh.new()
    rings = []
    for ir in range(r_seg + 1):
        f = ir / r_seg
        r = r_in + f * (r_out - r_in)
        if r <= CORNEA_LIMBUS_RADIUS:
            z = CORNEA_CENTER_Z + math.sqrt(max(CORNEA_RADIUS**2 - r**2, 1e-9)) - 0.00010
        else:
            z = SCLERA_CENTER_Z + math.sqrt(max(EYEBALL_RADIUS**2 - r**2, 1e-9)) + 0.00003
        ring = []
        for iu in range(u_seg):
            phi = 2.0 * math.pi * iu / u_seg
            ring.append(bm.verts.new((r * math.cos(phi), r * math.sin(phi), z)))
        rings.append(ring)

    for ir in range(r_seg):
        r0, r1 = rings[ir], rings[ir + 1]
        for iu in range(u_seg):
            jn = (iu + 1) % u_seg
            bm.faces.new((r0[iu], r0[jn], r1[jn], r1[iu]))

    orient_faces_outward(bm, Vector((0.0, 0.0, CORNEA_CENTER_Z)))
    mesh = bpy.data.meshes.new("LimbusVeilMesh")
    bm.to_mesh(mesh)
    bm.free()

    obj = bpy.data.objects.new("LimbusVeil", mesh)
    collection.objects.link(obj)
    for p in obj.data.polygons:
        p.use_smooth = True

    obj.visible_shadow = False

    mat = bpy.data.materials.new("LimbusVeilMat")
    mat.use_nodes = True
    nt = mat.node_tree
    nt.nodes.clear()

    out = nt.nodes.new("ShaderNodeOutputMaterial")
    mix_sh = nt.nodes.new("ShaderNodeMixShader")
    transp = nt.nodes.new("ShaderNodeBsdfTransparent")
    bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
    bsdf.inputs["Roughness"].default_value = 0.25
    bsdf.inputs["Specular IOR Level"].default_value = 0.12
    bsdf.inputs["Coat Weight"].default_value = 0.85
    bsdf.inputs["Coat Roughness"].default_value = 0.02

    tc = nt.nodes.new("ShaderNodeTexCoord")
    sep = nt.nodes.new("ShaderNodeSeparateXYZ")
    nt.links.new(tc.outputs["Object"], sep.inputs["Vector"])
    comb = nt.nodes.new("ShaderNodeCombineXYZ")
    nt.links.new(sep.outputs["X"], comb.inputs["X"])
    nt.links.new(sep.outputs["Y"], comb.inputs["Y"])
    vlen = nt.nodes.new("ShaderNodeVectorMath")
    vlen.operation = "LENGTH"
    nt.links.new(comb.outputs["Vector"], vlen.inputs[0])

    # Organic radial irregularity (~0.16 mm micro-feathered edge)
    noise = nt.nodes.new("ShaderNodeTexNoise")
    noise.inputs["Scale"].default_value = 280.0
    noise.inputs["Detail"].default_value = 5.0
    nt.links.new(tc.outputs["Object"], noise.inputs["Vector"])
    n_sub = nt.nodes.new("ShaderNodeMath")
    n_sub.operation = "SUBTRACT"
    n_sub.inputs[1].default_value = 0.5
    nt.links.new(noise.outputs["Fac"], n_sub.inputs[0])
    n_mul = nt.nodes.new("ShaderNodeMath")
    n_mul.operation = "MULTIPLY"
    n_mul.inputs[1].default_value = 0.00032
    nt.links.new(n_sub.outputs["Value"], n_mul.inputs[0])
    r_pert = nt.nodes.new("ShaderNodeMath")
    r_pert.operation = "ADD"
    nt.links.new(vlen.outputs["Value"], r_pert.inputs[0])
    nt.links.new(n_mul.outputs["Value"], r_pert.inputs[1])

    mrange = nt.nodes.new("ShaderNodeMapRange")
    mrange.inputs["From Min"].default_value = r_in + 0.00005
    mrange.inputs["From Max"].default_value = r_out - 0.00005
    mrange.clamp = True
    nt.links.new(r_pert.outputs["Value"], mrange.inputs["Value"])

    # Color transition across the limbus bevel: dark smoky blue-charcoal inside -> cool milky-grey sclera outside!
    col_ramp = nt.nodes.new("ShaderNodeValToRGB")
    ccr = col_ramp.color_ramp
    ccr.interpolation = "B_SPLINE"
    ccr.elements[0].position = 0.0
    ccr.elements[0].color = (0.012, 0.024, 0.052, 1.0)   # dark smoky glacial charcoal inner rim
    ce1 = ccr.elements.new(0.45)
    ce1.color = (0.14, 0.17, 0.22, 1.0)                  # cool bluish-grey corneoscleral transition
    ccr.elements[1].position = 0.85
    ccr.elements[1].color = (0.44, 0.43, 0.42, 1.0)      # soft off-white overhanging sclera bevel!
    nt.links.new(mrange.outputs["Result"], col_ramp.inputs["Fac"])
    nt.links.new(col_ramp.outputs["Color"], bsdf.inputs["Base Color"])

    # Smooth opacity feathering: 0 inside iris, rises smoothly across 5.3-5.95 mm to veil the hard seam, fades cleanly onto sclera
    alpha_ramp = nt.nodes.new("ShaderNodeValToRGB")
    cr = alpha_ramp.color_ramp
    cr.interpolation = "B_SPLINE"
    cr.elements[0].position = 0.0
    cr.elements[0].color = (0.0, 0.0, 0.0, 1.0)
    e1 = cr.elements.new(0.32)
    e1.color = (0.35, 0.35, 0.35, 1.0)
    e2 = cr.elements.new(0.65)
    e2.color = (0.90, 0.90, 0.90, 1.0)
    e3 = cr.elements.new(0.84)
    e3.color = (0.55, 0.55, 0.55, 1.0)
    cr.elements[1].position = 1.0
    cr.elements[1].color = (0.0, 0.0, 0.0, 1.0)
    nt.links.new(mrange.outputs["Result"], alpha_ramp.inputs["Fac"])

    nt.links.new(alpha_ramp.outputs["Color"], mix_sh.inputs["Fac"])
    nt.links.new(transp.outputs["BSDF"], mix_sh.inputs[1])
    nt.links.new(bsdf.outputs["BSDF"], mix_sh.inputs[2])
    nt.links.new(mix_sh.outputs["Shader"], out.inputs["Surface"])

    obj.data.materials.append(mat)
    return obj


def build_cornea(scene, parent_collection=None):
    """Build anatomical cornea dome + soft optical limbus veil."""
    col = bpy.data.collections.new("CorneaAssembly")
    if parent_collection is None:
        scene.collection.children.link(col)
    else:
        parent_collection.children.link(col)

    dome = _create_cornea_dome(col)
    veil = _create_limbus_veil(col)
    return {
        "collection": col,
        "cornea_dome": dome,
        "limbus_veil": veil,
    }
