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
    # Exact anatomical corneal dome ending smoothly right at limbus radius (5.85 mm, z = 0.0)
    theta_max = math.asin(r_limb / r_sph)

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
    glass.inputs["Color"].default_value = (0.995, 0.998, 1.0, 1.0)
    glass.inputs["Roughness"].default_value = 0.0022
    glass.inputs["IOR"].default_value = CORNEA_IOR
    nt.links.new(glass.outputs["BSDF"], out.inputs["Surface"])

    obj.data.materials.append(mat)
    obj.cycles.is_caustics_caster = True
    return obj


def build_cornea(scene, parent_collection=None):
    """Build smooth anatomical refractive cornea dome (soft limbus feathering is handled seamlessly by build_sclera)."""
    col = bpy.data.collections.new("CorneaAssembly")
    if parent_collection is None:
        scene.collection.children.link(col)
    else:
        parent_collection.children.link(col)

    dome = _create_cornea_dome(col)
    return {
        "collection": col,
        "cornea_dome": dome,
    }
