"""Modular builder for the anatomical human Cornea (watch-crystal optical dome).

Anatomy (real-world SI meters):
  - 11.7 mm visible limbus diameter (r = 5.85 mm), R = 7.8 mm radius of curvature, ~2.64 mm true bulge, IOR 1.376.
  - Pure optical R = 7.8 mm spherical dome extending slightly to r = 6.20 mm so its outer rim tucks invisibly
    behind the feathered translucent scleral limbal bevel (exact human watch-crystal corneoscleral anatomy!).
  - Single pure Glass BSDF (IOR 1.376, Roughness 0.0022) with is_caustics_caster = True for exact Cycles MNEE caustics.
"""
import math
import bpy
import bmesh
from mathutils import Vector

from constants import (
    CORNEA_CENTER_Z,
    CORNEA_IOR,
    CORNEA_RADIUS,
)
from render_utils import orient_faces_outward


def smax_c2(a: float, b: float, k: float = 0.00042) -> float:
    """Strictly C2-smooth convex polynomial maximum (rounds the 19-deg corneoscleral sulcus with zero trench/kink)."""
    h = max(k - abs(a - b), 0.0) / k
    return max(a, b) + h * h * h * k * (1.0 / 6.0)


def _create_cornea_dome(collection, u_seg=224, v_seg=72):
    """Build pure R = 7.8 mm optical cornea dome extending to r = 6.22 mm (tucked behind sclera bevel)."""
    r_max = 0.00622
    theta_max = math.asin(r_max / CORNEA_RADIUS)

    bm = bmesh.new()
    apex = bm.verts.new((0.0, 0.0, CORNEA_CENTER_Z + CORNEA_RADIUS))
    rings = []

    for iv in range(1, v_seg + 1):
        # Smooth polar spacing with extra density near the limbus
        f = iv / v_seg
        theta = theta_max * (f ** 0.92)
        r = CORNEA_RADIUS * math.sin(theta)
        z = CORNEA_CENTER_Z + CORNEA_RADIUS * math.cos(theta)
        ring = []
        for iu in range(u_seg):
            phi = 2.0 * math.pi * iu / u_seg
            ring.append(bm.verts.new((r * math.cos(phi), r * math.sin(phi), z)))
        rings.append(ring)

    first = rings[0]
    for iu in range(u_seg):
        bm.faces.new((apex, first[iu], first[(iu + 1) % u_seg]))
    for ir in range(len(rings) - 1):
        ra, rb = rings[ir], rings[ir + 1]
        for iu in range(u_seg):
            jn = (iu + 1) % u_seg
            bm.faces.new((ra[iu], rb[iu], rb[jn], ra[jn]))

    orient_faces_outward(bm, Vector((0.0, 0.0, CORNEA_CENTER_Z)))
    mesh = bpy.data.meshes.new("CorneaDomeMesh")
    bm.to_mesh(mesh)
    bm.free()

    obj = bpy.data.objects.new("CorneaDome", mesh)
    collection.objects.link(obj)
    for p in obj.data.polygons:
        p.use_smooth = True

    # Single pure Glass BSDF (IOR 1.376, Roughness 0.0022) — 100% compliant with Cycles MNEE shadow caustics!
    mat = bpy.data.materials.new("CorneaMat")
    mat.use_nodes = True
    nt = mat.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    glass = nt.nodes.new("ShaderNodeBsdfGlass")
    glass.inputs["Color"].default_value = (0.996, 0.998, 1.0, 1.0)
    glass.inputs["Roughness"].default_value = 0.0022
    glass.inputs["IOR"].default_value = CORNEA_IOR
    nt.links.new(glass.outputs["BSDF"], out.inputs["Surface"])

    obj.data.materials.append(mat)
    obj.cycles.is_caustics_caster = True
    return obj


def build_cornea(scene, parent_collection=None):
    """Build anatomical watch-crystal Cornea dome (R = 7.8 mm, IOR 1.376, tucked cleanly into scleral limbal bevel)."""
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
