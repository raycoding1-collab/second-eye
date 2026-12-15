"""Inspect Blender 4.5.18 LTS Python API properties for Cycles, Shaders, Compositor, and Color Management."""
import bpy
import sys
import numpy

print("Blender:", bpy.app.version_string)
print("Python:", sys.version.split()[0], "NumPy:", numpy.__version__)

scene = bpy.context.scene
scene.render.engine = "CYCLES"
c = scene.cycles

print("\n=== CYCLES RENDER PROPERTIES ===")
for prop in [
    "device", "samples", "use_adaptive_sampling", "adaptive_threshold", "adaptive_min_samples",
    "use_denoising", "denoiser", "denoising_input_passes", "denoising_prefilter", "denoising_use_gpu",
    "caustics_reflective", "caustics_refractive", "blur_glossy",
    "max_bounces", "diffuse_bounces", "glossy_bounces", "transmission_bounces",
    "volume_bounces", "transparent_max_bounces", "sample_clamp_direct", "sample_clamp_indirect",
    "use_guiding", "guiding_distribution_type", "use_light_tree", "use_denoising",
]:
    if hasattr(c, prop):
        p = c.bl_rna.properties[prop]
        enum_vals = [i.identifier for i in p.enum_items] if p.type == "ENUM" else None
        print(f"  cycles.{prop} = {getattr(c, prop)!r} (type={p.type}, enums={enum_vals})")
    else:
        print(f"  cycles.{prop} MISSING")

print("\n=== OBJECT & LIGHT CAUSTICS PROPERTIES ===")
obj = bpy.data.objects[0]
for prop in [
    "is_caustics_caster", "is_caustics_receiver", "is_shadow_catcher",
    "visible_camera", "visible_diffuse", "visible_glossy", "visible_transmission", "visible_shadow",
]:
    print(f"  obj.{prop}: {hasattr(obj, prop)} -> {getattr(obj, prop, None)}")
    print(f"  obj.cycles.{prop}: {hasattr(obj.cycles, prop)} -> {getattr(obj.cycles, prop, None)}")

light_data = bpy.data.lights.new("TestLight", "AREA")
for prop in ["use_shadow", "use_multiple_importance_sampling", "is_caustics_light", "cast_shadow", "spread"]:
    print(f"  light.{prop}: {hasattr(light_data, prop)} -> {getattr(light_data, prop, None)}")
    print(f"  light.cycles.{prop}: {hasattr(light_data.cycles, prop)} -> {getattr(light_data.cycles, prop, None)}")

print("\n=== COLOR MANAGEMENT (AgX) ===")
vs = scene.view_settings
print("  view_transforms:", [i.identifier for i in vs.bl_rna.properties["view_transform"].enum_items])
vs.view_transform = "AgX"
print("  AgX looks:", [i.identifier for i in vs.bl_rna.properties["look"].enum_items])

print("\n=== PRINCIPLED BSDF INPUTS ===")
mat = bpy.data.materials.new("TestMat")
mat.use_nodes = True
bsdf = mat.node_tree.nodes.get("Principled BSDF")
for inp in bsdf.inputs:
    val = getattr(inp, "default_value", None)
    if val is not None and hasattr(val, "__len__"):
        val = tuple(round(x, 3) for x in val)
    print(f"  [{inp.identifier}] name={inp.name!r} type={inp.type} default={val}")

print("\n=== MATERIAL DISPLACEMENT ===")
for prop in ["displacement_method", "surface_render_method"]:
    if hasattr(mat, prop):
        p = mat.bl_rna.properties[prop]
        print(f"  mat.{prop} = {getattr(mat, prop)!r}, enums={[i.identifier for i in p.enum_items]}")
    if hasattr(mat.cycles, prop):
        p = mat.cycles.bl_rna.properties[prop]
        print(f"  mat.cycles.{prop} = {getattr(mat.cycles, prop)!r}, enums={[i.identifier for i in p.enum_items]}")

print("\n=== COMPOSITOR GLARE & LENS DISTORTION ===")
scene.use_nodes = True
tree = scene.node_tree
g = tree.nodes.new("CompositorNodeGlare")
print("  Glare inputs:", [(i.name, i.type) for i in g.inputs])
print(
    "  Glare props:",
    [
        (p.identifier, [e.identifier for e in p.enum_items] if p.type == "ENUM" else p.type)
        for p in g.bl_rna.properties
        if p.identifier in ("glare_type", "quality", "threshold", "size", "mix")
    ],
)
ld = tree.nodes.new("CompositorNodeLensdist")
print("  Lensdist inputs:", [(i.name, i.type) for i in ld.inputs])
print("  Lensdist props:", [(p.identifier, [e.identifier for e in p.enum_items] if p.type == "ENUM" else p.type)
                            for p in ld.bl_rna.properties if p.identifier in ("distortion_type", "use_fit", "use_jitter", "use_projector")])
