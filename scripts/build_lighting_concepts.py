"""Modular Step 4 lighting & believable corneal reflection environments for three bold, non-stock concepts:
  - concept_a_threshold      : Tall narrow storm-glass doorway + iron transom, raking late-afternoon warm shaft (+66 az, +14 el)
  - concept_b_inverted_crown : Low raking tungsten/ember beam (+54 az, -18 el) focusing an inverted upper-left caustic crown under the lid
  - concept_c_north_aperture : Steep angled roof skylight + distant branch silhouette (+58 az, +36 el), double-crescent caustic & tear echo

Every concept uses:
  - One motivated directional key light (is_caustics_light = True) + strong negative fill (near-black room)
  - Warm light on surrounding skin contrasting against the cold physical Tyndall-blue glacial iris
  - Believable 3D curved environment reflection geometry (NEVER a plain studio softbox)
  - Zero emission on the iris
"""
import math
import bpy
import bmesh
from mathutils import Vector

from constants import CORNEA_APEX_Z, IRIS_BASE_Z
from render_utils import orient_toward


def _setup_negative_fill_world(scene, tint=(0.0025, 0.0038, 0.0065), strength=0.32):
    """Deep, quiet negative-fill diffuse room + dim realistic textured interior room for glossy reflections
    (gives real corneal veiling glare, lifted velvet-charcoal pupil, and wet conjunctival micro-highlights!).
    """
    world = bpy.data.worlds.new("EyeNegativeFillWorld")
    scene.world = world
    world.use_nodes = True
    nt = world.node_tree
    nt.nodes.clear()

    out = nt.nodes.new("ShaderNodeOutputWorld")
    bg_diff = nt.nodes.new("ShaderNodeBackground")
    bg_diff.inputs["Color"].default_value = (*tint, 1.0)
    bg_diff.inputs["Strength"].default_value = strength

    # Dim textured architectural room gradient seen ONLY by glossy reflections (cornea, wet sclera, tear line!)
    tc = nt.nodes.new("ShaderNodeTexCoord")
    sep = nt.nodes.new("ShaderNodeSeparateXYZ")
    nt.links.new(tc.outputs["Generated"], sep.inputs["Vector"])

    room_noise = nt.nodes.new("ShaderNodeTexNoise")
    room_noise.inputs["Scale"].default_value = 6.0
    room_noise.inputs["Detail"].default_value = 4.0
    nt.links.new(tc.outputs["Generated"], room_noise.inputs["Vector"])

    # Soft cool ceiling/upper-wall tone + subtle dark floor -> realistic wet micro-glints across sclera & cornea!
    mix_z = nt.nodes.new("ShaderNodeMix")
    mix_z.data_type = "FLOAT"
    mix_z.inputs["Factor"].default_value = 0.25
    nt.links.new(sep.outputs["Z"], mix_z.inputs["A"])
    nt.links.new(room_noise.outputs["Fac"], mix_z.inputs["B"])

    room_ramp = nt.nodes.new("ShaderNodeValToRGB")
    rcr = room_ramp.color_ramp
    rcr.elements[0].position = 0.15
    rcr.elements[0].color = (0.06, 0.072, 0.090, 1.0)
    re1 = rcr.elements.new(0.58)
    re1.color = (0.18, 0.21, 0.25, 1.0)
    rcr.elements[1].position = 0.88
    rcr.elements[1].color = (0.46, 0.52, 0.60, 1.0)
    nt.links.new(mix_z.outputs["Result"], room_ramp.inputs["Fac"])

    bg_gloss = nt.nodes.new("ShaderNodeBackground")
    bg_gloss.inputs["Strength"].default_value = 0.38
    nt.links.new(room_ramp.outputs["Color"], bg_gloss.inputs["Color"])

    lp = nt.nodes.new("ShaderNodeLightPath")
    mix_w = nt.nodes.new("ShaderNodeMixShader")
    nt.links.new(lp.outputs["Is Glossy Ray"], mix_w.inputs["Fac"])
    nt.links.new(bg_diff.outputs["Background"], mix_w.inputs[1])
    nt.links.new(bg_gloss.outputs["Background"], mix_w.inputs[2])
    nt.links.new(mix_w.outputs["Shader"], out.inputs["Surface"])
    return world


def _make_emission_mat(name, color, strength):
    mat = bpy.data.materials.new(name)
    mat.use_nodes = True
    nt = mat.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    em = nt.nodes.new("ShaderNodeEmission")
    em.inputs["Color"].default_value = (*color, 1.0)
    em.inputs["Strength"].default_value = strength
    nt.links.new(em.outputs["Emission"], out.inputs["Surface"])
    return mat


def _make_sky_gradient_mat(name, top_col, mid_col, bot_col, strength=7.5):
    """Natural vertical outdoor sky-to-horizon luminance gradient for believable corneal reflection."""
    mat = bpy.data.materials.new(name)
    mat.use_nodes = True
    nt = mat.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    em = nt.nodes.new("ShaderNodeEmission")
    em.inputs["Strength"].default_value = strength

    tc = nt.nodes.new("ShaderNodeTexCoord")
    sep = nt.nodes.new("ShaderNodeSeparateXYZ")
    nt.links.new(tc.outputs["Generated"], sep.inputs["Vector"])

    # Subtle realistic cloud/haze modulation (no hard flat CG rectangle!)
    noise = nt.nodes.new("ShaderNodeTexNoise")
    noise.inputs["Scale"].default_value = 3.8
    noise.inputs["Detail"].default_value = 4.0
    noise.inputs["Roughness"].default_value = 0.55
    nt.links.new(tc.outputs["Generated"], noise.inputs["Vector"])

    mix_y = nt.nodes.new("ShaderNodeMix")
    mix_y.data_type = "FLOAT"
    mix_y.inputs["Factor"].default_value = 0.14
    nt.links.new(sep.outputs["Y"], mix_y.inputs["A"])
    nt.links.new(noise.outputs["Fac"], mix_y.inputs["B"])

    ramp = nt.nodes.new("ShaderNodeValToRGB")
    cr = ramp.color_ramp
    cr.elements[0].position = 0.0
    cr.elements[0].color = (*bot_col, 1.0)
    e1 = cr.elements.new(0.42)
    e1.color = (*mid_col, 1.0)
    cr.elements[1].position = 1.0
    cr.elements[1].color = (*top_col, 1.0)
    nt.links.new(mix_y.outputs["Result"], ramp.inputs["Fac"])

    nt.links.new(ramp.outputs["Color"], em.inputs["Color"])
    nt.links.new(em.outputs["Emission"], out.inputs["Surface"])
    return mat


def _make_dark_silhouette_mat(name):
    mat = bpy.data.materials.new(name)
    mat.use_nodes = True
    bsdf = mat.node_tree.nodes["Principled BSDF"]
    bsdf.inputs["Base Color"].default_value = (0.008, 0.010, 0.014, 1.0)
    bsdf.inputs["Roughness"].default_value = 0.9
    return mat


def _add_reflection_plane(col, name, parent, loc, scale, mat, rot_z=0.0):
    bpy.ops.mesh.primitive_plane_add(size=1.0)
    p = bpy.context.active_object
    p.name = name
    for c in list(p.users_collection):
        c.objects.unlink(p)
    col.objects.link(p)
    p.scale = (scale[0], scale[1], 1.0)
    p.location = loc
    p.rotation_euler = (0.0, 0.0, rot_z)
    p.parent = parent
    p.data.materials.append(mat)
    # Reflection-only environment prop so the motivated key light remains the clean physical illuminant
    p.visible_camera = False
    p.visible_diffuse = False
    p.visible_transmission = False
    p.visible_shadow = False
    return p


def _add_key_light(col, name, loc, target, energy, color, spot_deg=34.0, soft_size=0.014, spread=None):
    ld = bpy.data.lights.new(name, type="SPOT")
    ld.energy = energy
    ld.color = color
    ld.shadow_soft_size = soft_size
    ld.spot_size = math.radians(spot_deg)
    ld.spot_blend = 0.42
    ld.cycles.is_caustics_light = True
    obj = bpy.data.objects.new(name, ld)
    col.objects.link(obj)
    obj.location = Vector(loc)
    orient_toward(obj, target)
    return obj


def _add_subtle_cool_sky_bounce(col, loc=(-0.09, 0.06, 0.08), energy=0.65, color=(0.55, 0.72, 0.95)):
    """Tiny, heavily restrained ambient cool bounce from the doorway/window sky (keeps shadows deep & quiet)."""
    ld = bpy.data.lights.new("SubtleSkyBounce", type="AREA")
    ld.shape = "RECTANGLE"
    ld.size = 0.08
    ld.size_y = 0.12
    ld.energy = energy
    ld.color = color
    ld.spread = math.radians(65)
    ld.cycles.is_caustics_light = False
    obj = bpy.data.objects.new("SubtleSkyBounce", ld)
    col.objects.link(obj)
    obj.location = Vector(loc)
    orient_toward(obj, (0.0, 0.0, 0.0))
    # Never reflect bounce fill area lights as fake rectangular softboxes on the cornea!
    obj.visible_glossy = False
    return obj


def _add_micro_tear_bead(col, x=-0.0022, y=-0.00525, r=0.00028):
    """Concept A signature detail: a single tiny liquid tear bead suspended at the lower limbus-meniscus lip."""
    bm = bmesh.new()
    bmesh.ops.create_uvsphere(bm, u_segments=32, v_segments=16, radius=r)
    for v in bm.verts:
        v.co.x *= 1.25
        v.co.y *= 0.85
        v.co.z *= 0.95
    mesh = bpy.data.meshes.new("MicroTearBeadMesh")
    bm.to_mesh(mesh)
    bm.free()
    obj = bpy.data.objects.new("MicroTearBead", mesh)
    col.objects.link(obj)
    from build_lids_and_skin import eyeball_front_z
    z = eyeball_front_z(x, y, clearance=0.00028)
    obj.location = (x, y, z)
    for p in obj.data.polygons:
        p.use_smooth = True
    obj.visible_shadow = False

    mat = bpy.data.materials.new("MicroTearBeadMat")
    mat.use_nodes = True
    nt = mat.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    glass = nt.nodes.new("ShaderNodeBsdfGlass")
    glass.inputs["Color"].default_value = (1.0, 1.0, 1.0, 1.0)
    glass.inputs["Roughness"].default_value = 0.002
    glass.inputs["IOR"].default_value = 1.336
    nt.links.new(glass.outputs["BSDF"], out.inputs["Surface"])
    obj.data.materials.append(mat)
    return obj


# ---------------------------------------------------------------------------
# Three Distinct Artistic Concepts (Step 4)
# ---------------------------------------------------------------------------

def _add_negative_fill_flag(col, name, loc, scale, rot_euler):
    """Physical cinematographer's black Duvetyne flag/cutter shaping the raking beam so surrounding skin stays dark and quiet."""
    bpy.ops.mesh.primitive_plane_add(size=1.0)
    f = bpy.context.active_object
    f.name = name
    for c in list(f.users_collection):
        c.objects.unlink(f)
    col.objects.link(f)
    f.location = Vector(loc)
    f.scale = (*scale, 1.0)
    f.rotation_euler = rot_euler
    f.visible_camera = False
    f.visible_glossy = False
    f.visible_diffuse = False
    f.visible_transmission = False
    f.visible_shadow = True
    f.data.materials.append(_make_dark_silhouette_mat(name + "Mat"))
    return f


def setup_concept_a_threshold(scene, parent_collection=None):
    """Concept A — 'The Threshold':
    Tall narrow storm-glass doorway slit with dark iron transom & overcast cold horizon reflected on upper-right corneal shoulder
    (leaving the pitch-black pupil completely unobstructed & piercing); tightly flagged raking golden-amber shaft driving a
    blazing glacial-blue caustic crescent across the left iris while plunging surrounding brow/cheek into moody shadow.
    """
    col = bpy.data.collections.new("LightingConceptA_Threshold")
    (scene.collection if parent_collection is None else parent_collection).children.link(col)

    _setup_negative_fill_world(scene, tint=(0.0010, 0.0015, 0.0028), strength=0.08)

    # Dramatic raking golden-amber shaft from extreme right (+X, low elevation): carves deep 3D shadow relief across
    # displaced iris ridges, breaks radial uniformity, and blasts a physical MNEE caustic crescent across the left/lower iris!
    key_obj = _add_key_light(
        col,
        "ThresholdKey",
        loc=(0.175, 0.018, 0.036),
        target=(-0.0025, -0.0006, 0.0),
        energy=27.0,
        color=(1.0, 0.70, 0.40),  # Rich warm ~2900K raking late-afternoon beam against cold glacier blue!
        spot_deg=8.6,
        soft_size=0.011,
    )
    key_obj.data.spot_blend = 0.55
    # Prevent a bare circular spotlight disk in the cornea mirror: the storm-glass window below provides the exact motivated catchlight!
    key_obj.visible_glossy = False

    # Whisper-quiet fill bounces (glossy-hidden!) so shadows stay deep warm-umber without reading muddy grey or flat-lit
    _add_subtle_cool_sky_bounce(col, loc=(0.03, 0.07, 0.11), energy=0.025, color=(0.55, 0.72, 0.95))
    _add_subtle_cool_sky_bounce(col, loc=(-0.09, -0.02, 0.09), energy=0.040, color=(0.95, 0.58, 0.34))

    # Physical cinematographer's Duvetyne top & lower cutter flags: shape the beam into a tight dramatic slit across the eye!
    _add_negative_fill_flag(col, "TopBrowFlag", (0.048, 0.0195, 0.030), (0.07, 0.035), (0.22, 0.42, 0.0))
    _add_negative_fill_flag(col, "BottomCheekFlag", (0.048, -0.0165, 0.029), (0.07, 0.035), (-0.22, 0.42, 0.0))

    # Believable, unforgettable 3D World Reflection on the Cornea (NEVER a plain white softbox rectangle!):
    # True HDR outdoor arched storm-window positioned via spherical cornea mirror law for the 9.5-deg oblique macro camera:
    # Strength=135 -> * 2.6% corneal Fresnel = ~3.5 linear crisp HDR wet specular punch!
    # Curving over the 7.8 mm cornea dome: silver storm-cloud break, burning warm amber horizon slit,
    # razor-crisp curved black iron mullions, arched top spandrels, and dark angled distant roofline silhouette!
    env_parent = bpy.data.objects.new("ThresholdEnvReflection", None)
    col.objects.link(env_parent)
    env_parent.location = Vector((0.092, 0.036, 0.100))
    orient_toward(env_parent, (0.0, 0.0, 0.0))

    # Storm-cloud textured overcast sky shader (true HDR contrast — gleaming wet silver/amber panes, dark storm zenith!)
    storm_mat = bpy.data.materials.new("StormThresholdWorldMat")
    storm_mat.use_nodes = True
    snt = storm_mat.node_tree
    snt.nodes.clear()
    sout = snt.nodes.new("ShaderNodeOutputMaterial")
    sem = snt.nodes.new("ShaderNodeEmission")
    sem.inputs["Strength"].default_value = 135.0

    stc = snt.nodes.new("ShaderNodeTexCoord")
    ssep = snt.nodes.new("ShaderNodeSeparateXYZ")
    snt.links.new(stc.outputs["Generated"], ssep.inputs["Vector"])

    # Horizontal stretched storm clouds
    smap = snt.nodes.new("ShaderNodeMapping")
    smap.inputs["Scale"].default_value = (1.8, 5.5, 1.0)
    snt.links.new(stc.outputs["Generated"], smap.inputs["Vector"])

    scloud = snt.nodes.new("ShaderNodeTexNoise")
    scloud.inputs["Scale"].default_value = 3.2
    scloud.inputs["Detail"].default_value = 6.0
    scloud.inputs["Roughness"].default_value = 0.65
    snt.links.new(smap.outputs["Vector"], scloud.inputs["Vector"])

    # Combine vertical sky height + cloud turbulence -> dark storm zenith -> blazing silver cloud break -> warm amber horizon slit -> dark silhouette!
    smix = snt.nodes.new("ShaderNodeMix")
    smix.data_type = "FLOAT"
    smix.inputs["Factor"].default_value = 0.22
    snt.links.new(ssep.outputs["Y"], smix.inputs["A"])
    snt.links.new(scloud.outputs["Fac"], smix.inputs["B"])

    sramp = snt.nodes.new("ShaderNodeValToRGB")
    scr = sramp.color_ramp
    scr.elements[0].position = 0.00
    scr.elements[0].color = (0.008, 0.010, 0.014, 1.0)   # dark distant ground/silhouette
    e1 = scr.elements.new(0.24)
    e1.color = (0.014, 0.016, 0.022, 1.0)                 # dark distant horizon ridge
    e2 = scr.elements.new(0.38)
    e2.color = (1.00, 0.72, 0.30, 1.0)                    # burning warm amber horizon break!
    e3 = scr.elements.new(0.62)
    e3.color = (0.94, 0.97, 1.00, 1.0)                    # crisp gleaming overcast silver cloud break!
    e4 = scr.elements.new(0.84)
    e4.color = (0.34, 0.44, 0.58, 1.0)                    # brooding storm-slate cloud belly
    scr.elements[1].position = 1.00
    scr.elements[1].color = (0.12, 0.18, 0.28, 1.0)       # dark storm zenith
    snt.links.new(smix.outputs["Result"], sramp.inputs["Fac"])
    snt.links.new(sramp.outputs["Color"], sem.inputs["Color"])
    snt.links.new(sem.outputs["Emission"], sout.inputs["Surface"])

    dark_mat = _make_dark_silhouette_mat("DoorFrameMat")

    # Realistic 48-deg multi-pane tall arched architectural window framing the stormy horizon outside
    _add_reflection_plane(col, "StormWorldMainPane", env_parent, (0.0, 0.004, 0.0), (0.118, 0.142), storm_mat)
    # Bold architectural iron muntin crossbars + angled roofline silhouette -> unmistakable curved world reflection!
    _add_reflection_plane(col, "MuntinVertCenter", env_parent, (0.004, 0.004, -0.003), (0.0120, 0.160), dark_mat)
    _add_reflection_plane(col, "MuntinHorizUpper", env_parent, (0.0, 0.034, -0.003), (0.136, 0.0110), dark_mat, rot_z=0.04)
    _add_reflection_plane(col, "MuntinHorizLower", env_parent, (0.0, -0.018, -0.003), (0.136, 0.0115), dark_mat, rot_z=0.04)
    # Angled dark gable / distant roofline cutting organically across lower-left of window view
    _add_reflection_plane(col, "DistantRoofSilhouette", env_parent, (-0.032, -0.034, -0.004), (0.088, 0.044), dark_mat, rot_z=-0.28)
    # Heavy dark upper arch spandrels framing the window top so it never reads as a boxy studio rectangle!
    _add_reflection_plane(col, "ArchSpandrelL", env_parent, (-0.050, 0.064, -0.004), (0.054, 0.048), dark_mat, rot_z=0.58)
    _add_reflection_plane(col, "ArchSpandrelR", env_parent, (0.050, 0.064, -0.004), (0.054, 0.048), dark_mat, rot_z=-0.58)

    # Subtle glossy-only dark-room veil behind camera (~0.028 linear after 2.6% Fresnel -> lifelike wet optical depth on pupil!)
    veil_parent = bpy.data.objects.new("InteriorVeilParent", None)
    col.objects.link(veil_parent)
    veil_parent.location = Vector((-0.025, 0.012, 0.22))
    orient_toward(veil_parent, (0.0, 0.0, 0.0))
    veil_mat = _make_sky_gradient_mat(
        "InteriorVeilMat",
        top_col=(0.06, 0.08, 0.11),
        mid_col=(0.10, 0.11, 0.14),
        bot_col=(0.03, 0.035, 0.045),
        strength=1.10,
    )
    _add_reflection_plane(col, "FrontalInteriorVeil", veil_parent, (0.0, 0.0, 0.0), (0.30, 0.24), veil_mat)

    return {"collection": col, "name": "concept_a_threshold"}


def setup_concept_b_inverted_crown(scene, parent_collection=None):
    """Concept B — 'The Inverted Crown (Hearth / Ember)':
    Low-angle 2850K warm beam from below-right grazing up across the lower tear meniscus and skin creases,
    focusing an eerie inverted glacial-blue caustic crown high under the calm overhanging upper eyelid!
    """
    col = bpy.data.collections.new("LightingConceptB_InvertedCrown")
    (scene.collection if parent_collection is None else parent_collection).children.link(col)

    _setup_negative_fill_world(scene, tint=(0.0015, 0.0022, 0.0042), strength=0.18)

    _add_key_light(
        col,
        "EmberKey",
        loc=(0.130, -0.056, 0.078),
        target=(-0.001, 0.001, 0.0),
        energy=12.5,
        color=(1.0, 0.68, 0.38),
        spot_deg=18.0,
        soft_size=0.012,
    )
    _add_subtle_cool_sky_bounce(col, loc=(-0.04, 0.09, 0.10), energy=0.16, color=(0.45, 0.68, 1.0))

    env_parent = bpy.data.objects.new("HearthEnvReflection", None)
    col.objects.link(env_parent)
    env_parent.location = Vector((0.068, -0.032, 0.092))
    orient_toward(env_parent, (0.0, 0.0, 0.0))

    warm_slit = _make_sky_gradient_mat(
        "HearthSlitMat",
        top_col=(1.0, 0.78, 0.48),
        mid_col=(1.0, 0.62, 0.28),
        bot_col=(0.45, 0.20, 0.08),
        strength=5.5,
    )
    _add_reflection_plane(col, "HearthSlitL", env_parent, (-0.024, 0.0, 0.0), (0.038, 0.016), warm_slit)
    _add_reflection_plane(col, "HearthSlitR", env_parent, (0.022, 0.003, 0.0), (0.032, 0.014), warm_slit)
    _add_reflection_plane(col, "HearthGlint", env_parent, (0.050, -0.004, 0.0), (0.010, 0.009), warm_slit)

    cold_parent = bpy.data.objects.new("PolarNightReflection", None)
    col.objects.link(cold_parent)
    cold_parent.location = Vector((-0.072, 0.062, 0.095))
    orient_toward(cold_parent, (0.0, 0.0, 0.0))
    cold_mat = _make_emission_mat("PolarNightMat", (0.42, 0.64, 0.95), strength=1.6)
    _add_reflection_plane(col, "ColdHorizon", cold_parent, (0.0, 0.0, 0.0), (0.052, 0.020), cold_mat, rot_z=-0.12)

    return {"collection": col, "name": "concept_b_inverted_crown"}


def setup_concept_c_north_aperture(scene, parent_collection=None):
    """Concept C — 'The North Aperture (Double Crescent)':
    Steep high-right raking sunbeam driving a bright lower-left glacial caustic crescent that echoes
    the gleaming liquid lower tear meniscus in a concentric 'double crescent', with an angled roof skylight + bare branch silhouette.
    """
    col = bpy.data.collections.new("LightingConceptC_NorthAperture")
    (scene.collection if parent_collection is None else parent_collection).children.link(col)

    _setup_negative_fill_world(scene, tint=(0.0018, 0.0030, 0.0055), strength=0.22)

    _add_key_light(
        col,
        "NorthApertureKey",
        loc=(0.128, 0.086, 0.084),
        target=(-0.001, -0.0015, 0.0),
        energy=12.5,
        color=(1.0, 0.85, 0.68),
        spot_deg=18.0,
        soft_size=0.013,
    )
    _add_subtle_cool_sky_bounce(col, loc=(0.02, 0.10, 0.11), energy=0.16, color=(0.56, 0.75, 1.0))

    env_parent = bpy.data.objects.new("ApertureEnvReflection", None)
    col.objects.link(env_parent)
    env_parent.location = Vector((0.062, 0.072, 0.092))
    orient_toward(env_parent, (0.0, 0.0, 0.0))

    sky_mat = _make_sky_gradient_mat(
        "ApertureSkyMat",
        top_col=(0.45, 0.66, 0.94),
        mid_col=(0.82, 0.90, 1.00),
        bot_col=(1.00, 0.92, 0.80),
        strength=5.4,
    )
    dark_mat = _make_dark_silhouette_mat("ApertureBeamMat")

    _add_reflection_plane(col, "SkyPaneMain", env_parent, (-0.012, 0.015, 0.0), (0.054, 0.058), sky_mat, rot_z=-0.18)
    _add_reflection_plane(col, "SkyPaneWing", env_parent, (0.032, -0.005, 0.0), (0.020, 0.040), sky_mat, rot_z=-0.18)
    _add_reflection_plane(col, "RafterBar", env_parent, (0.005, 0.008, -0.002), (0.110, 0.009), dark_mat, rot_z=0.35)
    _add_reflection_plane(col, "BranchTwig", env_parent, (-0.018, 0.024, -0.003), (0.065, 0.0035), dark_mat, rot_z=-0.52)

    return {"collection": col, "name": "concept_c_north_aperture"}
