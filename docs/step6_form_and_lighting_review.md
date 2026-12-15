# Step 6: Full Assembly, Clay Form Study & Initial Lighting Review

## Clay Form Study (`renders/step6_assembly/step6_clay_form_768x432.png`)
Inspecting pure geometry in neutral matte clay immediately confirmed strong anatomical foundation and exposed three subtle form flaws:
- **Verified strong form**:
  - Multi-layer 3D iris stroma, raised ragged collarette, deeply carved Fuchs' crypt cavities, serrated pupillary ruff, and slightly off-center non-circular pupil all read as sculptural 3D relief even with zero shaders.
  - Real 1.8 mm eyelid margin shelf, calm relaxed upper eyelid drape (~21% iris overhang), sealed temporal canthus, and staggered 2–3 row lashes with cheek vellus hairs.
- **Form flaws caught & fixed immediately**:
  1. **Upper-lash U-hook dip**: Excessive negative initial pitch (`-0.42`) caused 3–4 central upper lashes to form a tiny fishhook dip before curling up. Fixed (`droop = -0.16 .. -0.01`).
  2. **Horizontal skin seam at canthi**: Discontinuous `sign_y` flip at nasal/temporal corners created faint horizontal creases extending from both canthi. Fixed via `C1`-smooth `mid_env ** 1.4` falloff.
  3. **Protruding medial caruncle**: Seated 0.55 mm deeper into the nasal lacrimal lake with slightly tighter lobule radius (`1.25 mm`).

## Initial Hero Lighting Pass (`renders/step6_assembly/step6_hero_v1_640x360.png`)
- **What hit the brief**: Dramatic calm power, deep negative-fill shadows on the nasal brow/cheek, warm golden light grazing the right cheek pores & vellus fuzz, blazing physical MNEE glacial-blue iris caustic (zero emission), rich dark irregular upper lashes mirrored in the storm-door corneal reflection, wet lower tear meniscus & sealed temporal corner.
- **Weakest point fixed in Step 7 Round 1**:
  - The separate `LimbusVeil` ring (`Coat Weight 0.85`) created a hard concentric silver-grey contact-lens outline around the limbus.
  - **Rebuild**: Removed `LimbusVeil` completely and extended `Sclera` 0.65 mm inward over the dark outer iris rim (`r = 5.20..5.85 mm`) with an organic noise-feathered `Transparent BSDF` transition directly on the sclera material itself — creating a 100% seamless, soft, zero-outline anatomical corneoscleral limbus bevel.
  - Also shifted `ThresholdEnvReflection` further onto the upper-right corneal shoulder so the pitch-black pupil is 100% unobstructed and piercing, and refined skin oily sebum coat roughness (`0.22`) to prevent broad wet highlight patches on the cheek.
