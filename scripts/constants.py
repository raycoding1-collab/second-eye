"""Anatomical real-world constants for the human eye (SI units: meters) and fixed random seeds."""
import math

# Master random seed for full reproducibility across all modular builders
MASTER_SEED = 20261215

# Eyeball & Sclera (24 mm diameter)
EYEBALL_DIAMETER = 0.024
EYEBALL_RADIUS = EYEBALL_DIAMETER / 2.0  # 0.012 m

# Cornea (11.7 mm wide, 7.8 mm radius of curvature, ~2.64 mm true bulge, IOR 1.376)
CORNEA_DIAMETER = 0.0117
CORNEA_LIMBUS_RADIUS = CORNEA_DIAMETER / 2.0  # 0.00585 m
CORNEA_RADIUS = 0.0078
CORNEA_IOR = 1.376
CORNEA_THICKNESS_APEX = 0.00055  # 0.55 mm central corneal thickness
AQUEOUS_IOR = 1.336

# Coordinate frame:
#   +Z points toward camera (anterior axis)
#   z = 0.0 is the limbus plane where cornea meets sclera (r = 5.85 mm)
CORNEA_CENTER_Z = -math.sqrt(CORNEA_RADIUS**2 - CORNEA_LIMBUS_RADIUS**2)  # -0.005159 m
CORNEA_APEX_Z = CORNEA_CENTER_Z + CORNEA_RADIUS                           # +0.002641 m (~2.64 mm bulge)
SCLERA_CENTER_Z = -math.sqrt(EYEBALL_RADIUS**2 - CORNEA_LIMBUS_RADIUS**2) # -0.010478 m

# Iris (~3.0 mm behind corneal apex, seen through real corneal refraction)
IRIS_DEPTH_FROM_APEX = 0.0030
IRIS_BASE_Z = CORNEA_APEX_Z - IRIS_DEPTH_FROM_APEX  # -0.000359 m
IRIS_OUTER_RADIUS = 0.00610                         # slightly tucked behind limbal sclera transition
IRIS_PUPIL_RADIUS = 0.00165                         # ~3.3 mm diameter (calm, slightly constricted in key light)
IRIS_PUPIL_OFFSET_X = -0.00018                      # slightly nasal/off-center (~0.18 mm)
IRIS_PUPIL_OFFSET_Y = 0.00009                       # subtle vertical asymmetry
IRIS_COLLARETTE_RADIUS = 0.00265                    # ~43% of iris span

# Camera (100 mm macro on full-frame 36x24 mm sensor)
CAMERA_LENS_MM = 100.0
CAMERA_SENSOR_WIDTH_MM = 36.0
# At 16:9, sensor height = 20.25 mm. To fill ~2/3 of frame height with the 11.7 mm iris:
# frame_height ~= 11.7 mm / 0.667 ~= 17.55 mm -> working distance d = 17.55 * (100 / 20.25) ~= 86.7 mm
CAMERA_DEFAULT_DISTANCE = 0.0867
