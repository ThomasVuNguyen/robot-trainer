# CAD to Accurate Simulation Guide

Three approaches for converting CAD models to accurate MuJoCo simulations.

---

## 🟢 Quick Fix (5 minutes)

**When to use:** You just want to improve the simulation without CAD data.

**Steps:**
1. Fix servo types in config (e.g., SG90 → MG996R if wrong)
2. Update servo dynamics (kp, damping, speed limiting)
3. Regenerate MJCF

**Accuracy:** ~70%

---

## 🟡 Key Measurements (30 minutes)

**When to use:** Best balance of effort vs accuracy. Recommended starting point.

**What to measure from CAD:**

### Link Dimensions (6 values)
| Link | Measurement | How to get from Onshape |
|------|-------------|-------------------------|
| Pelvis | width × depth × height | Bounding box of pelvis part |
| Thigh | length (hip to knee axis) | Distance between joint axes |
| Shin | length (knee to ankle axis) | Distance between joint axes |
| Foot | width × length × height | Bounding box |

### Joint Positions (6 values per leg)
For each servo, measure offset from parent joint axis to child joint axis:
- X offset (left/right)
- Y offset (forward/back)  
- Z offset (up/down)

### Masses (6 values)
Use Onshape's **Mass Properties** (right-click part → Mass properties):
- Pelvis mass (bracket + any mounted components)
- Thigh mass (bracket + MG996R servo = ~55g servo + bracket)
- Shin mass
- Foot mass

**Accuracy:** ~90%

---

## 🔴 Full CAD Import (2-3 hours)

**When to use:** Research-grade accuracy, complex geometries.

**Steps:**
1. Export each part as STL mesh from Onshape
2. Compute inertia tensors from CAD (Onshape provides these)
3. Use mesh geoms in MuJoCo instead of primitives:
   ```xml
   <asset>
     <mesh name="thigh_mesh" file="meshes/thigh.stl"/>
   </asset>
   <body name="thigh">
     <geom type="mesh" mesh="thigh_mesh" mass="0.15"/>
   </body>
   ```
4. Set explicit `<inertial>` elements with CAD-computed values

**Accuracy:** ~98%

---

## Measurement Checklist for 30-min Approach

Fill these in from your Onshape model:

```yaml
# Pelvis
pelvis_size: [width, depth, height]  # meters
pelvis_mass: ___  # kg

# Right Leg (same for left, mirrored X)
hip_offset: [x, y, z]     # relative to pelvis center
thigh_length: ___         # meters (hip axis to knee axis)
thigh_mass: ___           # kg (include servo)

knee_offset: [x, y, z]    # relative to thigh origin
shin_length: ___          # meters
shin_mass: ___            # kg

ankle_offset: [x, y, z]   # relative to shin origin  
foot_size: [width, length, height]
foot_mass: ___            # kg
```

---

## Tips

- **Servo mass:** MG996R = 55g, SG90 = 9g
- **PLA density:** ~1.25 g/cm³ (set this in Onshape for auto mass calc)
- **Simplify:** Treat bracket + servo as single body since they move together
