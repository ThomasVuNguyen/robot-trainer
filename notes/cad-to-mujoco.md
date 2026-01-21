# CAD (STEP) to MuJoCo: Data Overlap

## What STEP Contains vs What MuJoCo Needs

| Data | STEP Has | MuJoCo Needs | Gap |
|------|----------|--------------|-----|
| **Geometry (meshes)** | ✅ | ✅ | None |
| **Part names** | ✅ | ✅ | None |
| **Part positions** | ✅ | ✅ | None |
| **Mass** | ✅ (computable) | ✅ | None |
| **Inertia tensors** | ✅ (computable) | ✅ | None |
| **Kinematic tree** | ❌ | ✅ | **Manual** |
| **Joint types** | ❌ | ✅ | **Manual** |
| **Joint axes** | ❌ | ✅ | **Manual** |
| **Joint limits** | ❌ | ✅ | **Manual** |
| **Motor properties** | ❌ | ✅ | **Manual** |

**Overlap: ~50-60%** — geometry and mass properties transfer, but kinematic/dynamic info is lost.

## Why the Gap Exists

CAD assemblies have **mates** (constraints) that imply joints, but STEP export discards them — only the final solved positions are kept.

## Onshape API Approach

Using `onshape-to-robot` tool with the Onshape API can extract mate info directly:

### ⚠️ Critical: Mate Type Requirements

| Onshape Mate Type | Creates Joint? | Notes |
|-------------------|----------------|-------|
| **Revolute** | ✅ Yes | Creates hinge joint |
| **Slider** | ✅ Yes | Creates prismatic joint |
| **Cylindrical** | ❌ No | Not recognized as joint |
| **Planar** | ❌ No | Not recognized as joint |
| **Fastened** | ❌ No | Fixed/welded connection |
| **Ball** | ✅ Yes | Creates ball joint |

**If your servos use Cylindrical mates, the tool will detect 0 degrees of freedom!**

### Solution: Convert to Revolute Mates in Onshape

1. Delete the cylindrical mate on each servo joint
2. Create a **Revolute** mate instead:
   - Select the rotation axis
   - Set joint limits (e.g., -90° to +90°)
3. Re-export using `onshape-to-robot`

## Bridging Strategies

1. **Native format** — Use Onshape API with proper Revolute mates
2. **Naming conventions** — Infer tree from semantic part names + position heuristics  
3. **Minimal annotation** — Auto-extract geometry/mass, manually define only the kinematic tree
4. **Programmatic MJCF** — Use Python to generate MJCF from meshes (flybody approach)

---

## Case Study: flybody (DeepMind/Janelia)

The [flybody](https://github.com/TuragaLab/flybody) project creates a detailed fruit fly model for MuJoCo. Their workflow:

### Their Pipeline

```
Blender (3D model)
    ↓
dm_control mujoco_exporter  → drosophila.xml + .msh meshes
    ↓
msh2obj.py                  → .obj meshes  
    ↓
make_fruitfly.py (1300 lines)  → fruitfly.xml (final MJCF)
```

### Key Insights

| Aspect | Their Approach |
|--------|----------------|
| **Design tool** | Blender (not CAD) |
| **Mesh format** | OBJ (converted from MSH) |
| **Joint definition** | **Fully manual in Python** |
| **Mass/inertia** | Hardcoded empirical values |
| **Collision geoms** | Programmatically generated primitives |

### Why It Works for Them

1. **Fruit fly = organic shape** — No standard CAD needed
2. **One-time effort** — Model doesn't change frequently  
3. **Research-grade control** — Every parameter is tunable in code

### Code Example (from make_fruitfly.py)

```python
# Empirical mass values, milligrams
_MASS = {
    'head': 0.15,
    'thorax': 0.34,
    'abdomen': 0.38,
    'leg': 0.0162,
    'wing': 0.008
}

# Set thorax mass
thorax.find('geom', 'thorax').mass = _MASS['thorax'] * 1e-3

# Add joint with explicit axis and range
claw.insert('joint', 0,
            name=joint_name,
            axis=(1, 0, 0),
            range=(-.1, .1))
```

### Takeaway for BeeWalker

The flybody approach shows that **CAD mates are not required** if you:
1. Export meshes only (for visual/collision geometry)
2. Define kinematic structure in code/config
3. Manually specify joint positions, axes, and limits

This is essentially **Strategy #3: Minimal annotation** — but implemented programmatically rather than through CAD tool integrations.
