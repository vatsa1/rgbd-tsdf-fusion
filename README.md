# RGB-D 3D Reconstruction via TSDF Fusion

A from-scratch Python implementation of a **Truncated Signed Distance Function (TSDF) volumetric fusion** pipeline that integrates RGB-D frames into a cohesive 3D reconstruction. The pipeline produces both a coloured point cloud and a full triangle mesh from multi-view depth images.

> Built as part of a Columbia University 3D Vision project. The subject is a Wall-E robot captured from 10 RGB-D frames at 1 cm voxel resolution.

---

## Results

The fusion of 10 RGB-D frames at 1 cm resolution produces:

| Output | Description |
|---|---|
| `supplemental/point_cloud.ply` | ~48,000 oriented, coloured surface points |
| `supplemental/mesh.ply` | ~48,000 vertices, ~95,000 triangles with per-vertex colour |

Both files can be opened in **[MeshLab](https://www.meshlab.net/)** (free) for interactive 3D viewing.

![TSDF Fusion Result — Wall-E mesh reconstructed from 10 RGB-D frames](supplemental/preview.png)

---

## Project Architecture

```
point_cloud/
├── transforms.py         # SE3 transform math + camera projection
├── transforms_test.py    # Unit tests for transforms
├── ply.py                # ASCII .ply file reader & writer
├── ply_run.py            # Round-trip read/write test for sample .ply files
├── tsdf.py               # TSDFVolume: the core fusion engine
├── tsdf_run.py           # End-to-end fusion script (produces outputs)
├── image.py              # RGB & depth image I/O helpers
├── requirements.txt      # Python dependencies
├── data/
│   ├── camera-intrinsics.txt          # Pinhole camera matrix (3×3)
│   ├── frame-000000.color.png  ...    # 10 RGB frames
│   ├── frame-000000.depth.png  ...    # 10 depth frames (16-bit PNG, mm)
│   ├── frame-000000.pose.txt   ...    # 10 camera-to-world SE3 poses
│   ├── point_sample.ply               # Sample oriented point cloud
│   └── triangle_sample.ply            # Sample triangle mesh
└── supplemental/
    ├── point_cloud.ply   # Output: coloured point cloud
    └── mesh.ply          # Output: coloured triangle mesh
```

---

## Module Overview

### `transforms.py` — SE3 Transforms & Camera Projection

Implements rigid-body transform utilities and camera geometry functions, with JIT-compiled parallel kernels via **Numba**.

| Function | Description |
|---|---|
| `transform_is_valid(t)` | Validates a 4×4 SE3 matrix (orthogonality, det=1, last row) |
| `transform_concat(t1, t2)` | Composes two SE3 transforms: `t1 * t2` |
| `transform_point3s(t, ps)` | Applies SE3 transform to an array of 3D points |
| `transform_inverse(t)` | Returns the inverse of an SE3 transform |
| `camera_to_image(intrinsics, pts)` | Projects 3D camera-space points to 2D image pixels |
| `depth_to_point_cloud(intrinsics, depth)` | Back-projects a depth image to a 3D point cloud |

### `ply.py` — PLY File I/O

A `Ply` class that reads and writes ASCII `.ply` files supporting points, normals, per-point colours, and triangle faces.

```python
# Read an existing file
mesh = Ply(ply_path="data/triangle_sample.ply")

# Construct from arrays and write
mesh = Ply(points=pts, normals=nrms, colors=clrs, triangles=tris)
mesh.write("output.ply")
```

Supports both **oriented point clouds** (no faces) and **triangle meshes** (with faces). The writer produces output byte-identical to the supplied sample files.

### `tsdf.py` — TSDF Volumetric Fusion

The core of the pipeline. `TSDFVolume` maintains three aligned 3D voxel grids:

| Volume | Type | Purpose |
|---|---|---|
| `_tsdf_volume` | `float32 [X, Y, Z]` | Normalised signed distance to nearest surface `[−1, 1]` |
| `_weight_volume` | `float32 [X, Y, Z]` | Observation count per voxel (for weighted averaging) |
| `_color_volume` | `float32 [X, Y, Z, 3]` | Running average RGB colour per voxel |

**Key methods:**

| Method | Description |
|---|---|
| `voxel_to_world(origin, coords, size)` | Scales voxel indices to metric world coordinates |
| `get_valid_points(depth, u, v, z)` | Boolean mask of voxels visible and within truncation in a given frame |
| `get_new_tsdf_and_weights(...)` | Weighted running average update for TSDF and weights |
| `get_new_colors_with_weights(...)` | Weighted running average update for RGB colours |
| `integrate(color, depth, K, pose)` | **Main fusion loop** — integrates one RGB-D frame |
| `get_mesh()` | Runs marching cubes on the TSDF to extract a triangle mesh |

**TSDF convention:**
- `+1.0` → voxel is in front of all observed surfaces (free space)
- ` 0.0` → voxel lies exactly on a surface (zero crossing)
- `−1.0` → voxel is behind an observed surface (occupied)

Mesh extraction uses `skimage.measure.marching_cubes` to find zero crossings.

---

## Setup

Python 3.10+ is required. The pinned versions in the original stencil only supported Python ≤ 3.10; this repo uses updated packages compatible with **Python 3.13**.

```bash
# 1. Create and activate a virtual environment
python -m venv hw1
# Windows
.\hw1\Scripts\Activate.ps1
# macOS / Linux
source hw1/bin/activate

# 2. Install dependencies
pip install -r requirements.txt
```

**Dependencies:**

| Package | Purpose |
|---|---|
| `numba` | JIT-compiled parallel loops for `voxel_to_world` and `camera_to_image` |
| `numpy` | All array math |
| `opencv-python` | RGB and 16-bit depth image I/O |
| `scikit-image` | Marching cubes mesh extraction |

---

## Usage

### 1 — Run unit tests for transforms

```bash
python transforms_test.py
```

All 6 tests should pass:
```
Ran 6 tests in 2.2s — OK
```

### 2 — Verify PLY round-trip

```bash
python ply_run.py
```

Reads `data/point_sample.ply` and `data/triangle_sample.ply`, writes them back, and asserts byte-for-byte equality.

### 3 — Run TSDF fusion

```bash
python tsdf_run.py
```

Fuses 10 RGB-D frames and writes results to `supplemental/`:

```
Initializing voxel volume...
Voxel volume size: 150 x 150 x 80 - # voxels: 1,800,000
Fusing frame 1/10
...
Fusing frame 10/10
Average FPS: 1.25
Saving mesh to mesh.ply...
Saving point cloud to point_cloud.ply...
```

Open `supplemental/mesh.ply` or `supplemental/point_cloud.ply` in **MeshLab** to view the 3D reconstruction.

---

## Implementation Notes

### Depth Back-Projection

Given a pinhole camera with intrinsics `[fu, fv, u0, v0]`, each pixel `(u, v)` with depth `d` maps to a 3D point:

```
X = (u - u0) / fu * d
Y = (v - v0) / fv * d
Z = d
```

This is implemented vectorised via `np.mgrid` in `depth_to_point_cloud`.

### TSDF Update Rule

Each new observation updates the stored TSDF and weight via a cumulative weighted moving average:

```
w_new   = w_old + w_obs
tsdf_new = (w_old * tsdf_old + w_obs * tsdf_obs) / w_new
```

The observation TSDF value (`tsdf_obs`) is the signed distance clamped to `[−τ, +τ]` and normalised by the truncation margin `τ = 2 × voxel_size`.

### Fusion Loop (per frame)

```
For each voxel in the grid:
  1. Convert voxel index → world coords  (voxel_to_world)
  2. Transform world → camera coords     (transform_point3s with inv(pose))
  3. Project camera → image pixel        (camera_to_image)
  4. Check validity: in image bounds, z > 0, depth > 0, not occluded
  5. Look up depth at pixel; compute signed distance
  6. Clamp and normalise to get tsdf_obs ∈ [−1, +1]
  7. Update TSDF, weight, and colour volumes via weighted average
```

---

## Camera & Volume Settings

| Parameter | Value |
|---|---|
| Focal length `fu = fv` | 231.07 px |
| Principal point `(u0, v0)` | (160, 120) px |
| Image resolution | 320 × 240 |
| Volume bounds (X, Y) | −0.75 m → +0.75 m |
| Volume bounds (Z) | 0.0 m → 0.8 m |
| Voxel size | 1 cm |
| Truncation margin | 2 cm (2 × voxel size) |
| Grid dimensions | 150 × 150 × 80 = 1,800,000 voxels |