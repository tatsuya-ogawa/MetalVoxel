# MetalVoxel

**MetalVoxel** is a high-performance, GPU-accelerated voxel engine built with Swift and Metal on iOS. It features real-time volumetric editing, GPU-side mesh extraction, and lightweight debris motion (gravity + rotation).

<p align="center">
  <img src="https://img.shields.io/badge/Platform-iOS-lightgrey" alt="Platform">
  <img src="https://img.shields.io/badge/Language-Swift%20%7C%20Metal-orange" alt="Language">
  <img src="https://img.shields.io/badge/License-MIT-blue" alt="License">
</p>

---

![demo](images/demo.gif)

---

## 🌟 Key Features

*   **Real-time Voxel Manipulation**:
    *   Carve matter dynamically using Signed Distance Fields (SDF) (subtractive edits).
    *   Instant mesh regeneration using GPU-side Marching Cubes or Dual Contouring.
*   **Destruction & Debris**:
    *   **Connected Component Analysis (CCA)**: Detects detached voxel components on the GPU.
    *   **"Hero" Fragment Extraction**: The largest *removable* debris chunk (among the small components) is extracted into a separate mesh and animated with simple gravity + rotation.
    *   **Auto-Purge System**: Removes up to 16 small debris components per CCA pass (configurable by volume threshold).
*   **Advanced Shading**:
    *   **Directional Lighting**: Simple Blinn‑Phong–style shading with normal + roughness maps.
    *   **Triplanar Mapping**: Seamless texturing on complex voxel geometries without UV unwrapping.
    *   **Time‑varying materials**: Animated parameters for lava/cloud effects.
*   **Performance Optimization**:
*   **GPU-Driven Pipeline**: Voxel edits, CCA, Marching Cubes, and indirect draw args run on GPU compute; fragment motion is updated on CPU.
    *   **Indirect Draw Calls**: GPU-generated draw commands (`drawPrimitivesIndirect`) minimize CPU overhead.
    *   **Metal 3/4 Features**: Utilizes Argument Buffers and Residency Sets for efficient resource binding.

---

## 🛠 Technical Architecture

### 1. Voxel Data Structure
The world is represented as a 3D grid of density values (`float`) stored in a `MTLBuffer`.
*   **Iso-surface**: The surface is defined where density = 0.
*   **Chunking**: The world is divided into chunks (e.g., 64³ voxels) to update only modified regions and to cap per‑chunk triangle counts (each chunk has its own vertex buffer + maxVertexCount budget).

### 2. Surface Extraction on GPU
Mesh generation is fully parallelized:
1.  **Clear Counter**: Reset vertex count.
2.  **Surface Kernel**: Each thread processes a voxel cell. Marching Cubes generates triangles from the lookup table, while Dual Contouring solves a per-cell feature point from Hermite samples and emits quads as two triangles.
    *   **Per‑chunk safety cap**: Each chunk writes into a bounded vertex buffer and is clamped by `maxVertexCount`, preventing runaway triangle growth on dense edits.
3.  **Build Indirect Args**: A kernel constructs the `MTLDrawPrimitivesIndirectArguments` struct directly on the GPU, allowing the renderer to draw without reading back vertex counts to the CPU.

### 3. Connected Component Analysis (CCA) system
When an object is carved, parts of it may become detached. The CCA system handles this entirely on the GPU:

*   **Label Propagation**: Uses a 6-neighbor label propagation algorithm. Each solid voxel starts with a unique label (its index). Iteratively, voxels adopt the smallest label among their neighbors until convergence.
*   **Multi-Purge & Hero Selection**:
    *   The system identifies up to **16 smallest components** (excluding the largest component, which is treated as the “main world”).
    *   **Volume Threshold**: Components larger than a dynamic threshold (scaled by resolution) are preserved (e.g., large floating islands).
    *   **Hero Fragment**: The largest of the *removable* small components is extracted to a separate buffer to become a "Floating Fragment".
    *   **Debris Removal**: The remaining small components are erased from the main density field.

### 4. Interactive Projectiles
*   **Raycasting**: Computes ray–AABB intersection and then steps through the voxel grid to find the first solid sample.
*   **Explosions**: Upon impact, a spherical subtraction is applied to the density field, optionally triggering the CCA pipeline when "Auto CC Mode" is enabled.

---

## 🎮 Controls

### Touch / Mouse
*   **Tap / Click**: Fire a projectile or directly carve the voxel volume (toggled via UI).
*   **Drag (Pan)**: Orbit the camera around the center.
*   **Pinch**: Zoom in/out.
*   **Auto CC Mode**: When enabled, carving automatically triggers the physics simulation for detached parts.

### UI Panel
*   **Resolution**: Adjust voxel grid resolution (24³ to 256³).
*   **Mesh Mode**: Switch between "Marching" and "Dual".
*   **Interaction Mode**: Switch between "Direct" carving and "Projectile" shooting.
*   **Clouds**: Toggle atmospheric cloud layer.
*   **Remove Fragment**: Manually trigger the Connected Component Analysis.
*   **Auto CC Mode**: When enabled, carving automatically triggers the CCA pass.

---

## 🚀 Getting Started

### Requirements
*   **Xcode with Metal 4 (`MTL4*`) API support**.
*   **iOS device with Metal 4 support** (deployment target is set in the Xcode project).
*   **Simulator is not supported** (renderer returns `nil` under `targetEnvironment(simulator)`).

### Installation
1.  Clone the repository:
    ```bash
    git clone https://github.com/yourusername/MetalVoxel.git
    ```
2.  Open `MetalVoxel.xcodeproj` in Xcode.
3.  Select your target (iOS Device or Mac) and run.

---

## 📄 License

This project is licensed under the MIT License - see the LICENSE file for details.

---

## 📚 References
*   [Polygonising a scalar field (Marching Cubes)](http://paulbourke.net/geometry/polygonise/)
*   [Metal Shading Language Specification](https://developer.apple.com/metal/Metal-Shading-Language-Specification.pdf)
*   [NVIDIA GPU Gems 3 - Chapter 1. Generating Complex Procedural Terrains Using the GPU](https://developer.nvidia.com/gpugems/gpugems3/part-i-geometry/chapter-1-generating-complex-procedural-terrains-using-gpu)

---

## 🎨 Credits & Assets

The textures used in this project are sourced from the following providers:

*   **Earth/Cloud Textures**: [Solar Textures](https://www.solarsystemscope.com/textures/)
    *   Files used: `MetalVoxel/Textures/solar_system_scope/2k_earth_daymap.jpg`, `MetalVoxel/Textures/solar_system_scope/2k_earth_clouds.jpg`, `MetalVoxel/Textures/solar_system_scope/2k_earth_normal_map.tif`, `MetalVoxel/Textures/solar_system_scope/2k_earth_specular_map.tif`
    *   License: **CC BY 4.0** (Attribution 4.0 International). https://creativecommons.org/licenses/by/4.0/
    *   Attribution required: include credit, a link to the CC BY 4.0 license, and indicate if changes were made.
    *   Notes: Pack is based on NASA elevation/imagery data with artist-tuned colors.
*   **Lava Textures**: [ambientCG (Lava004)](https://ambientcg.com/view?id=Lava004)
    *   Files used: `MetalVoxel/Textures/ambientcg/Lava004/Lava004_1K-PNG_Color.png`, `MetalVoxel/Textures/ambientcg/Lava004/Lava004_1K-PNG_NormalDX.png`, `MetalVoxel/Textures/ambientcg/Lava004/Lava004_1K-PNG_Emission.png`, `MetalVoxel/Textures/ambientcg/Lava004/Lava004_1K-PNG_Roughness.png`, `MetalVoxel/Textures/ambientcg/Lava004/Lava004_1K-PNG_Displacement.png`
*   **Rock Textures**: [ambientCG (Rock035)](https://ambientcg.com/view?id=Rock035)
    *   Files used: `MetalVoxel/Textures/ambientcg/Rock035/Rock035_1K-JPG_Color.jpg`, `MetalVoxel/Textures/ambientcg/Rock035/Rock035_1K-JPG_NormalDX.jpg`, `MetalVoxel/Textures/ambientcg/Rock035/Rock035_1K-JPG_Roughness.jpg`, `MetalVoxel/Textures/ambientcg/Rock035/Rock035_1K-JPG_Displacement.jpg`
    *   License: **CC0 1.0** (Public Domain Dedication). https://creativecommons.org/publicdomain/zero/1.0/
    *   Attribution not required but appreciated.

Suggested attribution lines (copy/paste):
*   “Earth/Cloud textures from Solar System Scope (CC BY 4.0). License: https://creativecommons.org/licenses/by/4.0/”
*   “Lava/Rock textures from ambientCG.com (CC0 1.0). License: https://creativecommons.org/publicdomain/zero/1.0/”
