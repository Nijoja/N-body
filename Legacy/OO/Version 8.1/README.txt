N-Body Gravity Simulation
========================

A Python-based N-body gravitational simulation with Barnes-Hut octree acceleration and pygame visualization.

Features:
- Solar System simulation (mode 1) with real planetary masses, and sun exclusionary force vector calculations (pairwise, not used for mode 2)
- N-Body particle cloud generation (mode 2, force vector calculations)
- Barnes-Hut algorithm for O(N log N) acceleration calculations using a struct-of-arrays quadtree
- Quadtree spatial partitioning (SOA representation for cache friendliness)
- Collision detection and particle merging
- Real-time visualization with camera controls
- Leapfrog integration for stable physics

Controls:
- 1: Load Solar System
- 2: Generate N-Body particle cloud
- Arrow Keys: Pan camera
- Mouse Wheel: Zoom in/out
- Left Click: Select and track body
- Q: Toggle quadtree visualization
- V: Toggle acceleration vectors
- T: Toggle particle trails
- M: Return to menu
- =/-: Increase/decrease timestep
- Shift+./,: Adjust Barnes-Hut theta parameter

Requirements:
- Python 3.11+
- pygame
- numpy
- numba (optional, for JIT acceleration – the Barnes‑Hut routines will automatically use a compiled kernel when available)

Run:
python Sim.py
