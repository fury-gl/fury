"""
========================
Saving a Surface as glTF
========================

glTF 2.0 is a widely supported format for 3D models, stored either as a ``.gltf``
JSON file with a ``.bin`` buffer or as a single-file binary ``.glb``. This tutorial
builds a small colored surface, saves it with ``fury.io.save_scene``, loads the
written file back with ``fury.io.load_scene``, and renders the original and the
saved copy side by side.

``save_scene`` is not tied to glTF either: the format follows the file extension. It
writes the ``Group`` and ``Mesh`` actors it is given as nodes, with their names, local
transforms, per-vertex colors and normals.
"""

#########################################################################################
# Import the required libraries.
import os

import numpy as np

from fury import actor, window
from fury.io import load_scene, save_scene

#########################################################################################
# Build a surface as NumPy arrays: a square pyramid made of four base corners and an
# apex. Six triangles (four sides and two for the base) connect them, and every vertex
# gets one RGB color.
vertices = np.array(
    [[-0.5, 0, -0.5], [0.5, 0, -0.5], [0.5, 0, 0.5], [-0.5, 0, 0.5], [0, 1, 0]],
    dtype=np.float32,
)
faces = np.array(
    [[0, 4, 1], [1, 4, 2], [2, 4, 3], [3, 4, 0], [0, 1, 2], [0, 2, 3]],
    dtype=np.int32,
)
colors = np.array(
    [[1, 0, 0], [0, 1, 0], [0, 0, 1], [1, 1, 0], [1, 1, 1]], dtype=np.float32
)

#########################################################################################
# Create the actor for the original surface.

original_actor = actor.surface(vertices, faces, colors=colors)

#########################################################################################
# Save the actor to the current working directory, so the file can be opened in any
# glTF viewer afterwards. A ``.glb`` path produces one binary file, while a ``.gltf``
# path would write JSON plus a ``.bin`` file next to it. A ``Group`` of actors would be
# saved as a hierarchy of nodes. The file is then loaded back to check what was stored.
gltf_path = os.path.abspath("pyramid.glb")
save_scene(original_actor, gltf_path)
saved = load_scene(gltf_path)

print(f"Saved {gltf_path}; loaded {len(saved.children)} root node(s) back")

#########################################################################################
# Move the loaded copy to the right. Both pyramids should look identical.
saved.local.position = (1.0, 0.0, 0.0)

#########################################################################################
# Render both actors. The camera is framed automatically around the scene.
scene = window.Scene(background=(0.05, 0.05, 0.08))
scene.add(original_actor, saved)

show_m = window.ShowManager(scene=scene, size=(1000, 600), title="FURY glTF Tutorial")
show_m.start()
