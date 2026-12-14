"""
===================
Reading glTF Models
===================

glTF 2.0 stores a scene of meshes placed by node transforms, either as a ``.gltf``
JSON file with a ``.bin`` buffer or as a single-file binary ``.glb``. This tutorial
fetches two sample models, loads them with ``fury.io.load_scene`` and renders them
side by side.

``load_scene`` is not tied to glTF: it reads any scene-graph file that polyxios
supports, and the format follows the file extension. It returns a ``Group`` that
mirrors the node hierarchy of the file. Every node becomes a ``Group`` with its local
transform, and every mesh becomes a surface actor with the per-vertex colors and
normals of the file. Materials, textures, and animations are not read.
"""

#########################################################################################
# Import the required libraries.
import polyxios as px

from fury import actor, window
from fury.io import load_scene

#########################################################################################
# Fetch the sample model via polyxios and load it. ``BoxVertexColors.glb`` is a cube
# with per-vertex colors and normals. The returned group holds one child group per root
# node of the default scene; pass ``scene=`` to load another one.
box_path = px.fetch("BoxVertexColors.glb")
box = load_scene(box_path)

meshes = list(box.iter(lambda obj: isinstance(obj, actor.Mesh)))
print(f"BoxVertexColors.glb: {len(box.children)} root node(s), {len(meshes)} mesh(es)")

#########################################################################################
# ``MetalRoughSpheresNoTextures.glb`` is a multi-node scene: a tree of groups that
# places the spheres, plus a few label nodes. The file is authored at millimeter
# scale, so the group is scaled up to match the box. Its metal and roughness
# materials are not read, so every sphere gets the default material.
spheres = load_scene(px.fetch("MetalRoughSpheresNoTextures.glb"))
spheres.local.scale = (400.0, 400.0, 400.0)

meshes = list(spheres.iter(lambda obj: isinstance(obj, actor.Mesh)))
print(f"Spheres: {len(spheres.children)} root node(s), {len(meshes)} mesh(es)")

#########################################################################################
# Render both groups. Node transforms stay on their groups, so moving, rotating or
# scaling ``box`` would move everything loaded from the file. The camera is framed
# automatically around the scene.
box.local.position = (-1.5, 1.3, 0.0)
scene = window.Scene(background=(0.05, 0.05, 0.08))
scene.add(box, spheres)

show_m = window.ShowManager(scene=scene, size=(1000, 600), title="FURY glTF Reader")
show_m.start()
