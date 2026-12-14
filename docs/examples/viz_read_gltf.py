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
normals of the file and a PBR material built from the base color, metallic, roughness
and emissive factors of the file. Textures and animations are not read.
"""

#########################################################################################
# Import the required libraries.
import numpy as np
import polyxios as px

from fury import actor, window
from fury.data import fetch_viz_cubemaps, read_viz_cubemap
from fury.io import load_cube_map_texture, load_scene
from fury.lib import AmbientLight, DirectionalLight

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
# scale, so the group is scaled up to match the box. Each sphere takes the base color,
# metallic and roughness factors of its material.
spheres = load_scene(px.fetch("MetalRoughSpheresNoTextures.glb"))
spheres.local.scale = (400.0, 400.0, 400.0)

meshes = list(spheres.iter(lambda obj: isinstance(obj, actor.Mesh)))
print(f"Spheres: {len(spheres.children)} root node(s), {len(meshes)} mesh(es)")

#########################################################################################
# A metal has no diffuse response, so it only shows what it reflects. The scene skybox
# is also the environment map of every PBR material added to it, and a directional
# light is placed where the skybox's own sun is.
fetch_viz_cubemaps()
cube_map = load_cube_map_texture(read_viz_cubemap("skybox"))

sun = DirectionalLight(color="#fff4e0", intensity=3.0)
sun.local.position = tuple(40.0 * np.array([-0.75, 0.50, 0.43]))

#########################################################################################
# Render each group in its own screen. The box needs no skybox, so it gets a plain
# background. Node transforms stay on their groups, so moving, rotating or scaling
# ``box`` would move everything loaded from the file. The spheres are added after their
# scene is created, so it can hand the skybox to their materials. Each camera is framed
# automatically around its scene.
box_scene = window.Scene(background=(0.05, 0.05, 0.08))
box_scene.add(box)
spheres_scene = window.Scene(skybox=cube_map, lights=[AmbientLight(), sun])
spheres_scene.add(spheres)

show_m = window.ShowManager(
    scene=[box_scene, spheres_scene],
    size=(1200, 600),
    title="FURY glTF Reader",
    screen_config=[1, 1],
)
show_m.start()
