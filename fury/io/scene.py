"""Load and save scene-graph files as actor hierarchies."""

import functools
import warnings

import numpy as np
import polyxios as px

from fury.actor.core import Group, Mesh
from fury.actor.topology import surface

_NODE_TYPES = (Group, Mesh)


def _mesh_arrays(poly):
    """
    Prepare the surface arrays of a polyxios mesh.

    Parameters
    ----------
    poly : polyxios.PolyData
        The mesh to convert.

    Returns
    -------
    tuple or None
        ``(vertices, faces, colors, normals)`` with None for absent attributes, or
        None when ``poly`` has no surface elements.
    """
    faces = poly.faces
    if faces is None:
        return None

    colors = poly.vertex_attrs.get("colors")
    if colors is not None:
        # Copy: the file's array must not change. Alpha is dropped and vertices
        # without a color (NaN) become white.
        colors = np.array(colors[:, :3], dtype=np.float32)
        colors[np.isnan(colors).any(axis=1)] = 1.0

    normals = poly.vertex_attrs.get("normals")
    if normals is not None and not np.isfinite(normals).all():
        normals = None

    return poly.vertices, faces, colors, normals


def _actor_node(data, index, arrays):
    """
    Build the actor group of one scene node and its descendants.

    Parameters
    ----------
    data : polyxios.SceneData
        The scene that holds the node.
    index : int
        Index of the node in ``data.nodes``.
    arrays : callable
        Maps a mesh index to its prepared arrays, as :func:`_mesh_arrays` does.

    Returns
    -------
    Group
        The node group, with its mesh actor and child node groups inside.
    """
    node = data.nodes[index]
    group = Group()
    group.name = node.name
    group.local.matrix = node.matrix

    prepared = None if node.mesh is None else arrays(node.mesh)
    if prepared is not None:
        vertices, faces, colors, normals = prepared
        # surface() keeps the colors array, so each actor gets its own copy.
        colors = None if colors is None else colors.copy()
        group.add(surface(vertices, faces, colors=colors, normals=normals))
    for child in node.children:
        group.add(_actor_node(data, child, arrays))
    return group


def load_scene(file_path, *, scene=None, format=None):
    """
    Load a scene-graph file as a hierarchy of actors using polyxios.

    Every node becomes a :class:`~fury.actor.Group` that keeps the node name and
    local transform; a node's mesh is added as a surface actor with its per-vertex
    RGB colors and normals. Everything else in the file, including vertex alpha,
    materials, textures and animations, is ignored.

    Parameters
    ----------
    file_path : str
        The path to the scene file. Any format polyxios can read with scene
        support, for example ``.gltf``, ``.glb`` or ``.dae``.
    scene : int, optional
        Index of the scene to load. The default scene of the file is used when None.
    format : str, optional
        The specific file format override (e.g. '.glb'). Inferred from the file
        extension when None.

    Returns
    -------
    Group
        A group holding one child group per root node of the scene. It is empty
        when the file has no scenes and ``scene`` is None.

    Raises
    ------
    ValueError
        If ``scene`` is out of range.
    polyxios.UnsupportedFormatError
        If the file format has no scene support.
    """
    data = px.read_scene(file_path, fmt=format)
    root = Group()
    if scene is None and not data.scenes:
        return root

    index = data.active_scene if scene is None else scene
    if not 0 <= index < len(data.scenes):
        raise ValueError(
            f"scene index {index!r} is out of range; "
            f"the file has {len(data.scenes)} scene(s)."
        )

    arrays = functools.cache(lambda mesh: _mesh_arrays(data.meshes[mesh]))
    for node_index in data.scenes[index]:
        root.add(_actor_node(data, node_index, arrays))
    return root


def _mesh_polydata(mesh):
    """
    Convert a mesh actor to a polyxios mesh.

    Parameters
    ----------
    mesh : Mesh
        The actor to convert.

    Returns
    -------
    polyxios.PolyData
        The triangles with the per-vertex colors and normals of ``mesh``.
    """
    geometry = mesh.geometry
    vertex_attrs = {
        name: np.asarray(getattr(geometry, name).data, dtype=np.float32)
        for name in ("colors", "normals")
        if getattr(geometry, name, None) is not None
    }
    return px.make_polydata(
        np.asarray(geometry.positions.data, dtype=np.float32),
        [("triangle", np.asarray(geometry.indices.data, dtype=np.int32))],
        vertex_attrs=vertex_attrs,
    )


def _scene_data(root):
    """
    Convert an actor hierarchy to a polyxios scene.

    Parameters
    ----------
    root : Group or Mesh
        The actor to convert.

    Returns
    -------
    polyxios.SceneData
        One node per Group or Mesh below ``root``, in depth-first order.
    """
    if isinstance(root, Group):
        top, top_matrix = root.children, root.local.matrix
    else:
        top, top_matrix = (root,), np.eye(4)

    skipped = []
    entries = []
    pending = [(obj, None) for obj in reversed(top)]
    while pending:
        obj, parent = pending.pop()
        if not isinstance(obj, _NODE_TYPES):
            skipped.append(type(obj).__name__)
            continue
        index = len(entries)
        entries.append((obj, parent))
        pending.extend((child, index) for child in reversed(obj.children))

    if skipped:
        warnings.warn(
            f"save_scene skipped {len(skipped)} child object(s) that are neither a "
            f"Group nor a Mesh: {', '.join(sorted(set(skipped)))}.",
            UserWarning,
            stacklevel=3,
        )

    children = [[] for _ in entries]
    roots = []
    for index, (_, parent) in enumerate(entries):
        (roots if parent is None else children[parent]).append(index)

    meshes, nodes = [], []
    for index, (obj, parent) in enumerate(entries):
        mesh = None
        if isinstance(obj, Mesh):
            meshes.append(_mesh_polydata(obj))
            mesh = len(meshes) - 1
        matrix = obj.local.matrix
        if parent is None:
            matrix = top_matrix @ matrix
        nodes.append(
            px.SceneNode(
                name=obj.name, mesh=mesh, children=tuple(children[index]), matrix=matrix
            )
        )
    return px.SceneData(
        meshes=tuple(meshes), nodes=tuple(nodes), scenes=(tuple(roots),)
    )


def save_scene(root, file_path, *, format=None):
    """
    Save actors as a scene-graph file using polyxios.

    Each :class:`~fury.actor.Group` and :class:`~fury.actor.Mesh` becomes a node that
    keeps its name and local transform; a mesh is written with its triangles and
    per-vertex colors and normals. A root group's name is not written and its
    transform is applied to its children. Opacity, visibility, single-color and
    texture materials, other actor types, animations and lights are not written.

    Parameters
    ----------
    root : Group or Mesh
        The actor to save. The children of a group are the root nodes of the
        scene, as returned by :func:`load_scene`.
    file_path : str
        The output path; its extension selects the format, e.g. ``.glb`` or ``.gltf``.
    format : str, optional
        The specific file format override (e.g. '.glb'). Inferred from the file
        extension when None.

    Raises
    ------
    TypeError
        If ``root`` is not a Group or a Mesh.
    polyxios.UnsupportedFormatError
        If the file format has no scene support.

    Warns
    -----
    UserWarning
        If a descendant of ``root`` is neither a Group nor a Mesh; it is skipped
        with everything below it.
    """
    if not isinstance(root, _NODE_TYPES):
        raise TypeError(f"root must be a Group or a Mesh, got {type(root).__name__}.")

    px.write_scene(_scene_data(root), file_path, fmt=format)
