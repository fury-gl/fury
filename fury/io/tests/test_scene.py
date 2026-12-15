import base64
import json

import numpy as np
import numpy.testing as npt
import polyxios as px
import pytest

from fury import actor, window
from fury.actor import Group, Mesh
from fury.io import load_scene, save_scene
from fury.lib import MeshStandardMaterial


def _translation(x=0.0, y=0.0, z=0.0):
    matrix = np.eye(4)
    matrix[:3, 3] = [x, y, z]
    return matrix


def _triangle(*, attrs=True):
    vertices = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0]], dtype=np.float64)
    vertex_attrs = {}
    if attrs:
        vertex_attrs = {
            "colors": np.array([[1, 0, 0], [0, 1, 0], [0, 0, 1]], dtype=np.float64),
            "normals": np.tile([0.0, 0.0, 1.0], (3, 1)),
        }
    return px.make_polydata(
        vertices, [("triangle", np.array([[0, 1, 2]]))], vertex_attrs=vertex_attrs
    )


def _hierarchy_scene():
    nodes = (
        px.SceneNode(name="parent", mesh=0, matrix=_translation(2), children=(1, 3)),
        px.SceneNode(name="child", mesh=1, matrix=_translation(0, 3)),
        px.SceneNode(name="copy", mesh=0),
        px.SceneNode(name="pivot"),
    )
    return px.SceneData(
        meshes=(_triangle(), _triangle(attrs=False)),
        nodes=nodes,
        scenes=((0, 2), (2,)),
        active_scene=0,
    )


def _write_gltf(path, gltf):
    path.write_text(json.dumps({"asset": {"version": "2.0"}, **gltf}))
    return str(path)


def _write_partial_colors_gltf(path):
    positions = _triangle().vertices.astype("<f4")
    colors = _triangle().vertex_attrs["colors"].astype("<f4")
    indices = np.array([0, 1, 2, 0], dtype="<u2")
    blob = positions.tobytes() + colors.tobytes() + indices.tobytes()
    uri = "data:application/octet-stream;base64," + base64.b64encode(blob).decode()
    return _write_gltf(
        path,
        {
            "scene": 0,
            "scenes": [{"nodes": [0]}],
            "nodes": [{"mesh": 0}],
            "meshes": [
                {
                    "primitives": [
                        {"attributes": {"POSITION": 0, "COLOR_0": 1}, "indices": 2},
                        {"attributes": {"POSITION": 0}, "indices": 2},
                    ]
                }
            ],
            "buffers": [{"byteLength": len(blob), "uri": uri}],
            "bufferViews": [
                {"buffer": 0, "byteOffset": 0, "byteLength": 36},
                {"buffer": 0, "byteOffset": 36, "byteLength": 36},
                {"buffer": 0, "byteOffset": 72, "byteLength": 6},
            ],
            "accessors": [
                {
                    "bufferView": 0,
                    "componentType": 5126,
                    "count": 3,
                    "type": "VEC3",
                    "min": [0, 0, 0],
                    "max": [1, 1, 0],
                },
                {"bufferView": 1, "componentType": 5126, "count": 3, "type": "VEC3"},
                {"bufferView": 2, "componentType": 5123, "count": 3, "type": "SCALAR"},
            ],
        },
    )


@pytest.fixture
def hierarchy_path(tmp_path):
    path = str(tmp_path / "hierarchy.glb")
    px.write_scene(_hierarchy_scene(), path)
    return path


def test_load_scene_mirrors_node_hierarchy(hierarchy_path):
    root = load_scene(hierarchy_path)

    assert isinstance(root, Group)
    parent, copy = root.children
    assert (parent.name, copy.name) == ("parent", "copy")
    assert all(isinstance(node, Group) for node in (parent, copy))

    parent_mesh, child, pivot = parent.children
    assert isinstance(parent_mesh, Mesh)
    assert (child.name, pivot.name) == ("child", "pivot")
    assert pivot.children == ()
    child_mesh = child.children[0]
    assert isinstance(child_mesh, Mesh)

    npt.assert_allclose(parent.local.matrix, _translation(2), atol=1e-6)
    npt.assert_allclose(child.local.matrix, _translation(0, 3), atol=1e-6)
    npt.assert_allclose(child_mesh.world.position, [2, 3, 0], atol=1e-6)


def test_load_scene_shared_mesh_gives_independent_actors(hierarchy_path):
    parent, copy = load_scene(hierarchy_path).children
    first, second = parent.children[0].geometry, copy.children[0].geometry

    assert first is not second
    npt.assert_array_equal(first.positions.data, second.positions.data)
    npt.assert_array_equal(first.colors.data, second.colors.data)
    assert not np.shares_memory(first.colors.data, second.colors.data)


def test_load_scene_mesh_buffers(hierarchy_path):
    root = load_scene(hierarchy_path)
    with_attrs = root.children[0].children[0].geometry
    plain = root.children[0].children[1].children[0].geometry
    expected = _triangle()

    assert with_attrs.positions.data.dtype == np.float32
    npt.assert_allclose(with_attrs.positions.data, expected.vertices, atol=1e-6)
    assert with_attrs.indices.data.dtype == np.int32
    npt.assert_equal(with_attrs.indices.data, [[0, 1, 2]])
    npt.assert_allclose(
        with_attrs.colors.data, expected.vertex_attrs["colors"], atol=1e-6
    )
    npt.assert_allclose(
        with_attrs.normals.data, expected.vertex_attrs["normals"], atol=1e-6
    )
    assert getattr(plain, "colors", None) is None


def test_load_scene_fills_missing_colors_with_white(tmp_path):
    path = _write_partial_colors_gltf(tmp_path / "partial-colors.gltf")

    out = load_scene(path).children[0].children[0].geometry.colors.data

    npt.assert_allclose(out[:3], _triangle().vertex_attrs["colors"], atol=1e-6)
    npt.assert_equal(out[3:], np.ones((3, 3)))


def _write_material_scene(path, *, attrs):
    poly = _triangle(attrs=attrs)
    poly = px.make_polydata(
        poly.vertices,
        [("triangle", np.array([[0, 1, 2]]))],
        vertex_attrs=poly.vertex_attrs,
        element_attrs={"material": np.array([1], dtype=np.int32)},
    )
    materials = (
        px.SceneMaterial(base_color=(1.0, 1.0, 1.0, 1.0)),
        px.SceneMaterial(
            base_color=(0.2, 0.4, 0.6, 1.0),
            metallic=0.7,
            roughness=0.3,
            emissive=(0.25, 0.25, 0.25),
        ),
    )
    px.write_scene(
        px.SceneData(
            meshes=(poly,),
            nodes=(px.SceneNode(mesh=0),),
            scenes=((0,),),
            materials=materials,
        ),
        path,
    )
    return path


def test_load_scene_reads_pbr_material(tmp_path):
    path = _write_material_scene(str(tmp_path / "material.glb"), attrs=False)

    material = load_scene(path).children[0].children[0].material

    assert isinstance(material, MeshStandardMaterial)
    npt.assert_allclose(tuple(material.color)[:3], [0.2, 0.4, 0.6], atol=1e-6)
    npt.assert_allclose((material.metalness, material.roughness), [0.7, 0.3], atol=1e-6)
    # glTF emissiveFactor is linear; 0.25 linear is 0.537 in sRGB.
    npt.assert_allclose(tuple(material.emissive)[:3], [0.5371] * 3, atol=1e-4)


def test_load_scene_vertex_colors_override_material(tmp_path):
    path = _write_material_scene(str(tmp_path / "material.glb"), attrs=True)

    mesh = load_scene(path).children[0].children[0]

    npt.assert_allclose(
        mesh.geometry.colors.data, _triangle().vertex_attrs["colors"], atol=1e-6
    )
    assert mesh.material.metalness == pytest.approx(0.7)


def test_load_scene_skips_meshes_without_surfaces(tmp_path):
    line = px.make_polydata(
        _triangle().vertices, [("line", np.array([[0, 1], [1, 2]]))]
    )
    path = str(tmp_path / "line.glb")
    px.write_scene(
        px.SceneData(meshes=(line,), nodes=(px.SceneNode(mesh=0),), scenes=((0,),)),
        path,
    )

    (node,) = load_scene(path).children

    assert node.children == ()


def test_load_scene_selects_scene(hierarchy_path):
    assert [n.name for n in load_scene(hierarchy_path).children] == ["parent", "copy"]
    assert [n.name for n in load_scene(hierarchy_path, scene=1).children] == ["copy"]

    for bad in (2, -1):
        with pytest.raises(ValueError, match="scene"):
            load_scene(hierarchy_path, scene=bad)


def test_load_scene_without_scenes_is_empty(tmp_path):
    path = _write_gltf(tmp_path / "empty.gltf", {})

    root = load_scene(path)

    assert isinstance(root, Group)
    assert root.children == ()
    with pytest.raises(ValueError, match="scene"):
        load_scene(path, scene=0)


def _triangle_mesh(**kwargs):
    vertices = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0]], dtype=np.float32)
    faces = np.array([[0, 1, 2]], dtype=np.int32)
    return actor.surface(vertices, faces, **kwargs)


def _surface_group():
    colors = np.array([[1, 0, 0], [0, 1, 0], [0, 0, 1]], dtype=np.float32)
    normals = np.tile(np.array([0, 0, 1], dtype=np.float32), (3, 1))
    colored = _triangle_mesh(colors=colors, normals=normals)
    plain = _triangle_mesh()
    plain.local.matrix = _translation(0, 2)
    node = Group()
    node.local.matrix = _translation(4)
    node.add(colored, plain)
    root = Group()
    root.add(node)
    return root


@pytest.mark.parametrize("ext", ["glb", "gltf"])
def test_save_scene_round_trip(tmp_path, ext):
    path = str(tmp_path / f"round.{ext}")
    source = _surface_group()

    save_scene(source, path)
    loaded = load_scene(path)

    (src_node,), (out_node,) = source.children, loaded.children
    npt.assert_allclose(out_node.local.matrix, src_node.local.matrix, atol=1e-6)
    assert len(out_node.children) == 2
    for src, out in zip(src_node.children, out_node.children, strict=True):
        (out_mesh,) = out.children
        npt.assert_allclose(out.local.matrix, src.local.matrix, atol=1e-6)
        npt.assert_allclose(
            out_mesh.geometry.positions.data, src.geometry.positions.data, atol=1e-6
        )
        npt.assert_equal(out_mesh.geometry.indices.data, src.geometry.indices.data)

    src_colored = src_node.children[0].geometry
    colored, plain = (out.children[0].geometry for out in out_node.children)
    npt.assert_allclose(colored.colors.data, src_colored.colors.data, atol=1e-6)
    npt.assert_allclose(colored.normals.data, src_colored.normals.data, atol=1e-6)
    for name in ("colors", "normals"):
        assert getattr(plain, name, None) is None


def test_save_scene_applies_root_group_transform(tmp_path):
    path = str(tmp_path / "root.glb")
    root = _surface_group()
    root.local.position = (5, 0, 0)

    save_scene(root, path)
    (node,) = load_scene(path).children

    npt.assert_allclose(node.world.position, [9, 0, 0], atol=1e-6)


def test_save_scene_mesh_with_children(tmp_path):
    path = str(tmp_path / "nested.glb")
    parent = _triangle_mesh()
    child = _triangle_mesh()
    child.local.matrix = _translation(0, 3)
    parent.add(child)

    save_scene(parent, path)
    (node,) = load_scene(path).children

    parent_mesh, child_node = node.children
    assert isinstance(parent_mesh, Mesh)
    (child_mesh,) = child_node.children
    npt.assert_allclose(child_mesh.world.position, [0, 3, 0], atol=1e-6)


def test_save_scene_warns_on_skipped_children(tmp_path):
    path = str(tmp_path / "skipped.glb")
    root = _surface_group()
    points = np.zeros((1, 3))
    root.add(actor.point(points))
    root.children[0].add(actor.point(points))

    with pytest.warns(UserWarning, match="skipped 2 .*Points"):
        save_scene(root, path)
    (node,) = load_scene(path).children

    assert len(node.children) == 2


def test_save_scene_format_override(tmp_path):
    path = str(tmp_path / "scene.bin")

    save_scene(_surface_group(), path, format=".glb")
    (node,) = load_scene(path, format=".glb").children

    assert len(node.children) == 2


def test_save_scene_rejects_other_roots(tmp_path):
    with pytest.raises(TypeError, match="Group or a Mesh"):
        save_scene(window.Scene(), str(tmp_path / "scene.glb"))
    assert not list(tmp_path.iterdir())


def test_save_scene_rejects_formats_without_scenes(tmp_path):
    with pytest.raises(px.UnsupportedFormatError):
        save_scene(_surface_group(), str(tmp_path / "mesh.obj"))
    assert not list(tmp_path.iterdir())
