import os
from os.path import join as pjoin
from tempfile import TemporaryDirectory as InTemporaryDirectory
import warnings

# from PIL import Image
import numpy as np
import numpy.testing as npt
import polyxios as px
import pytest

# from fury.decorators import skip_osx
from fury.data import fetch_viz_cubemaps, read_viz_cubemap
from fury.io import (
    get_extension,
    load_cube_map_texture,
    load_image,
    load_image_as_wgpu_texture_view,
    load_image_texture,
    load_network,
    # load_polydata,
    # load_sprite_sheet,
    # load_text,
    read_gltf,
    read_lines,
    read_mesh,
    read_points,
    save_gltf,
    save_image,
    save_network,
)

# save_polydata,
from fury.lib import Texture, wgpu
from fury.testing import assert_greater
from fury.window import ShowManager


def test_get_extension():
    npt.assert_equal(get_extension("image.png"), "png")
    npt.assert_equal(get_extension("archive.tar.gz"), "gz")
    npt.assert_equal(get_extension("/path/to/folder/file.jpg"), "jpg")
    npt.assert_equal(get_extension(".hidden"), "")
    npt.assert_equal(get_extension("noextension"), "")


def test_load_cube_map_texture():
    fetch_viz_cubemaps()
    texture_files = read_viz_cubemap("skybox")
    texture = load_cube_map_texture(texture_files)

    npt.assert_equal(type(texture), Texture)


def test_load_image_texture():
    fetch_viz_cubemaps()
    texture_files = read_viz_cubemap("skybox")
    texture = load_image_texture(texture_files[0])

    npt.assert_equal(type(texture), Texture)


def test_load_image_as_wgpu_texture_view_uses_show_manager_device():
    with InTemporaryDirectory() as tdir:
        data = np.random.randint(0, 255, size=(8, 8, 3), dtype=np.uint8)
        fname_path = pjoin(tdir, "temp.png")
        save_image(data, fname_path, compression_quality=100)

        show_m = ShowManager(window_type="offscreen")
        try:
            texture_view = load_image_as_wgpu_texture_view(fname_path, show_m.device)
        finally:
            show_m.close()

    assert isinstance(texture_view, wgpu.GPUTextureView)
    npt.assert_array_equal(texture_view.texture.size, (8, 8, 1))
    assert texture_view.texture._device is show_m.device


# def test_save_and_load_polydata():
#     l_ext = ["vtk", "fib", "ply", "xml"]
#     fname = "temp-io"

#     for ext in l_ext:
#         with InTemporaryDirectory() as odir:
#             data = np.random.randint(0, 255, size=(50, 3))

#             pd = PolyData()
#             pd.SetPoints(numpy_to_vtk_points(data))

#             fname_path = pjoin(odir, "{0}.{1}".format(fname, ext))
#             save_polydata(pd, fname_path)

#             npt.assert_equal(os.path.isfile(fname_path), True)
#             assert_greater(os.stat(fname_path).st_size, 0)

#             out_pd = load_polydata(fname_path)
#             out_data = numpy_support.vtk_to_numpy(out_pd.GetPoints().GetData())

#             npt.assert_array_equal(data, out_data)

#     npt.assert_raises(
#         IOError,
#         save_polydata,
#         PolyData(),
#         "test.vti",
#         binary=False,
#         color_array_name=None,
#     )
#     npt.assert_raises(
#         IOError,
#         save_polydata,
#         PolyData(),
#         "test.obj",
#         binary=False,
#         color_array_name=None,
#     )
#     npt.assert_raises(IOError, load_polydata, "test.vti")
#     npt.assert_raises(FileNotFoundError, load_polydata, "does-not-exist.obj")


# def test_save_and_load_options():
#     l_ext = ["ply", "vtk"]
#     l_options = [
#         {
#             "color_array_name": "horizon",
#         },
#         {
#             "binary": True,
#         },
#     ]
#     fname = "temp-io"

#     for ext, option in zip(l_ext, l_options):
#         with InTemporaryDirectory() as odir:
#             data = np.random.randint(0, 255, size=(50, 3))

#             pd = PolyData()
#             pd.SetPoints(numpy_to_vtk_points(data))

#             fname_path = pjoin(odir, "{0}.{1}".format(fname, ext))
#             save_polydata(pd, fname_path, **option)

#             npt.assert_equal(os.path.isfile(fname_path), True)
#             assert_greater(os.stat(fname_path).st_size, 0)

#             out_pd = load_polydata(fname_path)
#             out_data = numpy_support.vtk_to_numpy(out_pd.GetPoints().GetData())

#             npt.assert_array_equal(data, out_data)

#     l_ext = ["vtk", "vtp", "ply", "stl", "mni.obj"]
#     l_options = [
#         {},
#         {
#             "binary": False,
#         },
#     ]
#     for ext, option in zip(l_ext, l_options):
#         with InTemporaryDirectory() as odir:
#             data = np.random.randint(0, 255, size=(50, 3))

#             pd = PolyData()
#             pd.SetPoints(numpy_to_vtk_points(data))

#             fname_path = pjoin(odir, "{0}.{1}".format(fname, ext))
#             save_polydata(pd, fname_path, **option)

#             npt.assert_equal(os.path.isfile(fname_path), True)
#             assert_greater(os.stat(fname_path).st_size, 0)


def test_save_and_load_network():
    formats = ["gexf", "gml", "xnet"]
    fname = "temp-network"

    nodes_xyz = np.random.rand(10, 3).astype(np.float32)
    edges_indices = np.array([[0, 1], [1, 2], [2, 3]], dtype=np.int32)
    colors = np.random.rand(10, 4).astype(np.float32)
    network_data = (nodes_xyz, edges_indices, colors)

    for fmt in formats:
        with InTemporaryDirectory() as odir:
            fname_path = pjoin(odir, f"{fname}.{fmt}")

            save_network(network_data, fname_path)

            npt.assert_equal(os.path.isfile(fname_path), True)
            assert_greater(os.stat(fname_path).st_size, 0)

            out_data = load_network(fname_path)

            npt.assert_array_almost_equal(network_data[0], out_data[0], decimal=4)
            npt.assert_array_equal(network_data[1], out_data[1])
            npt.assert_array_almost_equal(network_data[2], out_data[2], decimal=2)

    # Test invalid format
    with InTemporaryDirectory() as odir:
        fname_path = pjoin(odir, f"{fname}.invalid")
        npt.assert_raises(
            ValueError,
            save_network,
            network_data,
            fname_path,
            format="invalid",
        )
        with open(fname_path, "w") as f:
            f.write("invalid data")
        npt.assert_raises(
            ValueError,
            load_network,
            fname_path,
            format="invalid",
        )


def test_read_mesh():
    vertices = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [1, 1, 0]], dtype=np.float64)
    faces = np.array([[0, 1, 2], [1, 3, 2]], dtype=np.int32)
    colors = np.array([[1, 0, 0], [0, 1, 0], [0, 0, 1], [1, 1, 0]], dtype=np.float32)

    poly = px.make_polydata(
        vertices,
        [("triangle", faces)],
        vertex_attrs={"colors": colors},
    )

    with InTemporaryDirectory() as odir:
        fname_path = pjoin(odir, "temp-mesh.vtk")
        px.write(poly, fname_path)

        out_vertices, out_faces, out_colors = read_mesh(fname_path)

    npt.assert_equal(out_vertices.dtype, np.float32)
    npt.assert_equal(out_faces.dtype, np.int32)
    npt.assert_array_almost_equal(out_vertices, vertices)
    npt.assert_array_equal(out_faces, faces)
    npt.assert_array_almost_equal(out_colors, colors)


def test_read_points():
    vertices = np.array([[0, 0, 0], [1, 2, 3], [4, 5, 6], [7, 8, 9]], dtype=np.float64)
    connectivity = np.array([[0], [1], [2], [3]], dtype=np.int32)

    poly = px.make_polydata(vertices, [("vertex", connectivity)])

    with InTemporaryDirectory() as odir:
        fname_path = pjoin(odir, "temp-points.vtk")
        px.write(poly, fname_path)

        out_points, out_colors = read_points(fname_path)

    npt.assert_equal(out_points.dtype, np.float32)
    npt.assert_equal(out_points.shape, (4, 3))
    npt.assert_array_almost_equal(out_points, vertices)
    npt.assert_equal(out_colors, None)


def test_read_lines():
    vertices = np.array([[0, 0, 0], [1, 0, 0], [2, 0, 0], [3, 0, 0]], dtype=np.float64)
    line = np.array([[0, 1, 2, 3]], dtype=np.int32)

    poly = px.make_polydata(vertices, [("poly_line", line)])

    with InTemporaryDirectory() as odir:
        fname_path = pjoin(odir, "temp-lines.vtk")
        px.write(poly, fname_path)

        out_lines, out_colors = read_lines(fname_path)

    npt.assert_equal(len(out_lines), 1)
    npt.assert_equal(out_lines[0].dtype, np.float32)
    npt.assert_array_almost_equal(out_lines[0], vertices)
    npt.assert_equal(out_colors, None)


def test_read_lines_without_line_elements():
    vertices = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0]], dtype=np.float64)
    faces = np.array([[0, 1, 2]], dtype=np.int32)

    poly = px.make_polydata(vertices, [("triangle", faces)])

    with InTemporaryDirectory() as odir:
        fname_path = pjoin(odir, "temp-no-lines.vtk")
        px.write(poly, fname_path)

        out_lines, out_colors = read_lines(fname_path)

    npt.assert_equal(out_lines, [])
    npt.assert_equal(out_colors, None)


def test_read_gltf_applies_node_transforms():
    vertices = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [1, 1, 0]], dtype=np.float64)
    faces = np.array([[0, 1, 2], [1, 3, 2]], dtype=np.int32)
    colors = np.array([[1, 0, 0], [0, 1, 0], [0, 0, 1], [1, 1, 0]], dtype=np.float64)
    normals = np.tile([0.0, 0.0, 1.0], (4, 1))

    poly = px.make_polydata(
        vertices,
        [("triangle", faces)],
        vertex_attrs={"colors": colors, "normals": normals},
    )
    matrix = np.eye(4)
    matrix[:3, 3] = [2, 0, 0]
    scene = px.SceneData(
        meshes=(poly,),
        nodes=(px.SceneNode(mesh=0, matrix=matrix),),
        scenes=((0,),),
    )

    for ext in ("glb", "gltf"):
        with InTemporaryDirectory() as odir:
            fname_path = pjoin(odir, f"temp-scene.{ext}")
            px.write_scene(scene, fname_path)

            with warnings.catch_warnings():
                warnings.simplefilter("error")
                out_vertices, out_faces, out_colors, out_normals = read_gltf(fname_path)

        assert out_vertices.dtype == np.float32
        npt.assert_allclose(out_vertices, vertices + [2, 0, 0], atol=1e-6)
        assert out_faces.dtype == np.int32
        npt.assert_equal(out_faces, faces)
        npt.assert_allclose(out_colors, colors, atol=1e-6)
        npt.assert_allclose(out_normals, normals, atol=1e-6)


def test_read_gltf_partial_vertex_attributes():
    vertices = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0]], dtype=np.float64)
    faces = np.array([[0, 1, 2]], dtype=np.int32)
    attrs = {
        "colors": np.array([[1, 0, 0], [0, 1, 0], [0, 0, 1]], dtype=np.float64),
        "normals": np.tile([0.0, 0.0, 1.0], (3, 1)),
    }

    with_attrs = px.make_polydata(vertices, [("triangle", faces)], vertex_attrs=attrs)
    without_attrs = px.make_polydata(vertices, [("triangle", faces)])
    scene = px.SceneData(
        meshes=(with_attrs, without_attrs),
        nodes=(px.SceneNode(mesh=0), px.SceneNode(mesh=1)),
        scenes=((0, 1),),
    )

    with InTemporaryDirectory() as odir:
        fname_path = pjoin(odir, "temp-partial.glb")
        px.write_scene(scene, fname_path)
        out_vertices, out_faces, out_colors, out_normals = read_gltf(fname_path)

    npt.assert_equal(out_vertices.shape, (6, 3))
    npt.assert_equal(out_faces, [[0, 1, 2], [3, 4, 5]])
    npt.assert_allclose(out_colors[:3], attrs["colors"], atol=1e-6)
    npt.assert_equal(out_colors[3:], np.ones((3, 3)))
    assert out_normals is None


def test_read_gltf_rejects_non_gltf_formats():
    with InTemporaryDirectory() as odir:
        npt.assert_raises(ValueError, read_gltf, pjoin(odir, "scene.dae"))
        npt.assert_raises(ValueError, read_gltf, pjoin(odir, "scene.glb"), format="dae")


def test_save_gltf_round_trip():
    vertices = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [1, 1, 0]], dtype=np.float32)
    faces = np.array([[0, 1, 2], [1, 3, 2]], dtype=np.int32)
    colors = np.array([[1, 0, 0], [0, 1, 0], [0, 0, 1], [1, 1, 0]], dtype=np.float32)
    normals = np.tile(np.array([0, 0, 1], dtype=np.float32), (4, 1))

    for ext in ("glb", "gltf"):
        with InTemporaryDirectory() as odir:
            fname_path = pjoin(odir, f"temp-surface.{ext}")
            save_gltf(vertices, faces, fname_path, colors=colors, normals=normals)

            with warnings.catch_warnings():
                warnings.simplefilter("error")
                poly = px.read_scene(fname_path).to_polydata()

        npt.assert_allclose(poly.vertices, vertices, atol=1e-6)
        npt.assert_equal(poly.faces, faces)
        npt.assert_allclose(poly.vertex_attrs["colors"], colors, atol=1e-6)
        npt.assert_allclose(poly.vertex_attrs["normals"], normals, atol=1e-6)


def test_save_gltf_without_optional_attributes():
    vertices = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0]], dtype=np.float32)
    faces = np.array([[0, 1, 2]], dtype=np.int32)

    with InTemporaryDirectory() as odir:
        fname_path = pjoin(odir, "temp-plain.glb")
        save_gltf(vertices, faces, fname_path)
        poly = px.read_scene(fname_path).to_polydata()

    npt.assert_equal(poly.faces, faces)
    assert "colors" not in poly.vertex_attrs
    assert "normals" not in poly.vertex_attrs


def test_save_gltf_invalid_inputs():
    vertices = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0]], dtype=np.float32)
    faces = np.array([[0, 1, 2]], dtype=np.int32)

    with InTemporaryDirectory() as odir:
        npt.assert_raises(
            ValueError,
            save_gltf,
            vertices,
            faces,
            pjoin(odir, "temp-bad-colors.glb"),
            colors=np.ones((2, 3)),
        )
        npt.assert_raises(
            ValueError,
            save_gltf,
            vertices,
            faces,
            pjoin(odir, "temp-bad-normals.glb"),
            normals=np.ones((4, 3)),
        )
        npt.assert_raises(
            ValueError,
            save_gltf,
            vertices,
            faces,
            pjoin(odir, "temp-surface.obj"),
        )
        npt.assert_raises(
            ValueError,
            save_gltf,
            vertices,
            faces,
            pjoin(odir, "temp-surface.dae"),
        )
        npt.assert_raises(
            ValueError,
            save_gltf,
            vertices,
            faces,
            pjoin(odir, "temp-surface.glb"),
            format="dae",
        )
        assert not os.listdir(odir)


def test_save_load_image():
    l_ext = ["png", "jpeg", "jpg", "bmp", "tiff"]
    fury_logo_link = (
        "https://raw.githubusercontent.com/fury-gl/"
        "fury-communication-assets/main/fury-logo.png"
    )

    invalid_link = "https://picsum.photos/200"
    fname = "temp-io"

    for ext in l_ext:
        with InTemporaryDirectory() as odir:
            data = np.random.randint(0, 255, size=(50, 3), dtype=np.uint8)
            url_image = load_image(fury_logo_link)

            url_fname_path = pjoin(odir, f"fury_logo.{ext}")
            fname_path = pjoin(odir, f"{fname}.{ext}")

            save_image(data, fname_path, compression_quality=100)
            save_image(url_image, url_fname_path, compression_quality=100)

            npt.assert_equal(os.path.isfile(fname_path), True)
            npt.assert_equal(os.path.isfile(url_fname_path), True)

            assert_greater(os.stat(fname_path).st_size, 0)
            assert_greater(os.stat(url_fname_path).st_size, 0)

            out_image = load_image(fname_path)
            if ext not in ["jpeg", "jpg", "tiff"]:
                npt.assert_array_equal(data[..., 0], out_image[..., 0])
            else:
                npt.assert_array_almost_equal(
                    data[..., 0], out_image[..., 0], decimal=0
                )

    npt.assert_raises(
        IOError,
        load_image,
        invalid_link,
    )
    npt.assert_raises(
        IOError,
        load_image,
        "test.vtk",
    )
    npt.assert_raises(
        ValueError,
        save_image,
        np.random.randint(0, 255, size=(50, 3)),
        "test.vtk",
        compression_quality=75,
        compression_type="deflation",
        dpi=(72, 72),
    )
    npt.assert_raises(
        ValueError,
        save_image,
        np.random.randint(0, 255, size=(50, 3)),
        "test.vtk",
        compression_quality=75,
        compression_type="deflation",
        dpi=(72, 72),
    )
    npt.assert_raises(
        ValueError,
        save_image,
        np.random.randint(0, 255, size=(50, 3, 1, 1)),
        "test.png",
        compression_quality=75,
        compression_type="deflation",
        dpi=(72, 72),
    )

    # Test valid TIFF compression types produce files
    for ct in [None, "lzw", "deflation"]:
        with InTemporaryDirectory() as odir:
            data = np.random.randint(0, 255, size=(50, 3), dtype=np.uint8)
            fname_path = pjoin(odir, f"{fname}.tif")

            save_image(data, fname_path, compression_type=ct)
            npt.assert_equal(os.path.isfile(fname_path), True)
            assert_greater(os.stat(fname_path).st_size, 0)

    # Test that compression actually changes file output
    with InTemporaryDirectory() as odir:
        data = np.zeros((100, 100, 3), dtype=np.uint8)
        path_none = pjoin(odir, "none.tiff")
        path_lzw = pjoin(odir, "lzw.tiff")
        path_deflate = pjoin(odir, "deflate.tiff")

        save_image(data, path_none, compression_type=None)
        save_image(data, path_lzw, compression_type="lzw")
        save_image(data, path_deflate, compression_type="deflation")

        size_none = os.stat(path_none).st_size
        size_lzw = os.stat(path_lzw).st_size
        size_deflate = os.stat(path_deflate).st_size

        # Compressed files should be smaller than uncompressed for uniform data
        assert size_lzw < size_none
        assert size_deflate < size_none

    # Test invalid compression type raises OSError
    npt.assert_raises(
        OSError,
        save_image,
        np.random.randint(0, 255, size=(50, 3), dtype=np.uint8),
        "test.tiff",
        compression_type="invalid",
    )


def test_save_image_dtype():
    """Test saving images with different dtypes, auto-conversion, and roundtrip."""
    with InTemporaryDirectory() as odir:
        # 1. Roundtrip: 2D uint16 preserved with default dtype=None (PNG & TIFF)
        data_u16 = np.arange(100, dtype=np.uint16).reshape((10, 10))
        fname_u16_png = pjoin(odir, "test_u16.png")
        fname_u16_tif = pjoin(odir, "test_u16.tiff")
        save_image(data_u16, fname_u16_png)
        save_image(data_u16, fname_u16_tif)
        loaded_u16_png = load_image(fname_u16_png)
        loaded_u16_tif = load_image(fname_u16_tif)
        npt.assert_equal(loaded_u16_png.dtype, np.uint16)
        npt.assert_array_equal(loaded_u16_png, data_u16)
        npt.assert_equal(loaded_u16_tif.dtype, np.uint16)
        npt.assert_array_equal(loaded_u16_tif, data_u16)

        # 2. Roundtrip: 2D float32 preserved with default dtype=None (TIFF)
        data_f32 = np.linspace(0.0, 1.0, 100, dtype=np.float32).reshape((10, 10))
        fname_f32 = pjoin(odir, "test_f32_native.tiff")
        save_image(data_f32, fname_f32)
        loaded_f32 = load_image(fname_f32)
        npt.assert_equal(loaded_f32.dtype, np.float32)
        npt.assert_allclose(loaded_f32, data_f32, atol=1e-6)

        # 3. Roundtrip: uint8 2D and 3D RGB preserved
        data_u8_2d = np.arange(25, dtype=np.uint8).reshape((5, 5))
        fname_u8_2d = pjoin(odir, "test_u8_2d.png")
        save_image(data_u8_2d, fname_u8_2d)
        loaded_u8_2d = load_image(fname_u8_2d)
        npt.assert_equal(loaded_u8_2d.dtype, np.uint8)
        npt.assert_array_equal(loaded_u8_2d, data_u8_2d)

        # 4. In-range float64 RGB array converts to uint8 with NO warning (Issue #733)
        data_f64 = np.zeros((20, 20, 3), dtype=np.float64)
        data_f64[:, :, 0] = 200.0
        data_f64[:, :, 1] = 100.0
        fname_f64 = pjoin(odir, "test_f64.png")
        with warnings.catch_warnings():
            warnings.simplefilter("error", UserWarning)
            save_image(data_f64, fname_f64)
        loaded = load_image(fname_f64)
        npt.assert_equal(loaded.dtype, np.uint8)
        npt.assert_equal(loaded[0, 0, :2], [200, 100])

        # 5. Plain float64 all-zeros converts to uint8 with NO warning
        data_zeros = np.zeros((10, 10), dtype=np.float64)
        fname_zeros = pjoin(odir, "test_zeros.png")
        with warnings.catch_warnings():
            warnings.simplefilter("error", UserWarning)
            save_image(data_zeros, fname_zeros)
        loaded_zeros = load_image(fname_zeros)
        npt.assert_equal(loaded_zeros.dtype, np.uint8)
        npt.assert_array_equal(loaded_zeros, 0)

        # 6. Normalized float32 in [0.0, 1.0] scales to [0, 255] and warns
        data_norm = np.array([[0.0, 0.5, 1.0]], dtype=np.float32)
        fname_norm = pjoin(odir, "test_norm.png")
        with pytest.warns(UserWarning, match="scaled to \\[0, 255\\]"):
            save_image(data_norm, fname_norm)
        loaded_norm = load_image(fname_norm)
        npt.assert_equal(loaded_norm.dtype, np.uint8)
        npt.assert_equal(loaded_norm[0], [0, 128, 255])

        # 7. In-range integer converts to uint8 with NO warning
        data_i32_inrange = np.array([[0, 128, 255]], dtype=np.int32)
        fname_i32_inrange = pjoin(odir, "test_i32_inrange.png")
        with warnings.catch_warnings():
            warnings.simplefilter("error", UserWarning)
            save_image(data_i32_inrange, fname_i32_inrange)
        loaded_i32_inrange = load_image(fname_i32_inrange)
        npt.assert_equal(loaded_i32_inrange.dtype, np.uint8)
        npt.assert_array_equal(loaded_i32_inrange[0], [0, 128, 255])

        # 8. Out-of-bounds integer clips and warns
        data_i32_oob = np.array([[[-10, 150, 300]]], dtype=np.int32)
        fname_i32_oob = pjoin(odir, "test_i32_oob.png")
        with pytest.warns(UserWarning, match="values will be clipped"):
            save_image(data_i32_oob, fname_i32_oob)
        loaded_i32_oob = load_image(fname_i32_oob)
        npt.assert_equal(loaded_i32_oob.dtype, np.uint8)
        npt.assert_equal(loaded_i32_oob[0, 0], [0, 150, 255])

        # 9. Out-of-bounds float clips and warns
        data_oob_float = np.array([[[-10.0, 100.0, 300.0]]], dtype=np.float64)
        fname_oob_float = pjoin(odir, "test_oob_float.png")
        with pytest.warns(UserWarning, match="values will be clipped"):
            save_image(data_oob_float, fname_oob_float)
        loaded_oob = load_image(fname_oob_float)
        npt.assert_equal(loaded_oob.dtype, np.uint8)
        npt.assert_equal(loaded_oob[0, 0], [0, 100, 255])

        # 10. Boolean array converts with warning
        data_bool = np.array([[True, False], [False, True]])
        fname_bool = pjoin(odir, "test_bool.png")
        with pytest.warns(UserWarning, match="Boolean image data"):
            save_image(data_bool, fname_bool)
        loaded_bool = load_image(fname_bool)
        npt.assert_equal(loaded_bool.dtype, np.uint8)
        npt.assert_array_equal(loaded_bool, [[255, 0], [0, 255]])

        # 11. Float-to-float preserves values without scaling and without warning
        data_f64_norm = np.array([[0.0, 0.5, 1.0]], dtype=np.float64)
        fname_f32_cast = pjoin(odir, "test_f32_cast.tiff")
        with warnings.catch_warnings():
            warnings.simplefilter("error", UserWarning)
            save_image(data_f64_norm, fname_f32_cast, dtype=np.float32)
        loaded_f32_cast = load_image(fname_f32_cast)
        npt.assert_equal(loaded_f32_cast.dtype, np.float32)
        npt.assert_allclose(loaded_f32_cast, [[0.0, 0.5, 1.0]], atol=1e-6)

        # 12. Float to uint16: does NOT scale [0, 1], preserves values
        data_f_to_u16 = np.array([[0.0, 1000.4, 60000.6]], dtype=np.float64)
        fname_u16_cast = pjoin(odir, "test_u16_cast.tiff")
        save_image(data_f_to_u16, fname_u16_cast, dtype=np.uint16)
        loaded_u16_cast = load_image(fname_u16_cast)
        npt.assert_equal(loaded_u16_cast.dtype, np.uint16)
        npt.assert_array_equal(loaded_u16_cast, [[0, 1000, 60001]])

        # 13. (H, W, 1) shape is supported and squeezed to 2D
        data_1ch = np.zeros((10, 10, 1), dtype=np.uint8)
        data_1ch[2:5, 2:5, 0] = 200
        fname_1ch = pjoin(odir, "test_1ch.png")
        save_image(data_1ch, fname_1ch)
        loaded_1ch = load_image(fname_1ch)
        npt.assert_equal(loaded_1ch.dtype, np.uint8)
        npt.assert_equal(loaded_1ch.shape, (10, 10))

        # 14. Validation errors: unified exception ValueError
        # Empty array
        empty_arr = np.zeros((0, 0, 3), dtype=np.uint8)
        npt.assert_raises(ValueError, save_image, empty_arr, pjoin(odir, "empty.png"))

        # Bad dimensions (1D and 4D)
        npt.assert_raises(ValueError, save_image, np.zeros(10), pjoin(odir, "1d.png"))
        npt.assert_raises(
            ValueError, save_image, np.zeros((2, 2, 2, 2)), pjoin(odir, "4d.png")
        )

        # Bad channel count (3D with 2 channels)
        npt.assert_raises(
            ValueError, save_image, np.zeros((10, 10, 2)), pjoin(odir, "2ch.png")
        )

        # Unsupported dtype (complex)
        complex_arr = np.zeros((10, 10), dtype=np.complex64)
        npt.assert_raises(
            ValueError, save_image, complex_arr, pjoin(odir, "complex.png")
        )

        # Invalid extension
        npt.assert_raises(
            ValueError, save_image, np.zeros((10, 10)), pjoin(odir, "bad_ext.xyz")
        )

        # Float containing NaN converted to integer
        nan_arr = np.array([[np.nan, 10.0], [20.0, 30.0]])
        npt.assert_raises(ValueError, save_image, nan_arr, pjoin(odir, "nan.png"))

        # Combinations Pillow cannot write
        # Float to PNG
        npt.assert_raises(
            ValueError,
            save_image,
            np.zeros((10, 10), dtype=np.float32),
            pjoin(odir, "float.png"),
            dtype=np.float32,
        )

        # 3D float to TIFF
        npt.assert_raises(
            ValueError,
            save_image,
            np.zeros((10, 10, 3), dtype=np.float32),
            pjoin(odir, "float3d.tiff"),
            dtype=np.float32,
        )

        # 16-bit to JPEG
        npt.assert_raises(
            ValueError,
            save_image,
            np.zeros((10, 10), dtype=np.uint16),
            pjoin(odir, "u16.jpg"),
            dtype=np.uint16,
        )

        # 3D 16-bit to PNG
        npt.assert_raises(
            ValueError,
            save_image,
            np.zeros((10, 10, 3), dtype=np.uint16),
            pjoin(odir, "u16_3d.png"),
            dtype=np.uint16,
        )

        # Unsupported explicit target dtypes (e.g. int64, uint64, float16)
        for bad_dtype in (np.int64, np.uint64, np.float16):
            npt.assert_raises(
                ValueError,
                save_image,
                np.zeros((10, 10), dtype=np.uint8),
                pjoin(odir, "bad_dtype.tiff"),
                dtype=bad_dtype,
            )

        # Invalid compression_type on float32 TIFF still raises OSError
        npt.assert_raises(
            OSError,
            save_image,
            np.zeros((10, 10), dtype=np.float32),
            pjoin(odir, "bad_comp_f32.tiff"),
            compression_type="gzip",
        )


# @pytest.mark.skipif(
#     skip_osx,
#     reason="This test does not work on OSX due to "
#     "libpng version conflict. Need to be "
#     "introspected on Travis",
# )
# def test_pillow():
#     with InTemporaryDirectory() as odir:
#         data = (255 * np.random.rand(400, 255, 4)).astype(np.uint8)
#         fname_path = pjoin(odir, "test.png")

#         for opt1, opt2 in [
# (True, True), (False, True), (True, False), (False, False)]:
#             if not opt1:
#                 with pytest.warns(UserWarning):
#                     save_image(data, fname_path, use_pillow=opt1)
#             else:
#                 save_image(data, fname_path, use_pillow=opt1)
#             data2 = load_image(fname_path, use_pillow=opt2)
#             npt.assert_array_almost_equal(data, data2)
#             npt.assert_equal(data.dtype, data2.dtype)

#         dpi_tolerance = 0.01

#         save_image(data, fname_path, use_pillow=True)
#         img_dpi = Image.open(fname_path).info.get("dpi")
#         assert abs(72 - img_dpi[0]) < dpi_tolerance
#         assert abs(72 - img_dpi[1]) < dpi_tolerance

#         save_image(data, fname_path, use_pillow=True, dpi=300)
#         img_dpi = Image.open(fname_path).info.get("dpi")
#         assert abs(300 - img_dpi[0]) < dpi_tolerance
#         assert abs(300 - img_dpi[1]) < dpi_tolerance

#         save_image(data, fname_path, use_pillow=True, dpi=(45, 45))
#         img_dpi = Image.open(fname_path).info.get("dpi")
#         assert abs(45 - img_dpi[0]) < dpi_tolerance
#         assert abs(45 - img_dpi[1]) < dpi_tolerance

#         save_image(data, fname_path, use_pillow=True, dpi=(300, 72))
#         img_dpi = Image.open(fname_path).info.get("dpi")
#         assert abs(300 - img_dpi[0]) < dpi_tolerance
#         assert abs(72 - img_dpi[1]) < dpi_tolerance


# def test_load_sprite_sheet():
#     sprite_URL = (
#         "https://raw.githubusercontent.com/"
#         "fury-gl/fury-data/master/unittests/fury_sprite.png"
#     )

#     with InTemporaryDirectory() as tdir:
#         sprites = load_sprite_sheet(sprite_URL, 5, 5)

#         for idx, sprite in enumerate(list(sprites.values())):
#             img_name = f"{idx}.png"
#             save_image(sprite, os.path.join(tdir, img_name))

#         sprite_count = len(os.listdir(tdir))
#         npt.assert_equal(sprite_count, 25)

#         vtktype_sprites = load_sprite_sheet(sprite_URL, 5, 5, as_vtktype=True)

#         for vtk_sprite in list(vtktype_sprites.values()):
#             npt.assert_equal(isinstance(vtk_sprite, ImageData), True)


# def test_load_text():
#     with InTemporaryDirectory() as tdir:
#         test_file_name = "test.txt"

#         # Test file does not exist
#         npt.assert_raises(IOError, load_text, test_file_name)

#         # Saving file with content
#         test_file_contents = "This is some test text."
#         test_fname = os.path.join(tdir, test_file_name)
#         test_file = open(test_fname, "w")
#         test_file.write(test_file_contents)
#         test_file.close()

#         npt.assert_string_equal(load_text(test_fname), test_file_contents)
