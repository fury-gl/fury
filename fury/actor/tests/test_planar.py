import numpy as np
import numpy.testing as npt
import pytest

from fury import actor, window
from fury.actor import Group
from fury.actor.tests._helpers import (
    assert_rejects_pbr_params_on_phong,
    assert_supports_pbr,
    render_snapshot,
    validate_actors,
)
from fury.colormap import create_colormap
from fury.optpkg import optional_package

_, have_matplotlib, _ = optional_package("matplotlib")


def test_square():
    centers = np.array([[0, 0, 0]])
    colors = np.array([[1, 0, 0]])
    validate_actors(centers=centers, colors=colors, actor_type="square")


def test_disk():
    centers = np.array([[0, 0, 0]])
    colors = np.array([[1, 0, 0]])
    validate_actors(centers=centers, colors=colors, actor_type="disk")
    validate_actors(centers=centers, colors=colors, actor_type="disk", sectors=8)


def test_triangle():
    centers = np.array([[0, 0, 0]])
    colors = np.array([[1, 0, 0]])
    validate_actors(centers=centers, colors=colors, actor_type="triangle")


def test_ring():
    centers = np.array([[0, 0, 0]])
    colors = np.array([[1, 0, 0]])
    scene = window.Scene()
    ring_actor = actor.ring(centers=centers, colors=colors)
    scene.add(ring_actor)

    npt.assert_array_equal(ring_actor.local.position, centers[0])

    mean_vertex = np.round(np.mean(ring_actor.geometry.positions.view, axis=0))
    npt.assert_array_almost_equal(mean_vertex, centers[0])

    arr = window.snapshot(scene=scene, fname=None, return_array=True)
    report = window.analyze_snapshot(arr, find_objects=True)
    assert report.objects >= 1

    mean_r, mean_g, mean_b, _mean_a = np.mean(arr.reshape(-1, arr.shape[2]), axis=0)

    assert mean_r > mean_b and mean_r > mean_g
    scene.remove(ring_actor)

    ring_actor_1 = actor.ring(centers=centers, colors=colors, material="basic")
    scene.add(ring_actor_1)
    arr = window.snapshot(scene=scene, fname=None, return_array=True)
    report = window.analyze_snapshot(arr, colors=(255, 0, 0), find_objects=True)
    assert report.objects >= 1
    assert report.colors_found == [True]

    mean_r, mean_g, mean_b, _mean_a = np.mean(arr.reshape(-1, arr.shape[2]), axis=0)

    assert mean_r > mean_b and mean_r > mean_g
    assert 0 < mean_r < 255
    assert mean_g == 0 and mean_b == 0

    scene.remove(ring_actor_1)


def test_point():
    centers = np.array([[0, 0, 0]])
    colors = np.array([[1, 0, 0]])
    scene = window.Scene()
    point_actor = actor.point(centers=centers, colors=colors)
    scene.add(point_actor)

    npt.assert_array_equal(point_actor.local.position, centers[0])

    mean_vertex = np.round(np.mean(point_actor.geometry.positions.view, axis=0))
    npt.assert_array_almost_equal(mean_vertex, centers[0])

    arr = window.snapshot(scene=scene, fname=None, return_array=True)
    report = window.analyze_snapshot(arr, find_objects=True)
    assert report.objects >= 1

    mean_r, mean_g, mean_b, _mean_a = np.mean(arr.reshape(-1, arr.shape[2]), axis=0)

    assert mean_r > mean_b and mean_r > mean_g
    scene.remove(point_actor)

    point_actor_1 = actor.point(centers=centers, colors=colors, material="gaussian")
    scene.add(point_actor_1)
    arr = window.snapshot(scene=scene, fname=None, return_array=True)
    report = window.analyze_snapshot(arr, find_objects=True)
    assert report.objects >= 1

    mean_r, mean_g, mean_b, _mean_a = np.mean(arr.reshape(-1, arr.shape[2]), axis=0)

    assert mean_r > mean_b and mean_r > mean_g
    assert 0 < mean_r < 255
    assert mean_g == 0 and mean_b == 0

    scene.remove(point_actor_1)


def test_marker():
    centers = np.array([[0, 0, 0]])
    colors = np.array([[1, 0, 0]])
    scene = window.Scene()
    marker_actor = actor.marker(centers=centers, colors=colors)
    scene.add(marker_actor)

    npt.assert_array_equal(marker_actor.local.position, centers[0])

    mean_vertex = np.round(np.mean(marker_actor.geometry.positions.view, axis=0))
    npt.assert_array_almost_equal(mean_vertex, centers[0])

    arr = window.snapshot(scene=scene, fname=None, return_array=True)
    report = window.analyze_snapshot(arr, find_objects=True)
    assert report.objects >= 1

    mean_r, mean_g, mean_b, _mean_a = np.mean(arr.reshape(-1, arr.shape[2]), axis=0)

    assert mean_r > mean_b and mean_r > mean_g
    scene.remove(marker_actor)

    marker_actor_1 = actor.marker(centers=centers, colors=colors, marker="heart")
    scene.add(marker_actor_1)
    arr = window.snapshot(scene=scene, fname=None, return_array=True)
    report = window.analyze_snapshot(arr, find_objects=True)
    assert report.objects >= 1

    mean_r, mean_g, mean_b, _mean_a = np.mean(arr.reshape(-1, arr.shape[2]), axis=0)

    assert mean_r > mean_b and mean_r > mean_g
    assert 0 < mean_r < 255
    assert mean_g == 0 and mean_b == 0

    scene.remove(marker_actor_1)


def test_text():
    text = "FURY"
    position1 = np.array([1.0, 0.0, 0.0])
    position2 = np.array([1.0, 2.0, 1.0])
    scene = window.Scene()

    text_actor = actor.text(text=text, anchor="middle-center", position=position1)
    scene.add(text_actor)

    npt.assert_array_equal(text_actor.local.position, position1)

    arr = window.snapshot(scene=scene, fname=None, return_array=True)
    report = window.analyze_snapshot(arr, find_objects=True)
    assert report.objects >= 1

    mean_r, mean_g, mean_b, _mean_a = np.mean(arr.reshape(-1, arr.shape[2]), axis=0)

    assert mean_r == mean_b and mean_r == mean_g
    assert 0 < mean_r < 255
    assert 0 < mean_g < 255
    assert 0 < mean_b < 255

    scene.remove(text_actor)

    text1 = "HELLO"
    text_actor_1 = actor.text(text=text1, anchor="middle-center", position=position2)
    scene.add(text_actor_1)
    npt.assert_array_equal(text_actor_1.local.position, position2)
    arr = window.snapshot(scene=scene, fname=None, return_array=True)
    report = window.analyze_snapshot(arr, find_objects=True)
    assert report.objects >= 1

    mean_r, mean_g, mean_b, _mean_a = np.mean(arr.reshape(-1, arr.shape[2]), axis=0)

    assert mean_r == mean_b and mean_r == mean_g
    assert 0 < mean_r < 255
    assert 0 < mean_g < 255
    assert 0 < mean_b < 255

    scene.remove(text_actor_1)


def test_text_list_returns_group():
    texts = ["Hello", "World", "FURY"]
    positions = [(0.0, 0.0, 0.0), (1.0, 0.0, 0.0), (2.0, 0.0, 0.0)]
    group = actor.text(text=texts, position=positions)
    assert isinstance(group, Group)
    assert len(group.children) == 3
    for child, pos in zip(group.children, positions, strict=True):
        npt.assert_array_equal(child.local.position, np.array(pos))


def test_text_list_shared_position():
    texts = ["Hello", "World"]
    group = actor.text(text=texts)
    assert isinstance(group, Group)
    assert len(group.children) == 2


def test_text_list_per_color():
    texts = ["Hello", "World"]
    colors = [(1.0, 0.0, 0.0), (0.0, 1.0, 0.0)]
    group = actor.text(text=texts, colors=colors)
    assert isinstance(group, Group)
    assert len(group.children) == 2


def test_text_list_invalid_items_raises():
    with pytest.raises(TypeError):
        actor.text(text=["Hello", 123])


def test_text_list_position_length_mismatch_raises():
    with pytest.raises(ValueError):
        actor.text(
            text=["Hello", "World", "FURY"],
            position=[(0.0, 0.0, 0.0), (1.0, 0.0, 0.0)],
        )


def test_text_list_colors_length_mismatch_raises():
    with pytest.raises(ValueError):
        actor.text(
            text=["Hello", "World", "FURY"],
            colors=[(1.0, 0.0, 0.0), (0.0, 1.0, 0.0)],
        )


def test_text_tuple_of_strings():
    texts = ("Hello", "World")
    group = actor.text(text=texts)
    assert isinstance(group, Group)
    assert len(group.children) == 2


def test_text_tuple_of_positions():
    texts = ["Hello", "World"]
    positions = ((0.0, 0.0, 0.0), (1.0, 0.0, 0.0))
    group = actor.text(text=texts, position=positions)
    assert isinstance(group, Group)
    assert len(group.children) == 2


def test_text_tuple_of_colors():
    texts = ["Hello", "World"]
    colors = ((1.0, 0.0, 0.0), (0.0, 1.0, 0.0))
    group = actor.text(text=texts, colors=colors)
    assert isinstance(group, Group)
    assert len(group.children) == 2


def test_image():
    scene = window.Scene()
    image = np.random.rand(100, 100)
    position = np.array([10, 10, 10])
    image_actor = actor.image(image=image, position=position)
    scene.add(image_actor)

    npt.assert_array_equal(image_actor.local.position, position)
    assert image_actor.visible

    scene.remove(image_actor)


def test_star():
    centers = np.array([[0, 0, 0]])
    colors = np.array([[1, 0, 0]])
    validate_actors(centers=centers, colors=colors, actor_type="star")


def test_ring_per_instance_geometry():
    """Test ring actor with per-instance inner_radius and outer_radius."""
    centers = np.array([[0, 0, 0], [2, 0, 0], [4, 0, 0]])
    colors = np.array([[1, 0, 0], [0, 1, 0], [0, 0, 1]])

    # Per-instance inner/outer radius arrays
    inner = np.array([0.2, 0.3, 0.4])
    outer = np.array([0.8, 1.0, 1.2])
    ring_actor = actor.ring(
        centers=centers, colors=colors, inner_radius=inner, outer_radius=outer
    )
    assert ring_actor.prim_count == 3

    # Verify geometry actually varies: compute per-instance vertex extents
    verts = ring_actor.geometry.positions.view
    n_verts_per = len(verts) // 3
    for i in range(3):
        chunk = verts[i * n_verts_per : (i + 1) * n_verts_per] - centers[i]
        dists = np.sqrt(chunk[:, 0] ** 2 + chunk[:, 1] ** 2)
        npt.assert_almost_equal(dists.max(), outer[i], decimal=2)

    # Scalar values (backward compat)
    ring_actor_scalar = actor.ring(
        centers=centers, colors=colors, inner_radius=0.5, outer_radius=1.0
    )
    assert ring_actor_scalar.prim_count == 3

    # Wrong-size array raises ValueError
    with pytest.raises(ValueError, match="inner_radius"):
        actor.ring(
            centers=centers,
            colors=colors,
            inner_radius=np.array([0.2, 0.3]),
        )

    with pytest.raises(ValueError, match="outer_radius"):
        actor.ring(
            centers=centers,
            colors=colors,
            outer_radius=np.array([0.8, 1.0]),
        )


def test_disk_per_instance_radii():
    """Test disk actor with per-instance radii."""
    centers = np.array([[0, 0, 0], [2, 0, 0], [4, 0, 0]])
    colors = np.array([[1, 0, 0], [0, 1, 0], [0, 0, 1]])

    # Per-instance radii
    radii = np.array([0.3, 0.5, 0.7])
    disk_actor = actor.disk(centers=centers, colors=colors, radii=radii)
    assert disk_actor.prim_count == 3

    # Verify geometry actually varies: check max distance from center per instance
    verts = disk_actor.geometry.positions.view
    n_verts_per = len(verts) // 3
    for i in range(3):
        chunk = verts[i * n_verts_per : (i + 1) * n_verts_per] - centers[i]
        dists = np.sqrt(chunk[:, 0] ** 2 + chunk[:, 1] ** 2)
        npt.assert_almost_equal(dists.max(), radii[i], decimal=2)

    # Scalar (backward compat)
    disk_actor_scalar = actor.disk(centers=centers, colors=colors, radii=0.5)
    assert disk_actor_scalar.prim_count == 3

    # Wrong-size array raises ValueError
    with pytest.raises(ValueError, match="radii"):
        actor.disk(
            centers=centers,
            colors=colors,
            radii=np.array([0.3, 0.5]),
        )


def test_line_projection():
    """Test line_projection function with default parameters."""
    lines = [
        np.array([[0, 0, 0], [1, 1, 1]]),
        np.array([[2, 2, 2], [3, 3, 3], [4, 4, 4]]),
    ]

    # Test basic functionality
    projection_actor = actor.line_projection(lines)
    assert projection_actor is not None
    assert projection_actor.num_lines == 2

    # Test with custom parameters
    projection_actor = actor.line_projection(
        lines,
        plane=(0, 0, 1, -1),
        colors=(0, 1, 0),
        thickness=2.0,
        outline_color=(1, 1, 0),
        outline_thickness=0.5,
        opacity=0.8,
    )
    assert projection_actor.num_lines == 2
    assert np.round(projection_actor.material.opacity, 1) == 0.8

    # Test with per-line colors
    colors = [(1, 0, 0), (0, 1, 0)]
    projection_actor = actor.line_projection(lines, colors=colors)
    assert projection_actor.num_lines == 2

    # Test with offsets
    offsets = [0, 2]
    projection_actor = actor.line_projection(lines, offsets=offsets)
    assert projection_actor.num_lines == 2
    npt.assert_array_equal(projection_actor.offsets, offsets)

    # Test plane as string 'XY'
    projection_actor = actor.line_projection(lines, plane="XY")
    npt.assert_array_equal(projection_actor.plane, [0, 0, -1, 0])

    # Test plane as string 'XZ'
    projection_actor = actor.line_projection(lines, plane="XZ")
    npt.assert_array_equal(projection_actor.plane, [0, -1, 0, 0])

    # Test plane as string 'YZ'
    projection_actor = actor.line_projection(lines, plane="YZ")
    npt.assert_array_equal(projection_actor.plane, [-1, 0, 0, 0])

    # Test invalid plane string
    import pytest

    with pytest.raises(
        ValueError,
        match=("Plane must be 'XY', 'XZ', 'YZ' or a tuple of 4 elements"),
    ):
        actor.line_projection(lines, plane="INVALID")


def test_line_projection_class():
    """Test LineProjection class initialization and properties."""
    from fury.actor.planar import LineProjection

    lines = [
        np.array([[0, 0, 0], [1, 1, 1]]),
        np.array([[2, 2, 2], [3, 3, 3]]),
    ]

    # Test basic initialization
    projection = LineProjection(lines)
    assert projection.num_lines == 2
    assert len(projection.lines) > 0
    npt.assert_array_equal(projection.plane, [0, 0, -1, 0])
    assert projection.lift == 0.0

    # Test with custom plane
    plane = (1, 0, 0, -2)
    projection = LineProjection(lines, plane=plane)
    npt.assert_array_equal(projection.plane, plane)
    assert projection.lift == 0.0

    # Test plane property setter
    new_plane = (0, 1, 0, 1)
    projection.plane = new_plane
    npt.assert_array_equal(projection.plane, new_plane)
    assert projection.lift == 0.0

    # Test plane setter with None (should default)
    projection.plane = None
    npt.assert_array_equal(projection.plane, [0, 0, -1, 0])
    assert projection.lift == 0.0

    # Test with custom colors
    colors = [(1, 0, 0), (0, 1, 0)]
    projection = LineProjection(lines, colors=colors)
    assert projection.geometry.colors.data.shape[0] == 2
    assert projection.lift == 0.0

    # Test with single color for all lines
    projection = LineProjection(lines, colors=(0, 0, 1))
    assert projection.geometry.colors.data.shape[0] == 2
    assert projection.lift == 0.0

    # Test with custom lengths and offsets
    lengths = [2, 2]
    offsets = [0, 2]
    projection = LineProjection(lines, lengths=lengths, offsets=offsets)
    npt.assert_array_equal(projection.lengths, lengths)
    npt.assert_array_equal(projection.offsets, offsets)
    assert projection.lift == 0.0

    # Test with custom lift value
    custom_lift = 0.5
    projection = LineProjection(lines, lift=custom_lift)
    assert projection.lift == custom_lift
    # Test lift property setter
    projection.lift = 0.8
    assert projection.lift == 0.8


def test_line_projection_validation():
    """Test LineProjection input validation and error handling."""
    from fury.actor.planar import LineProjection

    lines = [
        np.array([[0, 0, 0], [1, 1, 1]]),
        np.array([[2, 2, 2], [3, 3, 3]]),
    ]

    # Test invalid lengths
    with pytest.raises(ValueError, match="Lengths must have a length of 2"):
        LineProjection(lines, lengths=[2])

    # Test invalid offsets
    with pytest.raises(ValueError, match="Offsets must have a length of 2"):
        LineProjection(lines, offsets=[0])

    # Test invalid thickness type
    with pytest.raises(ValueError, match="Thickness must be a single float value"):
        LineProjection(lines, thickness="invalid")

    # Test invalid outline_thickness type
    with pytest.raises(
        ValueError, match="Outline thickness must be a single float value"
    ):
        LineProjection(lines, outline_thickness="invalid")

    # Test invalid outline_color
    with pytest.raises(ValueError, match="must have 3 or 4 channels"):
        LineProjection(lines, outline_color=(1, 0))

    with pytest.raises(ValueError, match="must have 3 or 4 channels"):
        LineProjection(lines, colors=(1, 0))

    # Test invalid plane in property setter
    projection = LineProjection(lines)
    with pytest.raises(ValueError, match="Plane must have a length of 4"):
        projection.plane = (1, 0, 0)

    # Test lift setter with None (should default)
    projection = LineProjection(lines)
    with pytest.raises(
        ValueError, match="Lift must be a single float value. Got None."
    ):
        projection.lift = None


def test_line_projection_edge_cases():
    """Test LineProjection with edge cases and boundary conditions."""
    from fury.actor.planar import LineProjection

    # Test with single line
    single_line = [np.array([[0, 0, 0], [1, 1, 1]])]
    projection = LineProjection(single_line)
    assert projection.num_lines == 1

    # Test with empty lines (single point lines)
    empty_lines = [np.array([[0, 0, 0]])]
    projection = LineProjection(empty_lines)
    assert projection.num_lines == 1

    # Test with zero thickness
    lines = [np.array([[0, 0, 0], [1, 1, 1]])]
    projection = LineProjection(lines, thickness=0.0)
    assert projection.material.size == 0.0

    # Test with zero outline thickness
    projection = LineProjection(lines, outline_thickness=0.0)
    assert projection.material.edge_width == 0.0

    # Test with maximum opacity
    projection = LineProjection(lines, opacity=1.0)
    assert projection.material.opacity == 1.0

    # Test with minimum opacity
    projection = LineProjection(lines, opacity=0.0)
    assert projection.material.opacity == 0.0

    # Test with None outline_color (should default to black)
    projection = LineProjection(lines, outline_color=None)
    # The material should handle this appropriately

    # Test with 4-component color (RGBA)
    projection = LineProjection(lines, colors=(1, 0, 0, 0.5))
    assert projection.geometry.colors.data.shape[1] >= 3

    # Test with 4-component outline color
    projection = LineProjection(lines, outline_color=(1, 1, 1, 0.5))


def test_line_projection_automatic_calculations():
    """Test automatic calculation of lengths and offsets."""
    from fury.actor.planar import LineProjection

    # Test automatic length calculation
    lines = [
        np.array([[0, 0, 0], [1, 1, 1], [2, 2, 2]]),  # 3 points
        np.array([[3, 3, 3], [4, 4, 4]]),  # 2 points
    ]
    projection = LineProjection(lines)
    expected_lengths = [3, 2]
    npt.assert_array_equal(projection.lengths, expected_lengths)

    # Test automatic offset calculation
    expected_offsets = [0, 3]  # Second line starts after first line
    npt.assert_array_equal(projection.offsets, expected_offsets)

    # Test with varying line lengths
    lines = [
        np.array([[0, 0, 0]]),  # 1 point
        np.array([[1, 1, 1], [2, 2, 2], [3, 3, 3], [4, 4, 4]]),  # 4 points
        np.array([[5, 5, 5], [6, 6, 6]]),  # 2 points
    ]
    projection = LineProjection(lines)
    expected_lengths = [1, 4, 2]
    expected_offsets = [0, 1, 5]
    npt.assert_array_equal(projection.lengths, expected_lengths)
    npt.assert_array_equal(projection.offsets, expected_offsets)


def test_line_projection_material_properties():
    """Test LineProjection material properties and configuration."""
    from fury.actor.planar import LineProjection

    lines = [np.array([[0, 0, 0], [1, 1, 1]])]

    # Test default material properties
    projection = LineProjection(lines)
    assert projection.material.size == 1.0  # default thickness
    assert (
        np.round(projection.material.edge_width, 1) == 0.2
    )  # default outline_thickness
    assert np.round(projection.material.opacity, 1) == 1.0  # default opacity

    # Test custom material properties
    projection = LineProjection(
        lines,
        thickness=5.0,
        outline_thickness=1.0,
        opacity=0.5,
    )
    assert projection.material.size == 5.0
    assert projection.material.edge_width == 1.0
    assert np.round(projection.material.opacity, 1) == 0.5


def test_disk_accepts_255_colors():
    """Disk actor accepts [0, 255] colors."""
    centers = np.array([[0, 0, 0]])
    a1 = actor.disk(centers=centers, colors=(255, 0, 0))
    a2 = actor.disk(centers=centers, colors=(1.0, 0.0, 0.0))
    np.testing.assert_array_almost_equal(
        a1.geometry.colors.view, a2.geometry.colors.view
    )


def test_point_accepts_255_colors():
    """Point actor accepts [0, 255] colors."""
    centers = np.array([[0, 0, 0]])
    a1 = actor.point(centers=centers, colors=(255, 0, 0))
    a2 = actor.point(centers=centers, colors=(1.0, 0.0, 0.0))
    np.testing.assert_array_almost_equal(
        a1.geometry.colors.view, a2.geometry.colors.view
    )


def test_marker_accepts_hex_colors():
    """Marker actor accepts hex color strings."""
    centers = np.array([[0, 0, 0]])
    a1 = actor.marker(centers=centers, colors="#FF0000")
    a2 = actor.marker(centers=centers, colors=(1.0, 0.0, 0.0))
    np.testing.assert_array_almost_equal(
        a1.geometry.colors.view, a2.geometry.colors.view
    )


PLANAR_PBR_ACTORS = ["square", "star", "disk", "triangle", "ring"]


@pytest.mark.parametrize("actor_name", PLANAR_PBR_ACTORS)
@pytest.mark.parametrize("mesh_material", ["standard", "physical"])
def test_planar_actors_support_pbr(actor_name, mesh_material):
    assert_supports_pbr(actor_name, mesh_material)


@pytest.mark.parametrize("actor_name", PLANAR_PBR_ACTORS)
def test_planar_actors_reject_pbr_params_on_phong(actor_name):
    assert_rejects_pbr_params_on_phong(actor_name)


RED_TO_BLUE = ((0.0, 2 / 3), (1.0, 1.0), (1.0, 1.0))


def _render_ui(ui_actor):
    """
    Render a UI actor offscreen and return its RGB snapshot.

    Parameters
    ----------
    ui_actor : Group or WorldObject
        Actor added to the UI scene of a 200x200 offscreen manager.

    Returns
    -------
    ndarray, shape (H, W, 3)
        Rendered RGB pixels.
    """
    show_m = window.ShowManager(size=(200, 200), window_type="offscreen")
    try:
        show_m.screens[0].scene.ui_scene.add(ui_actor)
        return render_snapshot(show_m)[..., :3]
    finally:
        show_m.close()


def _end_colors(name):
    """
    Return the first and last colors of a named colormap in [0, 255].

    Parameters
    ----------
    name : str
        Colormap name.

    Returns
    -------
    ndarray, shape (2, 3)
        RGB colors scaled to [0, 255].
    """
    return 255 * create_colormap(np.array([0.0, 1.0]), name=name, auto=False)


@pytest.mark.skipif(not have_matplotlib, reason="Requires MatplotLib")
def test_scalar_bar_horizontal_runs_from_low_to_high_color():
    bar = actor.scalar_bar(
        cmap="plasma", orientation="horizontal", length=100, thickness=10, num_ticks=2
    )
    pixels = _render_ui(bar)
    ratio = pixels.shape[0] / 200
    row = pixels.shape[0] - 1 - int(65 * ratio)
    left = pixels[row, int(60 * ratio) + 2]
    right = pixels[row, int(160 * ratio) - 3]
    low, high = _end_colors("plasma")
    npt.assert_allclose(left, low, atol=12)
    npt.assert_allclose(right, high, atol=12)


def test_scalar_bar_hsv_range_replaces_named_colormap():
    bar = actor.scalar_bar(hsv_range=RED_TO_BLUE, length=100, thickness=10, num_ticks=2)
    pixels = _render_ui(bar)
    ratio = pixels.shape[0] / 200
    row = pixels.shape[0] - 1 - int(65 * ratio)
    npt.assert_allclose(pixels[row, int(60 * ratio) + 2], [255, 0, 0], atol=12)
    npt.assert_allclose(pixels[row, int(160 * ratio) - 3], [0, 0, 255], atol=12)


def test_scalar_bar_default_colors_need_no_matplotlib():
    rgb = actor.scalar_bar(clim=(0.0, 1.0)).map_values(np.array([0.0, 1.0]))
    npt.assert_allclose(rgb, [[0, 0, 1], [1, 0, 0]], atol=1e-6)


def test_scalar_bar_map_values_uses_bar_colors_and_clips():
    bar = actor.scalar_bar(clim=(10.0, 20.0), hsv_range=RED_TO_BLUE)
    rgb = bar.map_values(np.array([0.0, 10.0, 20.0, 99.0]))
    npt.assert_allclose(rgb[:2], [[1, 0, 0], [1, 0, 0]], atol=1e-6)
    npt.assert_allclose(rgb[2:], [[0, 0, 1], [0, 0, 1]], atol=1e-6)
    npt.assert_allclose(bar.map_values(np.array([15.0]))[0], [0, 1, 0], atol=0.05)


def test_scalar_bar_vertical_runs_from_bottom_to_top():
    bar = actor.scalar_bar(
        hsv_range=RED_TO_BLUE,
        orientation="vertical",
        length=100,
        thickness=10,
        num_ticks=2,
        position=(20, 20),
    )
    pixels = _render_ui(bar)
    ratio = pixels.shape[0] / 200
    col = int(25 * ratio)
    bottom = pixels[pixels.shape[0] - 1 - int(20 * ratio) - 2, col]
    top = pixels[pixels.shape[0] - 1 - int(120 * ratio) + 3, col]
    npt.assert_allclose(bottom, [255, 0, 0], atol=12)
    npt.assert_allclose(top, [0, 0, 255], atol=12)


def test_scalar_bar_title_is_drawn_above_the_bar():
    kwargs = {
        "hsv_range": RED_TO_BLUE,
        "length": 100,
        "thickness": 10,
        "num_ticks": 2,
        "position": (20, 20),
    }
    ratio = _render_ui(actor.scalar_bar(**kwargs)).shape[0] / 200

    def above_bar(pixels):
        """
        Select the pixel rows above the bar and its title margin.

        Parameters
        ----------
        pixels : ndarray, shape (H, W, 3)
            Rendered RGB pixels.

        Returns
        -------
        ndarray
            Rows of ``pixels`` above the bar.
        """
        return pixels[: pixels.shape[0] - int(36 * ratio)]

    assert not above_bar(_render_ui(actor.scalar_bar(**kwargs))).any()
    assert above_bar(_render_ui(actor.scalar_bar(title="CCI", **kwargs))).any()


@pytest.mark.parametrize(
    "kwargs, match",
    [
        ({"orientation": "diagonal"}, "orientation"),
        ({"clim": (1.0, 1.0)}, "clim"),
        ({"clim": (2.0, 1.0)}, "clim"),
        ({"clim": (np.nan, 1.0)}, "clim"),
        ({"clim": (0.0, np.inf)}, "clim"),
        ({"num_ticks": 1}, "num_ticks"),
    ],
    ids=[
        "bad-orientation",
        "equal-clim",
        "reversed-clim",
        "nan-clim",
        "inf-clim",
        "one-tick",
    ],
)
def test_scalar_bar_rejects_invalid_arguments(kwargs, match):
    with pytest.raises(ValueError, match=match):
        actor.scalar_bar(**kwargs)


def test_scalar_bar_map_values_rejects_nan():
    bar = actor.scalar_bar(clim=(0.0, 1.0), hsv_range=RED_TO_BLUE)
    with pytest.raises(ValueError, match="NaN"):
        bar.map_values(np.array([0.5, np.nan]))
