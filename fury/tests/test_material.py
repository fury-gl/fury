import numpy as np
import pytest

from fury import actor, material, window
from fury.actor import create_mesh
from fury.data import read_viz_cubemap
from fury.deprecator import FuryDeprecationWarning
from fury.geometry import buffer_to_geometry
from fury.io import load_cube_map_texture
from fury.lib import (
    AmbientLight,
    DirectionalLight,
    ImageBasicMaterial,
    LineArrowMaterial,
    LineMaterial,
    LineSegmentMaterial,
    LineThinMaterial,
    LineThinSegmentMaterial,
    MeshPhysicalMaterial,
    MeshStandardMaterial,
    PointsGaussianBlobMaterial,
    PointsMarkerMaterial,
    PointsMaterial,
    TextMaterial,
    Texture,
    TextureMap,
)
from fury.material import (
    PBRMaterial,
    SphGlyphMaterial,
    StreamlineBakedMaterial,
    StreamlinesMaterial,
    StreamtubeBakedMaterial,
    VectorFieldArrowMaterial,
    VectorFieldLineMaterial,
    VectorFieldThinLineMaterial,
    create_mesh_material,
    create_vector_field_material,
)
from fury.primitive import prim_sphere


def test_create_mesh_material():
    color = (1, 0, 0)
    mat = material.create_mesh_material(
        material="phong", color=color, opacity=0.5, mode="auto"
    )
    assert isinstance(mat, material.MeshPhongMaterial)
    assert mat.color == color + (0.5,)
    assert mat.color_mode == "auto"
    assert mat.alpha_mode == "blend"
    assert mat.depth_write is True

    color = (1, 0, 0, 0.5)
    mat = material.create_mesh_material(
        material="phong", color=color, opacity=0.5, mode="auto", flat_shading=False
    )
    assert isinstance(mat, material.MeshPhongMaterial)
    assert mat.color == (1, 0, 0, 0.25)
    assert mat.color_mode == "auto"
    assert mat.flat_shading is False

    color = (1, 0, 0)
    mat = material.create_mesh_material(
        material="phong", color=color, opacity=0.5, mode="vertex"
    )
    assert isinstance(mat, material.MeshPhongMaterial)
    assert mat.color == (1, 1, 1)
    assert mat.color_mode == "vertex"

    color = (1, 0, 0)
    mat = material.create_mesh_material(
        material="basic",
        color=color,
        mode="vertex",
        enable_picking=False,
        flat_shading=True,
    )
    assert isinstance(mat, material.MeshBasicMaterial)
    assert mat.color == (1, 1, 1)
    assert mat.color_mode == "vertex"
    assert mat.flat_shading is True

    verts, faces = prim_sphere()

    geo = buffer_to_geometry(
        indices=faces.astype("int32"),
        positions=verts.astype("float32"),
        texcoords=verts.astype("float32"),
        colors=np.ones_like(verts).astype("float32"),
    )

    mat = create_mesh_material(
        material="phong", enable_picking=False, flat_shading=False
    )

    obj = create_mesh(geometry=geo, material=mat)

    scene = window.Scene()

    scene.add(obj)


def test_create_material_custom_alpha_depth():
    mat = material.create_mesh_material(alpha_mode="weighted_blend", depth_write=False)
    assert mat.alpha_mode == "weighted_blend"
    assert mat.depth_write is False

    mat = material.create_line_material(alpha_mode="weighted_blend", depth_write=False)
    assert mat.alpha_mode == "weighted_blend"
    assert mat.depth_write is False

    mat = material.create_points_material(
        alpha_mode="weighted_blend", depth_write=False
    )
    assert mat.alpha_mode == "weighted_blend"
    assert mat.depth_write is False

    mat = material.create_text_material(alpha_mode="weighted_blend", depth_write=False)
    assert mat.alpha_mode == "weighted_blend"
    assert mat.depth_write is False

    mat = material.create_image_material(alpha_mode="weighted_blend", depth_write=False)
    assert mat.alpha_mode == "weighted_blend"
    assert mat.depth_write is False


def test_create_point_material():
    color = (1, 0, 0)
    mat = material.create_points_material(material="basic", color=color, mode="auto")
    assert isinstance(mat, PointsMaterial)
    assert mat.color == color
    assert mat.color_mode == "auto"
    assert mat.alpha_mode == "blend"
    assert mat.depth_write is True

    color = (1, 0, 0)
    mat = material.create_points_material(
        material="gaussian", color=color, opacity=0.5, mode="auto"
    )
    assert isinstance(mat, PointsGaussianBlobMaterial)
    assert mat.color == color
    assert mat.color_mode == "auto"
    assert np.round(mat.opacity, 1) == 0.5

    color = (1, 0, 0)
    mat = material.create_points_material(
        material="marker", color=color, opacity=0.5, mode="auto"
    )
    assert isinstance(mat, PointsMarkerMaterial)
    assert mat.color == color
    assert mat.color_mode == "auto"

    color = (1, 0, 0, 0.5)
    mat = material.create_points_material(
        material="basic", color=color, opacity=0.5, mode="auto"
    )
    assert isinstance(mat, PointsMaterial)
    assert mat.color == (1, 0, 0, 0.5)
    assert mat.color_mode == "auto"

    color = (1, 0, 0)
    mat = material.create_points_material(
        material="basic", color=color, opacity=0.5, mode="vertex"
    )
    assert isinstance(mat, PointsMaterial)
    assert mat.color == (1, 1, 1)
    assert mat.color_mode == "vertex"


def test_create_text_material():
    color = (1, 0, 0)
    mat = material.create_text_material(color=color, opacity=0.5)
    assert isinstance(mat, TextMaterial)
    assert mat.color == color + (0.5,)
    assert mat.outline_color == (0, 0, 0)
    assert mat.outline_thickness == 0.0
    assert mat.weight_offset == 1.0
    assert mat.aa is True
    assert mat.alpha_mode == "blend"
    assert mat.depth_write is True

    color = (1, 0, 0, 0.5)
    mat = material.create_text_material(color=color, opacity=0.5)
    assert isinstance(mat, TextMaterial)
    assert mat.color == (1, 0, 0, 0.25)
    assert mat.outline_color == (0, 0, 0)
    assert mat.outline_thickness == 0.0
    assert mat.weight_offset == 1.0
    assert mat.aa is True


def test_create_line_material():
    color = (1, 0, 0)
    mat = material.create_line_material(
        material="basic", color=color, opacity=0.5, mode="auto"
    )
    assert isinstance(mat, LineMaterial)
    assert mat.color == color + (0.5,)
    assert mat.color_mode == "auto"
    assert mat.alpha_mode == "blend"
    assert mat.depth_write is True

    color = (1, 0, 0)
    mat = material.create_line_material(
        material="arrow", color=color, opacity=0.5, mode="auto"
    )
    assert isinstance(mat, LineArrowMaterial)
    assert mat.color == color + (0.5,)
    assert mat.color_mode == "auto"

    color = (1, 0, 0)
    mat = material.create_line_material(
        material="thin", color=color, opacity=0.5, mode="auto"
    )
    assert isinstance(mat, LineThinMaterial)
    assert mat.color == color + (0.5,)
    assert mat.color_mode == "auto"

    color = (1, 0, 0)
    mat = material.create_line_material(
        material="thin_segment", color=color, opacity=0.5, mode="auto"
    )
    assert isinstance(mat, LineThinSegmentMaterial)
    assert mat.color == color + (0.5,)
    assert mat.color_mode == "auto"

    color = (1, 0, 0)
    mat = material.create_line_material(
        material="segment", color=color, opacity=0.5, mode="auto"
    )
    assert isinstance(mat, LineSegmentMaterial)
    assert mat.color == color + (0.5,)
    assert mat.color_mode == "auto"


def test_create_image_material():
    mat = material.create_image_material()
    assert isinstance(mat, ImageBasicMaterial)
    assert mat.clim == (0.0, 1.0)
    assert mat.map is None
    assert mat.gamma == 1.0
    assert mat.interpolation == "nearest"
    assert mat.alpha_mode == "blend"
    assert mat.depth_write is True

    texture = Texture(np.random.rand(256, 256).astype(np.float32), dim=2)
    mat = material.create_image_material(
        map=TextureMap(texture), gamma=0.5, clim=(0.2, 0.8), interpolation="linear"
    )
    assert isinstance(mat, ImageBasicMaterial)
    assert isinstance(mat.map, TextureMap)
    assert mat.gamma == 0.5
    assert mat.interpolation == "linear"
    assert np.allclose(mat.clim, (0.2, 0.8))


def test_VectorFieldThinLineMaterial_initialization():
    """
    Test VectorFieldThinLineMaterial initialization with valid
    cross_section.
    """
    cross_section = [1, 2, 3]
    material = VectorFieldThinLineMaterial(cross_section)
    assert np.array_equal(material.cross_section, cross_section)
    assert material.color_mode == "vertex"


def test_VectorFieldThinLineMaterial_cross_section_property():
    """
    Test VectorFieldThinLineMaterial cross_section property getter and
    setter.
    """
    cross_section = [1, 2, 3]
    material = VectorFieldThinLineMaterial(cross_section)

    # Test getter
    assert np.array_equal(material.cross_section, cross_section)

    # Test setter with valid input
    new_cross_section = [4, 5, 6]
    material.cross_section = new_cross_section
    assert np.array_equal(material.cross_section, new_cross_section)

    # Test setter with numpy array
    np_cross_section = np.array([7, 8, 9], dtype=np.int32)
    material.cross_section = np_cross_section
    assert np.array_equal(material.cross_section, np_cross_section)


def test_VectorFieldThinLineMaterial_invalid_cross_section():
    """Test VectorFieldThinLineMaterial with invalid cross_section inputs."""
    material = VectorFieldThinLineMaterial([0, 0, 0])

    # Test wrong length
    with pytest.raises(
        ValueError, match="cross_section must have exactly 3 dimensions"
    ):
        material.cross_section = [1, 2]

    # Test invalid types
    with pytest.raises(ValueError):
        material.cross_section = "invalid"


def test_VectorFieldThinLineMaterial_uniform_buffer_update():
    """Test VectorFieldThinLineMaterial updates uniform buffer correctly."""
    cross_section = [1, 2, 3]
    material = VectorFieldThinLineMaterial(cross_section)

    # Check uniform buffer contains correct data
    uniform_data = material.uniform_buffer.data["cross_section"]
    assert np.array_equal(uniform_data[:3], cross_section)
    assert uniform_data[3] == 0  # padding value

    # Update and verify
    new_cross_section = [4, 5, 6]
    material.cross_section = new_cross_section
    updated_data = material.uniform_buffer.data["cross_section"]
    assert np.array_equal(updated_data[:3], new_cross_section)


def test_VectorFieldLineMaterial_inheritance():
    """
    Test VectorFieldLineMaterial inherits properly from
    VectorFieldThinLineMaterial.
    """
    cross_section = [1, 2, 3]
    material = VectorFieldLineMaterial(cross_section)

    # Verify inheritance
    assert isinstance(material, VectorFieldThinLineMaterial)
    assert np.array_equal(material.cross_section, cross_section)
    assert material.color_mode == "vertex"


def test_VectorFieldArrowMaterial_inheritance():
    """
    Test VectorFieldArrowMaterial inherits properly from
    VectorFieldThinLineMaterial.
    """
    cross_section = [1, 2, 3]
    material = VectorFieldArrowMaterial(cross_section)

    # Verify inheritance
    assert isinstance(material, VectorFieldThinLineMaterial)
    assert np.array_equal(material.cross_section, cross_section)
    assert material.color_mode == "vertex"


def test_VectorFieldThinLineMaterial_with_numpy_inputs():
    """Test VectorFieldThinLineMaterial works with numpy array inputs."""
    # Test initialization with numpy array
    np_cross_section = np.array([1, 2, 3], dtype=np.int32)
    material = VectorFieldThinLineMaterial(np_cross_section)
    assert np.array_equal(material.cross_section, np_cross_section)

    # Test setting with numpy array
    new_np_cross_section = np.array([4, 5, 6], dtype=np.int64)
    material.cross_section = new_np_cross_section
    assert np.array_equal(material.cross_section, new_np_cross_section)


def test_VectorFieldThinLineMaterial_edge_cases():
    """Test VectorFieldThinLineMaterial with edge case inputs."""
    # Test with zeros
    material = VectorFieldThinLineMaterial([0, 0, 0])
    assert np.array_equal(material.cross_section, [0, 0, 0])

    # Test with negative values
    material.cross_section = [-1, -2, -3]
    assert np.array_equal(material.cross_section, [-1, -2, -3])

    # Test with large values
    large_values = [999999, 999999, 999999]
    material.cross_section = large_values
    assert np.array_equal(material.cross_section, large_values)


def test_create_vector_field_material_thin_line():
    """Test creating a thin line material with default parameters."""
    cross_section = [1, 2, 3]
    material = create_vector_field_material(cross_section, material="thin_line")

    assert isinstance(material, VectorFieldThinLineMaterial)
    assert material.pick_write is True
    assert material.opacity == 1.0
    assert material.thickness == 1.0
    assert material.thickness_space == "screen"
    assert material.aa is True
    assert material.alpha_mode == "blend"
    assert material.depth_write is True
    assert np.array_equal(material.cross_section, cross_section)


def test_create_vector_field_material_line():
    """Test creating a line material with custom parameters."""
    cross_section = [4, 5, 6]
    material = create_vector_field_material(
        cross_section,
        material="line",
        enable_picking=False,
        opacity=0.5,
        thickness=2.0,
        thickness_space="world",
        anti_aliasing=False,
    )

    assert isinstance(material, VectorFieldLineMaterial)
    assert material.pick_write is False
    assert material.opacity == 0.5
    assert material.thickness == 2.0
    assert material.thickness_space == "world"
    assert material.aa is False
    assert material.alpha_mode == "blend"
    assert material.depth_write is True
    assert np.array_equal(material.cross_section, cross_section)


def test_create_vector_field_material_arrow():
    """Test creating an arrow material with custom parameters."""
    cross_section = [7, 8, 9]
    material = create_vector_field_material(
        cross_section,
        material="arrow",
        opacity=0.8,
        thickness=1.5,
    )

    assert isinstance(material, VectorFieldArrowMaterial)
    assert material.pick_write is True  # default
    assert np.allclose(material.opacity, 0.8, rtol=1e-2)
    assert material.thickness == 1.5
    assert material.thickness_space == "screen"  # default
    assert material.aa is True  # default
    assert material.alpha_mode == "blend"
    assert material.depth_write is True
    assert np.array_equal(material.cross_section, cross_section)


def test_visibility_none():
    """Test setting visibility to None."""
    cross_section = [7, 8, 9]
    material = create_vector_field_material(
        cross_section,
        material="arrow",
        opacity=0.8,
        thickness=1.5,
    )

    material.visibility = None
    assert material.visibility is None  # Default behavior
    assert np.array_equal(
        material.uniform_buffer.data["visibility"],
        np.array([-1, -1, -1, 0], dtype=np.int32),  # As per implementation
    )

    material = create_vector_field_material(
        cross_section,
        visibility=(True, False, True),
        material="arrow",
        opacity=0.8,
        thickness=1.5,
    )

    assert material.visibility == [True, False, True]  # Default behavior
    assert np.array_equal(
        material.uniform_buffer.data["visibility"],
        np.array([1, 0, 1, 0], dtype=np.int32),  # As per implementation
    )


def test_create_vector_field_material_invalid_type():
    """Test creating a material with invalid type raises error."""
    cross_section = [1, 1, 1]
    with pytest.raises(ValueError, match="Unsupported material type: invalid"):
        create_vector_field_material(cross_section, material="invalid")


def test_create_vector_field_material_edge_cases():
    """Test edge cases for material creation."""
    # Test with zero opacity
    material = create_vector_field_material([1, 1, 1], opacity=0.0)
    assert material.opacity == 0.0

    # Test with zero thickness
    material = create_vector_field_material([1, 1, 1], thickness=0.0)
    assert material.thickness == 0.0

    # Test with negative thickness (should not work)
    material = create_vector_field_material([1, 1, 1], thickness=-1.0)
    assert material.thickness == 0.0


def test_create_vector_field_material_thickness_spaces():
    """Test different thickness space options."""
    for space in ["screen", "world", "model"]:
        material = create_vector_field_material(
            [1, 1, 1],
            thickness_space=space,
        )
        assert material.thickness_space == space


def test_create_vector_field_material_anti_aliasing():
    """Test anti-aliasing parameter."""
    material = create_vector_field_material([1, 1, 1], anti_aliasing=False)
    assert material.aa is False

    material = create_vector_field_material([1, 1, 1], anti_aliasing=True)
    assert material.aa is True


def test_create_vector_field_material_picking():
    """Test enable_picking parameter."""
    material = create_vector_field_material([1, 1, 1], enable_picking=False)
    assert material.pick_write is False

    material = create_vector_field_material([1, 1, 1], enable_picking=True)
    assert material.pick_write is True


def test_SphGlyphMaterial_initialization_defaults():
    """SphGlyphMaterial: Test initialization with default parameters."""
    material = SphGlyphMaterial()

    assert material.n_coeffs == -1
    assert material.scale == 1
    assert material.shininess == 30
    assert material.emissive == "#000"
    assert material.specular == "#494949"


def test_SphGlyphMaterial_n_coeffs_property():
    """SphGlyphMaterial: Test n_coeffs property validation and updates."""
    material = SphGlyphMaterial()

    # Test valid integer values
    for value in [1, 4, 9, 16, 25, 36]:
        material.n_coeffs = value
        assert material.n_coeffs == value

    # Test invalid values
    with pytest.raises(ValueError):
        material.n_coeffs = "4"  # Not integer
    with pytest.raises(ValueError):
        material.n_coeffs = 4.5  # Float


def test_SphGlyphMaterial_scale_property():
    """SphGlyphMaterial: Test scale property validation and updates."""
    material = SphGlyphMaterial()

    # Test valid numbers
    for value in [1, 1.5, 2.0, 3.5, 10]:
        material.scale = value
        assert material.scale == value

    # Test invalid values
    with pytest.raises(ValueError):
        material.scale = "2"  # String
    with pytest.raises(ValueError):
        material.scale = None  # None


def test_SphGlyphMaterial_custom_initialization():
    """SphGlyphMaterial: Test initialization with custom parameters."""
    material = SphGlyphMaterial(
        n_coeffs=36,
        scale=3.5,
        shininess=50,
        emissive="#111",
        specular="#888",
        flat_shading=True,
    )

    assert material.n_coeffs == 36
    assert material.scale == 3.5
    assert material.shininess == 50
    assert material.emissive == "#111"
    assert material.specular == "#888"
    assert material.flat_shading is True


def test_SphGlyphMaterial_uniform_type():
    """SphGlyphMaterial: Test uniform_type contains expected fields."""
    assert "n_coeffs" in SphGlyphMaterial.uniform_type
    assert "scale" in SphGlyphMaterial.uniform_type
    assert SphGlyphMaterial.uniform_type["n_coeffs"] == "i4"
    assert SphGlyphMaterial.uniform_type["scale"] == "f4"

    # Check inheritance from MeshPhongMaterial
    assert "shininess" in SphGlyphMaterial.uniform_type
    assert "emissive_color" in SphGlyphMaterial.uniform_type


def test_StreamlinesMaterial_initialization_defaults():
    """StreamlinesMaterial: Test initialization with default parameters."""
    material = StreamlinesMaterial()

    assert material.outline_thickness == 0.0
    assert np.array_equal(material.outline_color, (0, 0, 0))
    assert material.roi_enabled is False
    assert material.roi_dim == (0, 0, 0)


def test_StreamlinesMaterial_custom_initialization():
    """StreamlinesMaterial: Test initialization with custom parameters."""
    outline_thickness = 2.5
    outline_color = (1.0, 0.5, 0.2)

    material = StreamlinesMaterial(
        outline_thickness=outline_thickness,
        outline_color=outline_color,
        thickness=3.0,
        opacity=0.7,
        color=(0.8, 0.2, 0.4),
    )

    assert material.outline_thickness == outline_thickness
    # The outline_color getter returns RGB part only, so we compare with RGB tuple
    assert np.allclose(material.outline_color, outline_color)
    assert material.thickness == 3.0
    assert round(material.opacity, 2) == 0.7
    assert material.roi_enabled is False
    assert material.roi_dim == (0, 0, 0)


def test_StreamlinesMaterial_inheritance():
    """
    StreamlinesMaterial: Test that it properly inherits from
    LineMaterial.
    """
    material = StreamlinesMaterial()

    # Test that it inherits LineMaterial properties
    assert hasattr(material, "thickness")
    assert hasattr(material, "color")
    assert hasattr(material, "opacity")

    # Test that parent class methods work
    material.thickness = 4.0
    assert material.thickness == 4.0

    material.opacity = 0.5
    assert material.opacity == 0.5


def test_StreamlinesMaterial_with_kwargs():
    """StreamlinesMaterial: Test initialization with additional kwargs."""
    material = StreamlinesMaterial(
        outline_thickness=1.5,
        outline_color=(0.5, 0.5, 0.5),
        # LineMaterial kwargs
        thickness=2.0,
        color=(1.0, 0.0, 0.0),
        opacity=0.8,
        thickness_space="world",
        aa=False,
    )

    # Test StreamlinesMaterial specific properties
    assert material.outline_thickness == 1.5
    assert np.allclose(material.outline_color, (0.5, 0.5, 0.5))

    # Test inherited properties
    assert material.thickness == 2.0
    assert round(material.opacity, 1) == 0.8
    assert material.roi_enabled is False


def test_StreamlinesMaterial_outline_thickness_property():
    """
    StreamlinesMaterial: Test outline_thickness property getter and
    setter.
    """
    material = StreamlinesMaterial()

    # Test default value
    assert material.outline_thickness == 0.0

    # Test setter with valid values
    for thickness in [0.5, 1.0, 2.5, 5.0]:
        material.outline_thickness = thickness
        assert material.outline_thickness == thickness

    # Test setter with zero
    material.outline_thickness = 0.0
    assert material.outline_thickness == 0.0

    # Test setter with integer (should convert to float)
    material.outline_thickness = 3
    assert material.outline_thickness == 3.0
    assert isinstance(material.outline_thickness, float)


def test_StreamlinesMaterial_outline_color_property():
    """StreamlinesMaterial: Test outline_color property getter and setter."""
    material = StreamlinesMaterial()

    # Test default value (getter returns RGB part only)
    expected_default_rgb = (0, 0, 0)
    assert np.allclose(material.outline_color, expected_default_rgb)

    # Test setter with RGB tuple
    rgb_color = (1.0, 0.5, 0.2)
    material.outline_color = rgb_color
    # Getter returns RGB part only
    assert np.allclose(material.outline_color, rgb_color)

    # Test setter with RGBA tuple
    rgba_color = (0.8, 0.3, 0.7, 0.9)
    material.outline_color = rgba_color
    # Getter returns RGB part only
    expected_rgb = rgba_color[:3]
    assert np.allclose(material.outline_color, expected_rgb)

    # Test setter with list
    list_color = [0.2, 0.8, 0.4]
    material.outline_color = list_color
    assert np.allclose(material.outline_color, list_color)

    # Test setter with numpy array
    np_color = np.array([0.6, 0.1, 0.9])
    material.outline_color = np_color
    assert np.allclose(material.outline_color, np_color)


def test_StreamlinesMaterial_roi_mask_properties():
    """StreamlinesMaterial: ROI mask flags and dimensions can be set."""
    material = StreamlinesMaterial()
    assert material.roi_enabled is False
    assert material.roi_dim == (0, 0, 0)

    material.roi_dim = (16, 24, 32)
    assert material.roi_dim == (16, 24, 32)

    material.roi_enabled = True
    assert material.roi_enabled is True

    with pytest.raises(ValueError):
        material.roi_dim = (1, 2)


def test_StreamlinesMaterial_uniform_type():
    """StreamlinesMaterial: Test uniform_type contains expected fields."""
    assert "outline_thickness" in StreamlinesMaterial.uniform_type
    assert "outline_color" in StreamlinesMaterial.uniform_type
    assert StreamlinesMaterial.uniform_type["outline_thickness"] == "f4"
    assert StreamlinesMaterial.uniform_type["outline_color"] == "4xf4"
    assert "roi_enabled" in StreamlinesMaterial.uniform_type
    assert StreamlinesMaterial.uniform_type["roi_enabled"] == "i4"
    assert "roi_dim" in StreamlinesMaterial.uniform_type
    assert StreamlinesMaterial.uniform_type["roi_dim"] == "4xi4"
    assert "roi_min" not in StreamlinesMaterial.uniform_type
    assert "roi_max" not in StreamlinesMaterial.uniform_type
    assert "roi_spacing" not in StreamlinesMaterial.uniform_type
    assert "roi_origin" not in StreamlinesMaterial.uniform_type

    # Check inheritance from LineMaterial
    assert "thickness" in StreamlinesMaterial.uniform_type
    assert "color" in StreamlinesMaterial.uniform_type
    assert "opacity" in StreamlinesMaterial.uniform_type


def test_StreamlinesMaterial_edge_cases():
    """StreamlinesMaterial: Test edge cases and boundary conditions."""
    material = StreamlinesMaterial()

    # Test negative outline_thickness (should still work as it's just a float)
    material.outline_thickness = -1.0
    assert material.outline_thickness == -1.0

    # Test very large outline_thickness
    material.outline_thickness = 1000.0
    assert material.outline_thickness == 1000.0

    # Test outline_color with values outside [0,1] range
    material.outline_color = (1.5, -0.5, 2.0)
    expected_rgb = (1.5, -0.5, 2.0)
    assert np.allclose(material.outline_color, expected_rgb)


def test_StreamlineBakedMaterial_defaults_and_properties():
    """StreamlineBakedMaterial defaults and property wiring."""
    mat = StreamlineBakedMaterial()
    assert isinstance(mat, StreamlinesMaterial)
    assert mat.auto_detach is True
    assert mat.roi_enabled is False
    assert mat.roi_dim == (0, 0, 0)

    mat.auto_detach = False
    assert mat.auto_detach is False


def test_StreamtubeBakedMaterial_defaults():
    """
    StreamtubeBakedMaterial: Test default initialization populates
    uniforms.
    """
    mat = StreamtubeBakedMaterial()

    assert isinstance(mat, material.MeshPhongMaterial)
    assert mat.radius == pytest.approx(0.2)
    assert mat.segments == 8
    assert mat.end_caps is True
    assert mat.line_count == 0
    assert mat.uniform_buffer.data["tube_radius"] == pytest.approx(0.2)
    assert mat.uniform_buffer.data["tube_segments"] == 8
    assert mat.uniform_buffer.data["tube_end_caps"] == 1
    assert mat.uniform_buffer.data["line_count"] == 0


def test_StreamtubeBakedMaterial_parameter_updates():
    """StreamtubeBakedMaterial: Test property setters update uniforms."""
    mat = StreamtubeBakedMaterial(radius=0.4, segments=12, end_caps=False)

    assert mat.radius == pytest.approx(0.4)
    assert mat.uniform_buffer.data["tube_radius"] == pytest.approx(0.4)

    mat.radius = 0.75
    assert mat.radius == pytest.approx(0.75)
    assert mat.uniform_buffer.data["tube_radius"] == pytest.approx(0.75)

    assert mat.segments == 12
    mat.segments = 24
    assert mat.segments == 24
    assert mat.uniform_buffer.data["tube_segments"] == 24

    assert mat.end_caps is False
    mat.end_caps = True
    assert mat.end_caps is True
    assert mat.uniform_buffer.data["tube_end_caps"] == 1

    mat.line_count = 42
    assert mat.line_count == 42
    assert mat.uniform_buffer.data["line_count"] == 42


def test_StreamtubeBakedMaterial_uniform_type():
    """StreamtubeBakedMaterial: Uniform layout extends MeshPhongMaterial."""
    uniform_type = StreamtubeBakedMaterial.uniform_type

    assert uniform_type["tube_radius"] == "f4"
    assert uniform_type["tube_segments"] == "u4"
    assert uniform_type["tube_end_caps"] == "i4"
    assert uniform_type["line_count"] == "u4"
    assert "color" in uniform_type
    assert "shininess" in uniform_type


def test_StreamtubeBakedMaterial_setup_compute_shader():
    """StreamtubeBakedMaterial: Compute shader config stores parameters."""
    mat = StreamtubeBakedMaterial(radius=0.3, segments=6, end_caps=True)

    mat._setup_compute_shader(line_count=5, max_line_length=18, tube_segments=20)

    assert mat.line_count == 5
    assert mat.segments == 20
    assert mat._max_line_length == 18


def test_create_mesh_material_standard():
    mat = create_mesh_material(material="standard")
    assert isinstance(mat, MeshStandardMaterial)
    assert mat.metalness == 0.0
    assert mat.roughness == pytest.approx(material.DEFAULT_PBR_ROUGHNESS)

    mat = create_mesh_material(
        material="standard",
        color=(1, 0, 0),
        mode="auto",
        opacity=0.5,
        metalness=1.0,
        roughness=0.25,
        emissive_intensity=2.0,
    )
    assert isinstance(mat, MeshStandardMaterial)
    assert mat.color == (1, 0, 0, 0.5)
    assert mat.metalness == pytest.approx(1.0)
    assert mat.roughness == pytest.approx(0.25)
    assert mat.emissive_intensity == pytest.approx(2.0)


def test_create_mesh_material_physical():
    mat = create_mesh_material(
        material="physical",
        metalness=1.0,
        roughness=0.2,
        clearcoat=1.0,
        clearcoat_roughness=0.1,
        ior=1.6,
    )
    assert isinstance(mat, MeshPhysicalMaterial)
    assert mat.metalness == pytest.approx(1.0)
    assert mat.roughness == pytest.approx(0.2)
    assert mat.clearcoat == pytest.approx(1.0)
    assert mat.clearcoat_roughness == pytest.approx(0.1)
    assert mat.ior == pytest.approx(1.6)


@pytest.mark.parametrize("mesh_material", ["phong", "basic"])
def test_create_mesh_material_pbr_props_rejected(mesh_material):
    with pytest.raises(ValueError, match="not supported by material"):
        create_mesh_material(material=mesh_material, metalness=1.0)


def test_create_mesh_material_standard_rejects_physical_props():
    with pytest.raises(ValueError, match="Use material='physical'"):
        create_mesh_material(material="standard", clearcoat=1.0)


def test_create_mesh_accepts_pbr_material():
    verts, faces = prim_sphere()
    geo = buffer_to_geometry(
        indices=faces.astype("int32"),
        positions=verts.astype("float32"),
        colors=np.ones_like(verts).astype("float32"),
    )
    for mesh_material in ("standard", "physical"):
        obj = create_mesh(
            geometry=geo, material=create_mesh_material(material=mesh_material)
        )
        scene = window.Scene()
        scene.add(obj)


def test_create_mesh_material_pbr_roughness_default():
    # pygfx defaults roughness to 1.0, at which a metal renders as a flat disc.
    for mesh_material in ("standard", "physical"):
        mat = create_mesh_material(material=mesh_material)
        assert mat.roughness == pytest.approx(material.DEFAULT_PBR_ROUGHNESS)

    mat = create_mesh_material(material="standard", roughness=0.9)
    assert mat.roughness == pytest.approx(0.9)


def test_scene_skybox_supplies_env_map():
    cube_map = load_cube_map_texture(read_viz_cubemap("skybox"))
    scene = window.Scene(skybox=cube_map)

    mat = create_mesh_material(material="standard", metalness=1.0)
    assert mat.env_map is None

    verts, faces = prim_sphere()
    geo = buffer_to_geometry(
        indices=faces.astype("int32"),
        positions=verts.astype("float32"),
        colors=np.ones_like(verts).astype("float32"),
    )
    obj = create_mesh(geometry=geo, material=mat)
    scene.add(obj)
    assert mat.env_map is not None
    assert mat.env_map.texture is cube_map


def test_scene_without_skybox_leaves_env_map_unset():
    mat = create_mesh_material(material="standard")
    verts, faces = prim_sphere()
    geo = buffer_to_geometry(
        indices=faces.astype("int32"),
        positions=verts.astype("float32"),
        colors=np.ones_like(verts).astype("float32"),
    )
    window.Scene().add(create_mesh(geometry=geo, material=mat))
    assert mat.env_map is None


def test_scene_preserves_explicit_env_map():
    scene_map = load_cube_map_texture(read_viz_cubemap("skybox"))
    own_map = load_cube_map_texture(read_viz_cubemap("skybox"))

    mat = create_mesh_material(material="standard", env_map=own_map)
    verts, faces = prim_sphere()
    geo = buffer_to_geometry(
        indices=faces.astype("int32"),
        positions=verts.astype("float32"),
        colors=np.ones_like(verts).astype("float32"),
    )
    scene = window.Scene(skybox=scene_map)
    scene.add(create_mesh(geometry=geo, material=mat))
    assert mat.env_map.texture is own_map

    # A color background clears only the env maps the scene assigned itself.
    scene.background = (0, 0, 0, 1)
    assert mat.env_map.texture is own_map


def test_set_skybox_applies_env_map_retroactively():
    cube_map = load_cube_map_texture(read_viz_cubemap("skybox"))
    mat = create_mesh_material(material="standard")
    verts, faces = prim_sphere()
    geo = buffer_to_geometry(
        indices=faces.astype("int32"),
        positions=verts.astype("float32"),
        colors=np.ones_like(verts).astype("float32"),
    )
    scene = window.Scene()
    scene.add(create_mesh(geometry=geo, material=mat))
    assert mat.env_map is None

    scene.set_skybox(cube_map)
    assert mat.env_map.texture is cube_map

    scene.background = (0, 0, 0, 1)
    assert mat.env_map is None


def test_physical_material_is_a_standard_material():
    # create_mesh only whitelists MeshStandardMaterial; physical has to pass
    # that guard by inheritance.
    assert issubclass(MeshPhysicalMaterial, MeshStandardMaterial)


@pytest.mark.parametrize("mesh_material", ["standard", "physical"])
def test_pbr_materials_accept_shared_properties(mesh_material):
    texture = TextureMap(Texture(np.random.rand(8, 8).astype(np.float32), dim=2))
    mat = create_mesh_material(
        material=mesh_material,
        metalness=0.7,
        roughness=0.3,
        emissive=(0.1, 0.2, 0.3),
        emissive_intensity=1.5,
        env_map_intensity=0.8,
        metalness_map=texture,
        roughness_map=texture,
        emissive_map=texture,
        normal_map=texture,
        normal_scale=(0.5, 0.5),
    )
    assert mat.metalness == pytest.approx(0.7)
    assert mat.roughness == pytest.approx(0.3)
    assert mat.emissive_intensity == pytest.approx(1.5)
    assert mat.env_map_intensity == pytest.approx(0.8)
    assert tuple(mat.normal_scale) == pytest.approx((0.5, 0.5))
    for slot in ("metalness_map", "roughness_map", "emissive_map", "normal_map"):
        assert getattr(mat, slot) is texture


@pytest.mark.parametrize(
    "param, value",
    [
        ("ior", 1.6),
        ("clearcoat", 1.0),
        ("clearcoat_roughness", 0.1),
        ("sheen", 0.8),
        ("sheen_roughness", 0.3),
        ("anisotropy", 0.4),
        ("anisotropy_rotation", 0.25),
        ("iridescence", 0.7),
        ("iridescence_ior", 1.2),
        ("specular_intensity", 0.9),
    ],
)
def test_physical_only_properties_pass_through(param, value):
    mat = create_mesh_material(material="physical", **{param: value})
    assert isinstance(mat, MeshPhysicalMaterial)
    assert getattr(mat, param) == pytest.approx(value)

    # The same property must be refused by 'standard', which cannot express it.
    with pytest.raises(ValueError, match="Use material='physical'"):
        create_mesh_material(material="standard", **{param: value})


@pytest.mark.parametrize(
    "name, args",
    [
        ("mesh", ()),
        ("line", ()),
        ("vector_field", ((0, 0, 0),)),
        ("points", ()),
        ("text", ()),
        ("image", ()),
    ],
)
def test_deprecated_create_material_functions(name, args):
    deprecated = getattr(material, f"_create_{name}_material")
    public = getattr(material, f"create_{name}_material")
    with pytest.warns(
        FuryDeprecationWarning, match=f"create_{name}_material instead"
    ) as record:
        mat = deprecated(*args)
    assert type(mat) is type(public(*args))
    assert record[0].filename == __file__


@pytest.mark.parametrize("name", ["StreamlineBakedMaterial", "StreamtubeBakedMaterial"])
def test_deprecated_baked_material_aliases(name):
    with pytest.warns(FuryDeprecationWarning, match=f"{name} instead") as record:
        alias = getattr(material, f"_{name}")
    assert alias is getattr(material, name)
    assert record[0].filename == __file__
    with pytest.raises(AttributeError):
        _ = material.NotAMaterial


def test_create_mesh_material_physical_returns_pbr_material():
    assert type(create_mesh_material(material="physical")) is PBRMaterial


def _snapshot_mean_rgb_diff(obj, name, value):
    """
    Measure how much a material property change alters the rendered image.

    Parameters
    ----------
    obj : Mesh
        Lit mesh whose material receives the change.
    name : str
        Material property to set.
    value : float
        New property value.

    Returns
    -------
    float
        Mean absolute RGB difference between the snapshots before and after.

    Raises
    ------
    AssertionError
        If the mesh is not visible before or after the change, which would make
        the difference meaningless.
    """
    sun = DirectionalLight(intensity=3)
    sun.local.position = (10, 10, 10)
    scene = window.Scene(lights=[AmbientLight(), sun])
    scene.add(obj)
    show_m = window.ShowManager(scene=scene, size=(128, 128), window_type="offscreen")
    try:
        show_m.screens[0].camera.show_object(obj, scale=1.0)
        show_m.render()
        show_m.window.draw()
        before = show_m.snapshot(fname=None)
        setattr(obj.material, name, value)
        show_m.render()
        show_m.window.draw()
        after = show_m.snapshot(fname=None)
    finally:
        show_m.close()
    # A shader that fails to rebuild can blank the mesh and fake a large change.
    assert window.analyze_snapshot(before, find_objects=True).objects >= 1
    assert window.analyze_snapshot(after, find_objects=True).objects >= 1
    return np.abs(before[..., :3].astype(float) - after[..., :3].astype(float)).mean()


@pytest.mark.parametrize(
    "name, setup",
    [
        ("clearcoat", {}),
        ("sheen", {"sheen_color": (1, 1, 1)}),
        ("iridescence", {}),
        ("anisotropy", {"metalness": 1.0}),
    ],
)
@pytest.mark.parametrize("enable", [True, False])
def test_pbr_material_gated_feature_toggle_rerenders(name, setup, enable):
    params = {"roughness": 0.6, **setup}
    if not enable:
        params[name] = 1.0
    obj = actor.texture_on_sphere(material="physical", material_params=params)
    obj.material.color = (0.8, 0.1, 0.1)

    assert _snapshot_mean_rgb_diff(obj, name, float(enable)) > 0.5
