import logging
import os
from unittest.mock import patch

from PIL import Image
import glfw
import numpy as np
import numpy.testing as npt
import pytest

from fury import actor, window
from fury.actor import sphere
from fury.io import load_image
from fury.lib import (
    AmbientLight,
    DirectionalLight,
    EventType,
    GfxGroup,
    GlfwCanvas,
    OffscreenCanvas,
    OrbitController,
    PerspectiveCamera,
    PointerEvent,
    QtWidgets,
    Renderer,
    Scene as GfxScene,
    ScreenCoordsCamera,
    Texture,
    TrackballController,
    have_imgui_bundle,
    have_py_side6,
    imgui_bundle,
)
from fury.motion import Animation, CameraAnimation, Timeline
from fury.ui import (
    Rectangle2D,
    TextBlock2D,
    TextBox2D,
    TextButton2D,
    UIContext,
)
from fury.window import (
    Scene,
    ShowManager,
    _reference_up_for_axis,
    analyze_snapshot,
    calculate_screen_sizes,
    create_screen,
    set_camera_from_axis,
    show,
    update_camera,
    update_viewports,
)


@pytest.fixture
def sample_actor():
    "Fixture to provide a simple actor."
    actor = sphere(np.zeros((1, 3)), material="basic", impostor=False)
    return actor


@pytest.mark.skipif(not window.have_cv2, reason="OpenCV is required for mp4 export")
def test_show_manager_record_animation(tmp_path):
    scene = Scene()
    show_m = ShowManager(scene=scene, size=(64, 64), window_type="offscreen")
    timeline = Timeline(length=0.4, loop=False)
    cube = actor.box(
        np.array([[0, 0, 0]]),
        colors=np.array([[1, 0, 0]]),
        scales=np.array([[1, 1, 1]]),
    )
    animation = Animation(actors=cube)
    original_camera = PerspectiveCamera()
    camera_animation = CameraAnimation(camera=original_camera, loop=False)
    camera_animation.set_position(0, np.array([3, 3, 3]))
    camera_animation.set_position(0.2, np.array([5, 3, 3]))
    camera_animation.set_focal(0, np.array([0, 0, 0]))
    camera_animation.set_focal(0.2, np.array([0, 0, 0]))
    timeline.add_animation([animation, camera_animation])
    show_m.add_animation(timeline)

    try:
        fname = tmp_path / "animation.mp4"
        frames = timeline.record(fname, fps=5, return_frames=True)

        assert fname.exists()
        assert fname.stat().st_size > 0
        assert len(frames) == 2
        assert frames[0].shape == (64, 64, 4)
        assert not np.array_equal(frames[0], frames[1])
        assert camera_animation.camera is original_camera
        assert timeline.playing
        timeline.stop()
        timeline.record(fname, fps=5)
        assert timeline.stopped
        timeline.seek(0.2)
        timeline.record(fname, fps=5)
        assert timeline.paused
        assert timeline.current_timestamp == pytest.approx(0.2)
    finally:
        show_m.window.close()


def test_show_manager_record_animation_validates_params():
    show_m = ShowManager(size=(2, 2), window_type="offscreen")
    anim = Animation()

    try:
        with pytest.raises(ValueError, match="fps"):
            show_m.record_animation(anim, "animation.mp4", fps=0)

        with pytest.raises(ValueError, match="speed"):
            show_m.record_animation(anim, "animation.mp4", speed=0)
    finally:
        show_m.window.close()


def test_show_manager_record_callback_propagates_to_child_animations():
    show_m = ShowManager(size=(2, 2), window_type="offscreen")
    timeline = Timeline()
    parent_animation = Animation()
    child_animation = Animation()
    late_child_animation = Animation()
    parent_animation.add_child_animation(child_animation)
    timeline.add_animation(parent_animation)

    try:
        show_m.add_animation(timeline)

        assert timeline._record_callback == show_m.record_animation
        assert parent_animation._record_callback == show_m.record_animation
        assert child_animation._record_callback == show_m.record_animation

        parent_animation.add_child_animation(late_child_animation)
        assert late_child_animation._record_callback == show_m.record_animation

        with pytest.raises(ValueError, match="fps"):
            child_animation.record("child.mp4", fps=0)

        show_m.remove_animation(timeline)
        assert timeline._record_callback is None
        assert parent_animation._record_callback is None
        assert child_animation._record_callback is None
        assert late_child_animation._record_callback is None
    finally:
        show_m.window.close()


def test_remove_child_preserves_independent_record_callback_registration():
    show_m = ShowManager(size=(2, 2), window_type="offscreen")
    parent_animation = Animation()
    child_animation = Animation()
    parent_animation.add_child_animation(child_animation)

    try:
        show_m.add_animation(parent_animation)
        show_m.add_animation(child_animation)

        parent_animation.remove_animations()

        assert child_animation._record_callback == show_m.record_animation
        with pytest.raises(ValueError, match="fps"):
            child_animation.record("child.mp4", fps=0)

        show_m.remove_animation(child_animation)
        assert child_animation._record_callback is None
    finally:
        show_m.remove_animation(parent_animation)
        show_m.remove_animation(child_animation)
        show_m.window.close()


def test_remove_animations_clears_inherited_record_callback():
    show_m = ShowManager(size=(2, 2), window_type="offscreen")
    parent_animation = Animation()
    child_animation = Animation()
    parent_animation.add_child_animation(child_animation)

    try:
        show_m.add_animation(parent_animation)
        assert child_animation._record_callback == show_m.record_animation

        parent_animation.remove_animations()

        assert child_animation._record_callback is None
    finally:
        show_m.remove_animation(parent_animation)
        show_m.window.close()


def test_add_child_preserves_callback_registered_before_parent_attachment():
    show_m = ShowManager(size=(2, 2), window_type="offscreen")
    parent_animation = Animation()
    child_animation = Animation()

    try:
        show_m.add_animation(child_animation)
        parent_animation.add_child_animation(child_animation)
        parent_animation.remove_animations()

        assert child_animation.parent_animation is None
        assert child_animation._record_callback == show_m.record_animation
        assert child_animation in show_m._animations
    finally:
        show_m.remove_animation(child_animation)
        show_m.window.close()


def test_timeline_preserves_independently_registered_grandchild_callback():
    show_m = ShowManager(size=(2, 2), window_type="offscreen")
    timeline = Timeline()
    parent_animation = Animation()
    child_animation = Animation()
    grandchild_animation = Animation()
    child_animation.add_child_animation(grandchild_animation)
    parent_animation.add_child_animation(child_animation)
    timeline.add_animation(parent_animation)

    try:
        show_m.add_animation(timeline)
        show_m.add_animation(grandchild_animation)

        parent_animation.remove_animations()

        assert child_animation._record_callback is None
        assert grandchild_animation._record_callback == show_m.record_animation
        assert grandchild_animation in show_m._animations
    finally:
        show_m.remove_animation(timeline)
        show_m.remove_animation(grandchild_animation)
        show_m.window.close()


@pytest.fixture
def sample_ui_actor():
    "Fixture to provide a simple ui actor."
    actor = Rectangle2D(size=(5, 5))
    return actor


@pytest.fixture
def timeline():
    return Timeline(length=1)


def test_scene_initialization_default():
    """Test Scene initialization with default parameters."""
    scene = Scene()
    assert scene.background == (0, 0, 0, 1)
    assert len(scene.lights) == 1
    assert isinstance(scene.lights[0], AmbientLight)
    assert isinstance(scene.main_scene, GfxScene)
    assert isinstance(scene.ui_scene, GfxScene)
    assert isinstance(scene.ui_camera, ScreenCoordsCamera)


def test_scene_initialization_custom_background():
    """Test Scene initialization with custom background."""
    scene = Scene(background=(1, 1, 1, 1))
    assert scene.background == (1, 1, 1, 1)


def test_scene_initialization_with_lights():
    """Test Scene initialization with custom lights."""
    lights = [AmbientLight(), DirectionalLight()]
    scene = Scene(lights=lights)
    assert len(scene.lights) == 2
    assert isinstance(scene.lights[0], AmbientLight)
    assert isinstance(scene.lights[1], DirectionalLight)


def test_scene_initialization_with_skybox():
    """Test Scene initialization with a skybox."""
    skybox = Texture(
        np.zeros((100, 100, 3), dtype=np.uint8), dim=2, size=(100, 100)
    )  # Mock skybox
    scene = Scene(skybox=skybox)
    assert scene._bg_actor is not None


def test_scene_set_skybox():
    """Test setting a skybox."""
    scene = Scene()
    skybox = Texture(
        np.zeros((100, 100, 3), dtype=np.uint8), dim=2, size=(100, 100)
    )  # Mock skybox
    scene.set_skybox(skybox)
    assert scene._bg_actor is not None


@pytest.mark.parametrize(
    "axis, expected",
    [
        (
            np.array([0.0, 1.0, 0.0], dtype=np.float32),
            np.array([0.0, 0.0, -1.0], dtype=np.float32),
        ),
        (
            np.array([0.0, -1.0, 0.0], dtype=np.float32),
            np.array([0.0, 0.0, 1.0], dtype=np.float32),
        ),
        (
            np.array([1.0, 0.0, 0.0], dtype=np.float32),
            np.array([0.0, 1.0, 0.0], dtype=np.float32),
        ),
    ],
)
def test_reference_up_for_axis(axis, expected):
    """
    Reference up vector should switch near the poles to avoid gimbal
    lock.
    """
    np.testing.assert_array_equal(_reference_up_for_axis(axis), expected)


def test_set_camera_from_axis_updates_camera_and_controller_target():
    """Camera snap via axes helper should reposition camera and controller."""
    bbox = np.array([0, 0, 800.0, 800.0], dtype=np.float32)
    screen = create_screen(Renderer(OffscreenCanvas()), rect=bbox)
    set_camera_from_axis(screen, (1.0, 0.0, 0.0))

    np.testing.assert_array_equal(
        screen.camera.world.reference_up, np.array([0.0, 1.0, 0.0], dtype=np.float32)
    )
    np.testing.assert_allclose(screen.camera.world.forward, (-1, 0, 0), atol=1e-5)


def test_set_camera_from_axis_same_axis_twice_flips_view(sample_actor):
    """Snapping to the axis the camera already looks from views the opposite side."""
    bbox = np.array([0, 0, 800.0, 800.0], dtype=np.float32)
    screen = create_screen(Renderer(OffscreenCanvas()), rect=bbox)
    screen.scene.add(sample_actor)

    set_camera_from_axis(screen, (1.0, 0.0, 0.0))
    np.testing.assert_allclose(screen.camera.world.forward, (-1, 0, 0), atol=1e-5)
    set_camera_from_axis(screen, (1.0, 0.0, 0.0))
    np.testing.assert_allclose(screen.camera.world.forward, (1, 0, 0), atol=1e-5)


def test_show_axes_gizmo_click_callback_invoked_with_axis_direction():
    """
    Custom click callbacks should receive the clicked axis direction
    vector.
    """
    bbox = [[0, 0, 800.0, 800.0]]
    show_m = ShowManager(window_type="offscreen", screen_config=bbox)
    captured_axes = []

    show_m.show_axes_gizmo(
        click_callback=lambda axis: captured_axes.append(axis.copy())
    )
    show_m.renderer.dispatch_event(
        PointerEvent(
            x=-1, y=-1, type="pointer_down", target=show_m._axes_helper.children[1]
        )
    )

    assert len(captured_axes) == 1


def test_show_axes_gizmo_disk_click_orients_camera_on_axis():
    """Clicking an axis disk should look along that axis and frame the scene."""
    bbox = [[0, 0, 800.0, 800.0]]
    show_m = ShowManager(window_type="offscreen", screen_config=bbox)
    show_m.scene.add(
        actor.sphere(np.array([[5.0, 0.0, 0.0]]), colors=np.array([[1, 0, 0]]))
    )
    show_m.show_axes_gizmo()
    camera = show_m.screens[0].camera

    disk = next(
        child
        for child in show_m._axes_helper.children
        if isinstance(child, actor.Mesh)
        and np.allclose(getattr(child, "_axes_direction", np.nan), (0, 1, 0))
    )
    show_m.renderer.dispatch_event(
        PointerEvent(x=-1, y=-1, type="pointer_down", target=disk)
    )

    np.testing.assert_allclose(camera.world.forward, (0, -1, 0), atol=1e-5)
    np.testing.assert_allclose(camera.world.reference_up, (0, 0, -1), atol=1e-5)
    np.testing.assert_allclose(camera.world.position[[0, 2]], (5, 0), atol=1e-4)


def test_show_axes_gizmo_defaults_to_noop_click_callback_when_invalid():
    """Non-callable click callbacks should fall back to a no-op function."""
    bbox = [[0, 0, 800.0, 800.0]]
    show_m = ShowManager(window_type="offscreen", screen_config=bbox)
    invalid_callback = "not a function"

    show_m.show_axes_gizmo(click_callback=invalid_callback)

    assert callable(show_m._axes_helper_click_callback)
    assert show_m._axes_helper_click_callback != invalid_callback
    assert (
        show_m._axes_helper_click_callback(np.array([1.0, 0.0, 0.0], dtype=np.float32))
        is None
    )


def test_set_camera_from_axis_custom_view_up_without_flip(sample_actor):
    """A given up is used, and without flip a repeated snap keeps the same side."""
    bbox = np.array([0, 0, 800.0, 800.0], dtype=np.float32)
    screen = create_screen(Renderer(OffscreenCanvas()), rect=bbox)
    screen.scene.add(sample_actor)

    for _ in range(2):
        set_camera_from_axis(
            screen, (1.0, 0.0, 0.0), view_up=(0.0, 0.0, 1.0), flip_on_repeat=False
        )
        np.testing.assert_allclose(screen.camera.world.forward, (-1, 0, 0), atol=1e-5)
        np.testing.assert_allclose(screen.camera.world.up, (0, 0, 1), atol=1e-5)


def test_show_axes_gizmo_returns_gizmo_with_endpoints():
    """The gizmo is returned and maps every label to its clickable disk."""
    bbox = [[0, 0, 800.0, 800.0]]
    show_m = ShowManager(window_type="offscreen", screen_config=bbox)

    gizmo = show_m.show_axes_gizmo()

    assert gizmo is show_m._axes_helper_anchor
    assert list(gizmo.endpoints) == ["-X", "+X", "-Y", "+Y", "-Z", "+Z"]
    for disk in gizmo.endpoints.values():
        assert disk.parent is show_m._axes_helper


@pytest.mark.parametrize(
    "label, forward, up",
    [
        ("L", (1, 0, 0), (0, 0, 1)),
        ("R", (-1, 0, 0), (0, 0, 1)),
        ("P", (0, 1, 0), (0, 0, 1)),
        ("A", (0, -1, 0), (0, 0, 1)),
        ("S", (0, 0, -1), (0, 1, 0)),
        ("I", (0, 0, 1), (0, 1, 0)),
    ],
)
def test_show_axes_gizmo_anatomical_view_ups(label, forward, up):
    """Per-axis ups give anatomical views: superior up, anterior up for S and I."""
    bbox = [[0, 0, 800.0, 800.0]]
    show_m = ShowManager(window_type="offscreen", screen_config=bbox)
    show_m.scene.add(
        actor.sphere(np.array([[2.0, 5.0, -3.0]]), colors=np.array([[1, 0, 0]]))
    )
    gizmo = show_m.show_axes_gizmo(
        labels=["L", "R", "P", "A", "I", "S"],
        view_ups=[(0, 0, 1)] * 4 + [(0, 1, 0)] * 2,
        flip_on_repeat=False,
    )
    camera = show_m.screens[0].camera

    for _ in range(2):
        show_m.renderer.dispatch_event(
            PointerEvent(x=-1, y=-1, type="pointer_down", target=gizmo.endpoints[label])
        )
        np.testing.assert_allclose(camera.world.forward, forward, atol=1e-5)
        np.testing.assert_allclose(camera.world.up, up, atol=1e-5)


@pytest.mark.parametrize(
    "view_ups, message",
    [
        ([(0, 1, 0)] * 5, "needs 6 entries"),
        ([(0, 0, 0)] + [(0, 1, 0)] * 5, "non-zero"),
        ([(1, 0, 0)] + [(0, 1, 0)] * 5, "parallel"),
    ],
)
def test_show_axes_gizmo_rejects_invalid_view_ups(view_ups, message):
    """view_ups needs one non-zero up per axis that is not along that axis."""
    bbox = [[0, 0, 800.0, 800.0]]
    show_m = ShowManager(window_type="offscreen", screen_config=bbox)

    with pytest.raises(ValueError, match=message):
        show_m.show_axes_gizmo(view_ups=view_ups)


def test_show_axes_gizmo_flip_uses_opposite_axis_view_up():
    """A repeated click flips to the opposite axis and takes that axis's up."""
    bbox = [[0, 0, 800.0, 800.0]]
    show_m = ShowManager(window_type="offscreen", screen_config=bbox)
    show_m.scene.add(
        actor.sphere(np.array([[2.0, 5.0, -3.0]]), colors=np.array([[1, 0, 0]]))
    )
    gizmo = show_m.show_axes_gizmo(
        view_ups=[(0, 1, 0)] * 2 + [(1, 0, 0), (0, 0, 1)] + [(0, 1, 0)] * 2,
    )
    camera = show_m.screens[0].camera

    def click(label):
        show_m.renderer.dispatch_event(
            PointerEvent(x=-1, y=-1, type="pointer_down", target=gizmo.endpoints[label])
        )

    click("+Y")
    np.testing.assert_allclose(camera.world.forward, (0, -1, 0), atol=1e-5)
    np.testing.assert_allclose(camera.world.up, (0, 0, 1), atol=1e-5)
    click("+Y")
    np.testing.assert_allclose(camera.world.forward, (0, 1, 0), atol=1e-5)
    np.testing.assert_allclose(camera.world.up, (1, 0, 0), atol=1e-5)

    click("+X")
    click("-Y")
    np.testing.assert_allclose(camera.world.forward, (0, 1, 0), atol=1e-5)
    np.testing.assert_allclose(camera.world.up, (1, 0, 0), atol=1e-5)


def test_show_axes_gizmo_invalid_view_ups_keeps_previous_gizmo():
    """A rejected view_ups leaves the gizmo already shown untouched."""
    bbox = [[0, 0, 800.0, 800.0]]
    show_m = ShowManager(window_type="offscreen", screen_config=bbox)

    def callback(_axis):
        return None

    gizmo = show_m.show_axes_gizmo(click_callback=callback)
    helper = show_m._axes_helper

    with pytest.raises(ValueError, match="parallel"):
        show_m.show_axes_gizmo(
            click_callback=print, view_ups=[(1, 0, 0)] + [(0, 1, 0)] * 5
        )

    assert show_m._axes_helper_anchor is gizmo
    assert show_m._axes_helper is helper
    assert show_m._axes_helper_click_callback is callback
    assert gizmo in show_m.screens[0].scene.ui_scene.children


def test_scene_clear(sample_actor, sample_ui_actor):
    """
    Test clearing the scene.

    Should only remove the actors.
    """
    scene = Scene()
    scene.add(sample_actor)
    scene.add(sample_ui_actor)
    assert len(scene.main_scene.children) == 3  # Background + actor + AmbientLight
    assert len(scene.ui_scene.children) == 2  #  ui camera + ui actor
    scene.clear()
    assert len(scene.main_scene.children) == 2  # Background + AmbientLight
    assert len(scene.ui_scene.children) == 1


def test_screen_initialization_default():
    """Test Screen initialization with default parameters."""
    renderer = Renderer(OffscreenCanvas())
    screen = create_screen(renderer)
    assert screen.size == (640, 480)  # Default size of pygfx
    assert screen.position == (0, 0)  # Default position of pygfx
    assert isinstance(screen.camera, PerspectiveCamera)
    assert isinstance(screen.controller, TrackballController)

    assert (
        len(screen.scene.main_scene.children) == 3
    )  # Background + AmbientLight + Camera
    assert len(screen.scene.ui_scene.children) == 1  # Camera
    # Directional Light
    assert len(screen.camera.children) == 1


def test_screen_initialization_custom():
    """Test Screen initialization with custom parameters."""
    renderer = Renderer(OffscreenCanvas())
    scene = Scene()
    camera = PerspectiveCamera(75)
    controller = OrbitController(camera)
    screen = create_screen(renderer, scene=scene, camera=camera, controller=controller)
    assert screen.scene == scene
    assert screen.camera == camera
    assert screen.controller == controller

    assert len(screen.scene.main_scene.children) == 2  # Background + AmbientLight
    assert len(screen.scene.ui_scene.children) == 1  # Camera


def test_screen_bounding_box():
    """Test setting and getting the bounding box."""
    renderer = Renderer(OffscreenCanvas())
    screen = create_screen(renderer)
    screen.bounding_box = (100, 100, 600, 600)
    assert screen.bounding_box == (100, 100, 600, 600)


def test_show_manager_initialization_default():
    """Test ShowManager initialization with default parameters."""
    show_m = ShowManager(window_type="offscreen")
    assert show_m.title == "FURY 2.0"
    assert show_m.size == (800, 800)
    assert show_m.pixel_ratio != 1.25
    assert float(show_m.pixel_ratio).is_integer()
    assert show_m.enable_events is True
    assert show_m._show_fps is False
    assert show_m._max_fps == 60


def test_show_manager_initialization_custom():
    """Test ShowManager initialization with custom parameters."""
    show_m = ShowManager(
        title="Custom Title",
        size=(1024, 768),
        pixel_ratio=2,
        enable_events=False,
        screen_config=[2],  # Two vertical sections
        window_type="offscreen",
        show_fps=True,
        max_fps=120,
    )
    assert show_m.title == "Custom Title"
    assert show_m.size == (1024, 768)
    assert show_m.pixel_ratio == 2
    assert show_m.enable_events is False
    assert show_m._total_screens == 2  # Two screens
    assert len(show_m.screens) == 2
    assert show_m._show_fps is True
    assert show_m._max_fps == 120


def test_show_manager_initialization_multiple_screens():
    """Test ShowManager initialization with multiple screens."""
    show_m = ShowManager(
        screen_config=[2, 3], window_type="offscreen"
    )  # 2 vertical sections, 3 horizontal sections
    assert show_m._total_screens == 5  # 2 + 3 screens
    assert len(show_m.screens) == 5


def test_show_manager_initialization_custom_scene_camera():
    """Test ShowManager initialization with custom scene and camera."""
    scene = Scene()
    camera = PerspectiveCamera(75)
    show_m = ShowManager(scene=scene, camera=camera, window_type="offscreen")
    assert show_m.screens[0].scene == scene
    assert show_m.screens[0].camera == camera


def test_show_manager_initialization_default_window():
    """Test ShowManager initialization with a Qt window."""
    show_m = ShowManager()
    assert show_m._is_qt is False
    assert show_m.app is None


@pytest.mark.skipif(not (have_py_side6), reason="Needs Qt")
def test_show_manager_initialization_qt_window():
    """Test ShowManager initialization with a Qt window."""
    show_m = ShowManager(window_type="qt")
    assert show_m._is_qt is True
    assert isinstance(show_m.window, QtWidgets.QWidget)


def test_show_manager_screen_setup():
    """Test screen setup with custom scenes and cameras."""
    scene1 = Scene()
    scene2 = Scene()
    camera1 = PerspectiveCamera(50)
    camera2 = PerspectiveCamera(75)
    show_m = ShowManager(
        scene=[scene1, scene2],
        camera=[camera1, camera2],
        screen_config=[1, 1],
        window_type="offscreen",
    )
    assert len(show_m.screens) == 2
    assert show_m.screens[0].scene == scene1
    assert show_m.screens[1].scene == scene2
    assert show_m.screens[0].camera == camera1
    assert show_m.screens[1].camera == camera2


def test_show_manager_update_viewports():
    """Test updating screen viewports."""
    show_m = ShowManager(screen_config=[2], window_type="offscreen")  # Two screens
    new_bbs = [(0, 0, 400, 800), (400, 0, 400, 800)]  # Split window vertically
    update_viewports(show_m.screens, new_bbs)
    for screen, bb in zip(show_m.screens, new_bbs, strict=False):
        assert screen.bounding_box == bb


def test_show_manager_resize_callback():
    """Test triggering and canceling the resize callback."""
    show_m = ShowManager(window_type="offscreen")
    resize_calls = []

    def on_resize(size):
        resize_calls.append(size)

    show_m.resize_callback(on_resize)
    new_size = (640, 480)
    show_m._resize(new_size)

    assert resize_calls == [new_size]

    show_m.cancel_resize_callback()
    show_m._resize((320, 240))
    assert resize_calls == [new_size]


def test_show_manager_calculate_screen_sizes():
    """Test calculating screen sizes based on configuration."""
    screen_config = [2, 3]  # 2 vertical sections, 3 horizontal sections
    window_size = (800, 800)
    screen_bbs = calculate_screen_sizes(screen_config, window_size)
    np.testing.assert_array_almost_equal(
        screen_bbs[2], (400, 0, 400, 266.66), decimal=2
    )
    assert len(screen_bbs) == 5  # 2 + 3 screens
    assert screen_bbs[0] == (0, 0, 400, 400)  # First screen
    assert screen_bbs[1] == (0, 400, 400, 400)  # Second screen
    np.testing.assert_array_almost_equal(
        screen_bbs[2], (400, 0, 400, 266.66), decimal=2
    )  # Third screen
    np.testing.assert_array_almost_equal(
        screen_bbs[3], (400, 266.66, 400, 266.66), decimal=2
    )  # Fourth screen
    np.testing.assert_array_almost_equal(
        screen_bbs[4], (400, 266.66 * 2, 400, 266.66), decimal=2
    )  # Fifth screen


def test_show_manager_calculate_screen_sizes_explicit_bounding_boxes():
    """Test calculate_screen_sizes with explicit bounding boxes."""
    screen_config = [
        (0, 0, 400, 400),
        (400, 0, 400, 400),
        (0, 400, 400, 400),
    ]
    window_size = (800, 800)
    screen_bbs = calculate_screen_sizes(screen_config, window_size)

    assert screen_bbs == screen_config


def test_show_manager_calculate_screen_sizes_invalid_bounding_boxes(caplog):
    """Test calculate_screen_sizes with invalid bounding box format."""
    screen_config = [(0, 0, 400), (400, 0, 400, 400)]
    window_size = (800, 800)

    with caplog.at_level(logging.ERROR):
        with pytest.raises(SystemExit) as excinfo:
            calculate_screen_sizes(screen_config, window_size)

    assert excinfo.value.code == 1
    assert "Invalid screen bounding box format" in caplog.text


def test_show_manager_set_enable_events(ui_context):
    """Disabled events block UI clicks and camera control until re-enabled."""
    scene = Scene()
    button = TextButton2D(label="Count", position=(20, 20), size=(100, 40))
    clicks = []
    button.on_clicked = clicks.append
    scene.add(button)
    show_m = ShowManager(
        scene=scene, size=(160, 120), pixel_ratio=1, window_type="offscreen"
    )
    try:
        draw_events(show_m)
        show_m.set_enable_events(False)
        click_at(show_m, 50, 40)
        assert clicks == []
        assert not show_m.screens[0].controller.enabled

        show_m.set_enable_events(True)
        click_at(show_m, 50, 40)
        assert clicks == [button]
        assert show_m.screens[0].controller.enabled
    finally:
        show_m.close()


def test_show_manager_enable_events_false(ui_context):
    """A manager built with enable_events=False ignores input from the start."""
    scene = Scene()
    button = TextButton2D(label="Count", position=(20, 20), size=(100, 40))
    clicks = []
    button.on_clicked = clicks.append
    scene.add(button)
    show_m = ShowManager(
        scene=scene,
        size=(160, 120),
        pixel_ratio=1,
        window_type="offscreen",
        enable_events=False,
    )
    try:
        draw_events(show_m)
        click_at(show_m, 50, 40)
        assert clicks == []
        assert not show_m.screens[0].controller.enabled
    finally:
        show_m.close()


def test_show_manager_update_camera(sample_actor):
    """
    Test updating the camera to face the target and show the size if empty
    scene.
    """
    scene = Scene()
    show_m = ShowManager(scene=scene, window_type="offscreen")
    with pytest.raises(ValueError):
        update_camera(show_m.screens[0].camera)

    scene = Scene()
    show_m = ShowManager(scene=scene, window_type="offscreen")
    update_camera(show_m.screens[0].camera, size=show_m.size, target=scene)
    assert show_m.screens[0].camera.width == 800
    assert show_m.screens[0].camera.height == 800

    scene.add(sample_actor)
    update_camera(show_m.screens[0].camera, size=show_m.size, target=scene)
    assert show_m.screens[0].camera.width != 800
    assert show_m.screens[0].camera.height != 800


def test_update_camera_forwards_view_dir_and_view_up(sample_actor):
    """view_dir and view_up must change the camera orientation."""
    scene = Scene()
    scene.add(sample_actor)
    show_m = ShowManager(scene=scene, window_type="offscreen")
    cam = show_m.screens[0].camera

    # Front view.
    update_camera(
        cam, size=show_m.size, target=scene, view_dir=(0, 0, -1), view_up=(0, 1, 0)
    )
    np.testing.assert_array_almost_equal(cam.world.forward, [0, 0, -1])
    np.testing.assert_array_almost_equal(cam.world.reference_up, [0, 1, 0])

    # Without them the orientation is kept.
    forward_before = np.array(cam.world.forward)
    up_before = np.array(cam.world.reference_up)
    update_camera(cam, size=show_m.size, target=scene)
    np.testing.assert_array_almost_equal(cam.world.forward, forward_before)
    np.testing.assert_array_almost_equal(cam.world.reference_up, up_before)

    # Top-down orientation must also take effect.
    update_camera(
        cam, size=show_m.size, target=scene, view_dir=(0, -1, 0), view_up=(0, 0, -1)
    )
    np.testing.assert_array_almost_equal(cam.world.forward, [0, -1, 0])
    np.testing.assert_array_almost_equal(cam.world.reference_up, [0, 0, -1])


def test_update_camera_view_up_on_empty_scene():
    """view_up should apply even when the scene has no objects."""
    scene = Scene()
    show_m = ShowManager(scene=scene, window_type="offscreen")
    cam = show_m.screens[0].camera

    # Default is Y-up; change to X-up on an empty scene.
    np.testing.assert_array_almost_equal(cam.world.reference_up, [0, 1, 0])
    update_camera(cam, size=show_m.size, target=scene, view_up=(1, 0, 0))
    np.testing.assert_array_almost_equal(cam.world.reference_up, [1, 0, 0])


def test_update_camera_warns_on_positional_size_and_target(sample_actor):
    """A positional call warns but is still remapped to keywords."""
    scene = Scene()
    scene.add(sample_actor)
    show_m = ShowManager(scene=scene, window_type="offscreen")
    cam = show_m.screens[0].camera

    with pytest.warns(UserWarning, match="no longer accept the way you call"):
        update_camera(cam, show_m.size, scene)
    assert cam.width != 800


def test_show_manager_snapshot(tmpdir, sample_actor):
    """Test taking a snapshot of the scene."""
    fname = tmpdir.join("snapshot.png")

    scene = Scene()
    scene.add(sample_actor)

    show_m = ShowManager(scene=scene, window_type="offscreen")
    show_m.render()
    show_m.window.draw()
    arr = show_m.snapshot(fname=str(fname))

    saved_arr = load_image(str(fname))

    assert isinstance(arr, np.ndarray)
    assert arr.shape[2] == 4  # RGBA image
    np.testing.assert_equal(arr, saved_arr)

    report = analyze_snapshot(str(fname), colors=[(255, 0, 0)])
    assert report.colors_found == [True]
    assert report.objects == 1


@pytest.mark.parametrize(
    "dpi, expected",
    [
        (300, (300, 300)),
        (np.int64(300), (300, 300)),
        (np.float32(300), (300, 300)),
        ((300, 72), (300, 72)),
    ],
)
def test_snapshot_dpi(tmp_path, sample_actor, dpi, expected):
    """The dpi is stored in the saved file and the pixels do not change."""
    fname = tmp_path / "snapshot.png"

    plain = window.snapshot(actors=[sample_actor], fname=fname, return_array=True)
    with Image.open(fname) as img:
        assert "dpi" not in img.info

    arr = window.snapshot(
        actors=[sample_actor], fname=fname, return_array=True, dpi=dpi
    )
    with Image.open(fname) as img:
        npt.assert_allclose(img.info["dpi"], expected, atol=0.01)
    npt.assert_array_equal(arr, plain)


@pytest.mark.skipif(not (have_py_side6), reason="Needs Qt")
def test_qt_snapshot_dpi(tmp_path, sample_actor):
    """The dpi is stored when the whole Qt widget is captured."""
    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    parent = QtWidgets.QWidget()
    parent.resize(240, 120)
    scene = Scene()
    scene.add(sample_actor)
    show_m = ShowManager(
        scene=scene, size=(100, 100), window_type="qt", qt_app=app, qt_parent=parent
    )
    fname = tmp_path / "snapshot.png"

    show_m.snapshot(fname=fname, dpi=300)

    dpr = parent.devicePixelRatio()
    with Image.open(fname) as img:
        assert img.size == (round(240 * dpr), round(120 * dpr))
        npt.assert_allclose(img.info["dpi"], (300, 300), atol=0.01)


def test_show_manager_snapshot_multiple_screens(tmpdir, sample_actor):
    """Test taking a snapshot with multiple screens."""
    fname = tmpdir.join("snapshot_multiple.png")

    scene = Scene()
    scene.add(sample_actor)

    show_m = ShowManager(
        scene=scene, screen_config=[2], window_type="offscreen"
    )  # Two screens
    show_m.render()
    show_m.window.draw()
    arr = show_m.snapshot(fname=str(fname))
    saved_arr = load_image(str(fname))

    assert isinstance(arr, np.ndarray)
    assert arr.shape[2] == 4  # RGBA image
    np.testing.assert_equal(arr, saved_arr)

    report = analyze_snapshot(str(fname), colors=[(255, 0, 0)])
    assert report.colors_found == [True]
    assert report.objects == 2


def test_show_manager_invalid_window_type():
    """Test initialization with an invalid window type."""
    with pytest.raises(ValueError):
        ShowManager(window_type="invalid")


def test_show_manager_empty_scene():
    """Test initialization with an empty scene."""
    show_m = ShowManager(scene=Scene(), window_type="offscreen")
    assert (
        len(show_m.screens[0].scene.main_scene.children) == 3
    )  # Background + AmbientLight + Camera
    assert len(show_m.screens[0].scene.ui_scene.children) == 1  # UI Camera


def test_show_manager_with_empty_config():
    """Test initialization with empty screen config."""
    show_m = ShowManager(screen_config=[], window_type="offscreen")
    assert show_m._total_screens == 1
    assert len(show_m.screens) == 1


def test_show_manager_with_empty_title():
    """Test initialization with empty screen config."""
    show_m = ShowManager(window_type="offscreen", title=None)
    assert show_m._title == "FURY 2.0"
    show_m = ShowManager(window_type="offscreen", title="")
    assert show_m._title == "FURY 2.0"


def test_display_default(sample_actor):
    """Test the display function with default parameters."""
    with patch("fury.window.ShowManager") as mock_show_manager:
        show(sample_actor)
        mock_show_manager.assert_called_once()
        kwargs = mock_show_manager.call_args.kwargs
        assert kwargs["window_type"] == "default"
        assert kwargs["title"] == "FURY 2.0"
        assert sample_actor in kwargs["scene"].main_scene.children
        mock_show_manager.return_value.start.assert_called_once_with()


def test_display_accepts_iterable_actors(sample_actor):
    """Test the display function with a non-list iterable of actors."""
    second_actor = sphere(np.array([[1, 0, 0]]), material="basic", impostor=False)
    actors = (item for item in (sample_actor, second_actor))

    with patch("fury.window.ShowManager") as mock_show_manager:
        show(actors, window_type="offscreen", title="Iterable actors")

        kwargs = mock_show_manager.call_args.kwargs
        assert kwargs["window_type"] == "offscreen"
        assert kwargs["title"] == "Iterable actors"
        assert sample_actor in kwargs["scene"].main_scene.children
        assert second_actor in kwargs["scene"].main_scene.children
        mock_show_manager.return_value.start.assert_called_once_with()


def test_add_remove_ui_to_from_scene(sample_actor):
    """Test add/remove UI hierarchy to/from scene."""
    parent = Rectangle2D()
    child_1, child_2, child_3 = (
        Rectangle2D(),
        Rectangle2D(),
        Rectangle2D(),
    )
    subchild_21 = Rectangle2D()
    subchild_31, subchild_32 = Rectangle2D(), Rectangle2D()

    parent._children.extend([child_1, child_2, child_3])
    child_2._children.append(subchild_21)
    child_3._children.extend([subchild_31, subchild_32])

    all_ui_objects = [
        parent,
        child_1,
        child_2,
        child_3,
        subchild_21,
        subchild_31,
        subchild_32,
    ]
    all_ui_actors = []
    for ui_obj in all_ui_objects:
        all_ui_actors.extend(ui_obj.actors)

    scene = Scene()

    # Test Add and Remove Parent
    scene.add(parent)

    assert len(scene.ui_scene.children) == 1 + len(all_ui_actors)
    assert parent in scene.ui_elements
    assert all(actor in scene.ui_scene.children for actor in all_ui_actors)

    scene.remove(parent)

    assert len(scene.ui_elements) == 0
    assert len(scene.ui_scene.children) == 1  # UI Camera
    assert all(actor not in scene.ui_scene.children for actor in all_ui_actors)

    # Test Add and Clear Parent
    scene.add(parent)

    assert len(scene.ui_scene.children) == 1 + len(all_ui_actors)
    assert len(scene.ui_elements) == 1

    scene.clear()

    assert len(scene.ui_scene.children) == 1  # UI camera
    assert len(scene.ui_elements) == 0

    # Add Parent, Remove Child
    scene.add(parent)

    to_be_removed_ui = [child_3, subchild_31, subchild_32]
    to_be_removed_actors = []
    for ui_obj in to_be_removed_ui:
        to_be_removed_actors.extend(ui_obj.actors)

    should_remain_ui = [parent, child_1, child_2, subchild_21]
    should_remain_actors = []
    for ui_obj in should_remain_ui:
        should_remain_actors.extend(ui_obj.actors)

    assert len(scene.ui_elements) == 1
    assert len(scene.ui_scene.children) == 1 + len(
        all_ui_actors
    )  # UI Camera + UI actors

    scene.remove(child_3)

    assert parent in scene.ui_elements
    for ui_obj in to_be_removed_ui:
        assert all(actor not in scene.ui_scene.children for actor in ui_obj.actors)

    for ui_obj in should_remain_ui:
        assert all(actor in scene.ui_scene.children for actor in ui_obj.actors)

    assert len(scene.ui_elements) == 1
    assert len(scene.ui_scene.children) == 1 + len(should_remain_actors)

    # Remove Non Existent Child
    scene.remove(subchild_31)

    assert parent in scene.ui_elements
    for ui_obj in to_be_removed_ui:
        assert all(actor not in scene.ui_scene.children for actor in ui_obj.actors)

    for ui_obj in should_remain_ui:
        assert all(actor in scene.ui_scene.children for actor in ui_obj.actors)

    assert len(scene.ui_elements) == 1
    assert len(scene.ui_scene.children) == 1 + len(should_remain_actors)


def test_add_to_scene(sample_actor, sample_ui_actor):
    """Test add/remove elements to/from scene."""
    scene = Scene()

    sample_gfx_scene = GfxScene()
    sample_camera = PerspectiveCamera()
    scene.add(sample_actor, sample_ui_actor, sample_gfx_scene, sample_camera)

    assert sample_actor in scene.main_scene.children
    assert sample_camera in scene.main_scene.children
    assert sample_ui_actor in scene.ui_elements
    assert sample_ui_actor.actors[0] in scene.ui_scene.children
    assert sample_gfx_scene in scene.children

    scene.remove(sample_actor, sample_ui_actor, sample_gfx_scene, sample_camera)

    assert sample_actor not in scene.main_scene.children
    assert sample_camera not in scene.main_scene.children
    assert sample_ui_actor not in scene.ui_elements
    assert sample_ui_actor.actors[0] not in scene.ui_scene.children
    assert sample_gfx_scene not in scene.children


def test_show_manager_fps_display():
    """Test FPS display using Stats overlay."""
    show_m = ShowManager(show_fps=True)

    assert show_m._stats is None
    assert show_m._stats_initialized is False
    assert show_m.get_fps() is None

    show_m_no_fps = ShowManager(show_fps=False)
    assert show_m_no_fps._stats is None
    assert show_m_no_fps._stats_initialized is False
    assert show_m_no_fps.get_fps() is None


@pytest.mark.skipif(not have_imgui_bundle, reason="Needs Imgui Bundle")
def test_show_manager_enable_imgui_creates_renderer():
    """ImGui should be disabled by default and created on enable_imgui()."""
    show_m = ShowManager(window_type="offscreen")

    assert show_m._imgui is None

    show_m.enable_imgui()
    assert show_m._imgui is not None


@pytest.mark.skipif(not have_imgui_bundle, reason="Needs Imgui Bundle")
def test_show_manager_disable_imgui_clears_renderer():
    """disable_imgui() should clear the _imgui reference."""
    show_m = ShowManager(window_type="offscreen")

    show_m.enable_imgui()
    assert show_m._imgui is not None

    show_m.disable_imgui()
    assert show_m._imgui is None


@pytest.mark.skipif(not have_imgui_bundle, reason="Needs Imgui Bundle")
def test_show_manager_enable_imgui_idempotent():
    """Calling enable_imgui() twice should keep the same renderer instance."""
    show_m = ShowManager(window_type="offscreen")

    show_m.enable_imgui()
    first_imgui = show_m._imgui

    show_m.enable_imgui()
    second_imgui = show_m._imgui

    assert first_imgui is second_imgui


@pytest.mark.skipif(not have_imgui_bundle, reason="Needs Imgui Bundle")
def test_show_manager_set_imgui_render_callback_only_when_enabled():
    """
    set_imgui_render_callback should only wire callback once ImGui is
    enabled.
    """
    show_m = ShowManager(window_type="offscreen")

    def dummy_callback():
        pass

    show_m.set_imgui_render_callback(dummy_callback)
    assert show_m._imgui is None

    show_m.enable_imgui()
    show_m.set_imgui_render_callback(dummy_callback)
    assert show_m._imgui is not None
    assert show_m._imgui._update_gui_function == dummy_callback


def test_analyze_snapshot(tmpdir):
    """Test analyze_snapshot function."""
    # Create a test image with a black background and two colored squares
    img = np.zeros((20, 20, 3), dtype=np.uint8)
    img[2:6, 2:6] = [255, 0, 0]  # Red square
    img[10:15, 10:15] = [0, 255, 0]  # Green square

    # Test 1: Find objects in the image array
    report = analyze_snapshot(img, find_objects=True)
    assert report.objects == 2
    assert report.labels.shape == (20, 20)
    assert not report.colors_found

    # Top-left pixel is red, so it is not the real (white) background.
    bg_img = np.full((20, 20, 3), 255, dtype=np.uint8)
    bg_img[0:2, 0:2] = [255, 0, 0]
    bg_img[10:15, 10:15] = [0, 255, 0]
    assert analyze_snapshot(bg_img).objects == 1
    assert analyze_snapshot(bg_img, bg_color=(255, 255, 255)).objects == 2

    # These colors have equal luma only with a blue weight of 0.144, not 0.114.
    luma_img = np.full((20, 20, 3), 100, dtype=np.uint8)
    luma_img[5:10, 5:10] = [101, 99, 102]
    assert analyze_snapshot(luma_img).objects == 1

    # Test 2: Find specific colors
    report = analyze_snapshot(
        img, colors=[(255, 0, 0), (0, 0, 255)], find_objects=False
    )
    assert report.objects is None
    assert report.labels is None
    assert report.colors_found == [True, False]

    # Test 3: Find a single color
    report = analyze_snapshot(img, colors=(0, 255, 0), find_objects=False)
    assert report.colors_found == [True]

    # Test 4: Analyze from a saved file
    fname = tmpdir.join("test_snapshot.png")
    from fury.io import save_image

    save_image(img, str(fname))
    report_from_file = analyze_snapshot(str(fname))
    assert report_from_file.objects == 2

    # Test 5: With RGBA image
    img_rgba = np.zeros((20, 20, 4), dtype=np.uint8)
    img_rgba[2:6, 2:6] = [255, 0, 0, 255]
    img_rgba[10:15, 10:15] = [0, 255, 0, 255]
    report_rgba = analyze_snapshot(img_rgba)
    assert report_rgba.objects == 2

    # Test 6: Custom structuring element
    # A larger strel might merge close objects
    strel = np.ones((3, 3))
    report_strel = analyze_snapshot(img, strel=strel)
    # Depending on the image and strel, this could be 1 or 2.
    # For this specific setup, the squares are far apart.
    assert report_strel.objects == 2


def test_show_manager_toggle_screen_controllers():
    """Test toggling the screen controllers."""
    show_m = ShowManager(window_type="offscreen")
    show_m._toggle_screen_controllers(disable=True)
    for screen in show_m.screens:
        assert screen.controller.enabled is False
    show_m._toggle_screen_controllers(disable=False)
    for screen in show_m.screens:
        assert screen.controller.enabled is True


def test_show_manager_register_drag():
    """Test pointer event handling for drag interactions."""
    show_m = ShowManager(window_type="offscreen")

    event_down = PointerEvent(x=0, y=0, type=EventType.POINTER_DOWN, target="target1")

    original_hot_ui = UIContext.hot_ui
    UIContext.hot_ui = Rectangle2D(size=(5, 5))
    try:
        show_m._register_drag(event_down)
        assert show_m._is_dragging is True
        assert show_m._drag_target == "target1"
        for screen in show_m.screens:
            assert screen.controller.enabled is False
    finally:
        UIContext.hot_ui = original_hot_ui

    drag_called = []
    show_m._handle_drag = lambda event: drag_called.append(event)

    event_move = PointerEvent(x=10, y=10, type=EventType.POINTER_MOVE, target="target1")
    show_m._register_drag(event_move)
    assert len(drag_called) == 1
    assert drag_called[0] == event_move

    event_up = PointerEvent(x=10, y=10, type=EventType.POINTER_UP, target="target1")
    show_m._register_drag(event_up)
    assert show_m._is_dragging is False
    assert show_m._drag_target is None
    for screen in show_m.screens:
        assert screen.controller.enabled is True


def test_offscreen_animation_recording(tmp_path):
    scene = window.Scene()
    scene.add(actor.axes(scale=(1, 1, 1)))

    show_m = window.ShowManager(scene=scene, size=(200, 200), title="test_anim")

    def noop_callback():
        pass

    show_m.register_callback(noop_callback, time=1.0, repeat=True, name="noop")

    original_cwd = os.getcwd()
    original_offscreen = os.environ.get("FURY_OFFSCREEN")
    original_record = os.environ.get("FURY_RECORD_ANIMATION")
    os.chdir(tmp_path)
    os.environ["FURY_OFFSCREEN"] = "1"
    os.environ["FURY_RECORD_ANIMATION"] = "0"

    try:
        show_m.start()
    finally:
        os.chdir(original_cwd)
        if original_offscreen is None:
            os.environ.pop("FURY_OFFSCREEN", None)
        else:
            os.environ["FURY_OFFSCREEN"] = original_offscreen
        if original_record is None:
            os.environ.pop("FURY_RECORD_ANIMATION", None)
        else:
            os.environ["FURY_RECORD_ANIMATION"] = original_record

    assert (tmp_path / "test_anim.png").exists()
    assert not (tmp_path / "test_anim.gif").exists()
    os.remove(tmp_path / "test_anim.png")

    original_cwd = os.getcwd()
    original_offscreen = os.environ.get("FURY_OFFSCREEN")
    original_record = os.environ.get("FURY_RECORD_ANIMATION")
    original_max_frames = os.environ.get("FURY_OFFSCREEN_MAX_FRAMES")
    os.chdir(tmp_path)
    os.environ["FURY_OFFSCREEN"] = "1"
    os.environ["FURY_RECORD_ANIMATION"] = "1"
    os.environ["FURY_OFFSCREEN_MAX_FRAMES"] = "2"

    try:
        show_m2 = window.ShowManager(scene=scene, size=(200, 200), title="test_anim")
        show_m2.register_callback(noop_callback, time=1.0, repeat=True, name="noop")
        show_m2.start()
    finally:
        os.chdir(original_cwd)
        if original_offscreen is None:
            os.environ.pop("FURY_OFFSCREEN", None)
        else:
            os.environ["FURY_OFFSCREEN"] = original_offscreen
        if original_record is None:
            os.environ.pop("FURY_RECORD_ANIMATION", None)
        else:
            os.environ["FURY_RECORD_ANIMATION"] = original_record
        if original_max_frames is None:
            os.environ.pop("FURY_OFFSCREEN_MAX_FRAMES", None)
        else:
            os.environ["FURY_OFFSCREEN_MAX_FRAMES"] = original_max_frames

    assert (tmp_path / "test_anim.gif").exists()
    assert not (tmp_path / "test_anim.png").exists()
    os.remove(tmp_path / "test_anim.gif")


@pytest.mark.skipif(
    not (have_py_side6),
    reason="A Qt binding is required for Qt offscreen capture",
)
def test_qt_offscreen_capture_saves_parent_widget(tmp_path):
    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    parent = QtWidgets.QWidget()
    parent.resize(240, 120)

    scene = window.Scene()
    scene.add(actor.axes(scale=(1, 1, 1)))

    show_m = window.ShowManager(
        scene=scene,
        size=(100, 100),
        title="qt_capture",
        window_type="qt",
        qt_app=app,
        qt_parent=parent,
    )

    layout = QtWidgets.QHBoxLayout()
    parent.setLayout(layout)
    layout.addWidget(QtWidgets.QPushButton("Capture", parent))
    layout.addWidget(show_m.window)

    original_cwd = os.getcwd()
    original_offscreen = os.environ.get("FURY_OFFSCREEN")
    original_record = os.environ.get("FURY_RECORD_ANIMATION")
    os.chdir(tmp_path)
    os.environ["FURY_OFFSCREEN"] = "1"
    os.environ["FURY_RECORD_ANIMATION"] = "0"

    try:
        show_m.start()
    finally:
        os.chdir(original_cwd)
        if original_offscreen is None:
            os.environ.pop("FURY_OFFSCREEN", None)
        else:
            os.environ["FURY_OFFSCREEN"] = original_offscreen
        if original_record is None:
            os.environ.pop("FURY_RECORD_ANIMATION", None)
        else:
            os.environ["FURY_RECORD_ANIMATION"] = original_record

    fname = tmp_path / "qt_capture.png"
    assert fname.exists()
    image = load_image(str(fname))
    dpr = parent.devicePixelRatio()
    assert image.shape[0] == round(parent.height() * dpr)
    assert image.shape[1] == round(parent.width() * dpr)


def test_show_manager_add_animation_registers_update_callback(timeline):
    show_m = ShowManager(window_type="offscreen")

    show_m.add_animation(timeline, update_rate=0.25)

    assert show_m._animations == [timeline]
    assert timeline._scene is show_m.screens[0].scene
    assert timeline.playing is True
    assert f"animation_{id(timeline)}" in show_m._callbacks

    show_m.add_animation(timeline, update_rate=0.5)

    assert show_m._animations == [timeline]
    assert len(show_m._callbacks) == 1


def test_show_manager_add_animation_syncs_playback_panel():
    show_m = ShowManager(window_type="offscreen")
    timeline = Timeline(playback_panel=True, length=10)
    panel = timeline.playback_panel

    try:
        show_m.add_animation(timeline)

        assert timeline.playing is True
        assert panel.playing is True
        assert panel._play_pause_btn.toggled is True

        panel._play_pause_btn.do_click()

        assert timeline.playing is False
        assert panel.playing is False
    finally:
        show_m.close()


def test_show_manager_add_animation_rejects_invalid_object():
    show_m = ShowManager(window_type="offscreen")

    with pytest.raises(TypeError, match="Expected an Animation or Timeline object"):
        show_m.add_animation(object())


def test_show_manager_remove_animation_unregisters_and_removes_from_scene():
    show_m = ShowManager(window_type="offscreen")
    animation = Animation()

    show_m.add_animation(animation)
    show_m.remove_animation(animation)

    assert show_m._animations == []
    assert f"animation_{id(animation)}" not in show_m._callbacks
    assert animation._added_to_scene is False

    show_m.remove_animation(animation)
    assert show_m._animations == []


def test_show_manager_update_animation_updates_and_renders(timeline):
    animation = Animation()
    updates = []
    show_m = ShowManager(window_type="offscreen")
    animation.add_update_callback(lambda time: updates.append(time))

    timeline.add_animation(animation)
    timeline.play()

    show_m._update_animation(timeline)
    show_m._update_animation(animation)

    assert len(updates) == 2


def test_show_manager_setup_camera_animations_recurses():
    camera = object()
    parent = Animation()
    child = Animation()
    camera_animation = CameraAnimation()
    nested_camera_animation = CameraAnimation()
    child.add_child_animation(nested_camera_animation)
    parent.add_child_animation([camera_animation, child])
    show_m = ShowManager(window_type="offscreen")

    show_m._setup_camera_animations(parent, camera)

    assert camera_animation.camera is camera
    assert nested_camera_animation.camera is camera


def _framed_camera_position(*, camera_light):
    """Camera position ShowManager picks for a scene holding one sphere."""
    scene = window.Scene()
    scene.add(actor.sphere(np.zeros((1, 3)), radii=8.0, impostor=False))
    show_m = window.ShowManager(scene=scene, size=(600, 400), camera_light=camera_light)
    return np.asarray(show_m.screens[0].camera.local.position, dtype=float)


def test_camera_is_framed_regardless_of_camera_light():
    # camera_light only decides whether a light rides along with the camera; it
    # must not change whether the scene gets framed. It used to: the camera was
    # added to the scene inside the camera_light branch, leaving the scene one
    # child short of update_camera's threshold, so framing was skipped and the
    # camera stayed at the origin -- inside any object centred there.
    lit = _framed_camera_position(camera_light=True)
    unlit = _framed_camera_position(camera_light=False)

    assert np.allclose(lit, unlit)
    # A radius-8 sphere sits at the origin, so a framed camera must be clear of it.
    assert np.linalg.norm(unlit) > 8.0


def test_camera_is_added_to_the_scene_without_camera_light():
    scene = window.Scene()
    scene.add(actor.sphere(np.zeros((1, 3)), radii=8.0, impostor=False))
    show_m = window.ShowManager(scene=scene, size=(600, 400), camera_light=False)

    camera = show_m.screens[0].camera
    assert camera in scene.main_scene.children


###############################################################################
# Scene skybox -> env_map. The material side of this (a material picks the
# cubemap up on add, an explicit env_map survives, set_skybox applies
# retroactively) is covered in test_material.py; what follows covers the part
# that lives in Scene: walking the object it is handed, deciding which
# materials qualify, and keeping track of what it assigned so it can take it
# back. The cubemaps are synthetic so these tests need no fetched data.


def _cubemap(value, *, side=8):
    """A flat cubemap. Only its identity matters, except in the render test."""
    return Texture(
        np.full((6, side, side, 3), value, dtype=np.uint8),
        dim=2,
        size=(side, side, 6),
        generate_mipmaps=True,
    )


def _pbr_sphere(**material_params):
    """A sphere carrying a real MeshStandardMaterial, not an impostor."""
    return sphere(
        np.zeros((1, 3)),
        # white: on a metal the base color tints every reflection, and this
        # test only wants to know whether there is a reflection at all
        colors=(1, 1, 1),
        radii=4.0,
        phi=32,
        theta=32,
        impostor=False,
        material="standard",
        material_params=material_params or None,
    )


def _env_texture(material):
    """The Texture behind an env_map; pygfx wraps assignments in a TextureMap."""
    env_map = material.env_map
    return None if env_map is None else env_map.texture


def test_scene_set_skybox_replaces_the_env_map_it_assigned():
    """Swapping the skybox must move the materials it lit onto the new one."""
    first, second = _cubemap(255), _cubemap(128)
    scene = Scene(skybox=first)
    actor_ = _pbr_sphere()
    scene.add(actor_)
    assert _env_texture(actor_.material) is first

    scene.set_skybox(second)

    assert _env_texture(actor_.material) is second
    assert actor_.material in scene._auto_env_mapped


def test_scene_skybox_keeps_an_explicit_env_map_through_a_skybox_swap():
    skybox, own = _cubemap(255), _cubemap(10)
    scene = Scene(skybox=skybox)
    actor_ = _pbr_sphere()
    actor_.material.env_map = own
    scene.add(actor_)

    scene.set_skybox(_cubemap(128))

    assert _env_texture(actor_.material) is own
    assert actor_.material not in scene._auto_env_mapped


def test_scene_skybox_reaches_materials_nested_below_the_object_added():
    """Scene.add is handed the top of a subtree, not necessarily the mesh."""
    skybox = _cubemap(255)
    group = GfxGroup()
    actor_ = _pbr_sphere()
    group.add(actor_)

    Scene(skybox=skybox).add(group)

    assert _env_texture(actor_.material) is skybox


def test_scene_skybox_ignores_non_pbr_materials():
    """Image based lighting is a PBR feature; phong has no use for the cubemap."""
    scene = Scene(skybox=_cubemap(255))
    phong = sphere(np.zeros((1, 3)), radii=4.0, impostor=False, material="phong")

    scene.add(phong)

    assert _env_texture(phong.material) is None
    assert phong.material not in scene._auto_env_mapped


def test_scene_background_color_empties_the_env_map_bookkeeping():
    scene = Scene(skybox=_cubemap(255))
    actor_ = _pbr_sphere()
    scene.add(actor_)
    assert scene._auto_env_mapped

    scene.background = (0, 0, 0, 1)

    assert _env_texture(actor_.material) is None
    assert not scene._auto_env_mapped


def test_skybox_actually_lights_a_metal():
    """
    The reason the env map is assigned at all.

    A metal has no diffuse response, so with no image based lighting it renders
    black however bright the scene looks behind it.
    """

    def mean_of_sphere(env_map):
        actor_ = _pbr_sphere(metalness=1.0, roughness=0.3)
        if env_map is not None:
            actor_.material.env_map = env_map
        scene = Scene(skybox=_cubemap(255))
        scene.add(actor_)
        show_m = ShowManager(
            scene=scene,
            size=(128, 128),
            window_type="offscreen",
            camera_light=False,
        )
        show_m.screens[0].camera.show_object(actor_, scale=1.0)
        show_m.render()
        show_m.window.draw()
        image = show_m.snapshot(fname=None)[..., :3].astype(float)
        height, width = image.shape[:2]
        # the middle of the frame is all sphere
        return image[height // 3 : 2 * height // 3, width // 3 : 2 * width // 3].mean()

    lit = mean_of_sphere(None)  # the scene hands over its white cubemap
    unlit = mean_of_sphere(_cubemap(0))  # an explicit black one, left alone

    assert unlit < 10
    assert lit > 200


def draw_events(show_m):
    """
    Process queued canvas events and capture the frame.

    Parameters
    ----------
    show_m : ShowManager
        Manager whose canvas is drawn.

    Returns
    -------
    ndarray
        Rendered snapshot.
    """
    show_m.window._process_events()
    show_m.window.draw()
    return show_m.snapshot()


def pointer_event(show_m, event_type, x, y, *, button=0, buttons=()):
    """
    Submit a pointer event and draw.

    Parameters
    ----------
    show_m : ShowManager
        Manager receiving the event.
    event_type : str
        Pointer event type.
    x, y : float
        Logical pixel position.
    button : int, optional
        Button that triggered the event.
    buttons : tuple of int, optional
        Buttons held during the event.
    """
    show_m.window.submit_event(
        {
            "event_type": event_type,
            "x": x,
            "y": y,
            "button": button,
            "buttons": buttons,
            "modifiers": (),
            "ntouches": 0,
            "touches": {},
        }
    )
    show_m.window._process_events()
    show_m.window.draw()


def click_at(show_m, x, y):
    """
    Submit a pointer move and a left-button click.

    Parameters
    ----------
    show_m : ShowManager
        Manager receiving the events.
    x, y : float
        Logical pixel position.
    """
    pointer_event(show_m, "pointer_move", x, y)
    pointer_event(show_m, "pointer_down", x, y, button=1, buttons=(1,))
    pointer_event(show_m, "pointer_up", x, y, button=1)


def key_event(show_m, event_type, key, *, modifiers=()):
    """
    Submit a keyboard event and draw.

    Parameters
    ----------
    show_m : ShowManager
        Manager receiving the event.
    event_type : str
        Key press or release event type.
    key : str
        Key name.
    modifiers : tuple of str, optional
        Modifiers held during the event.
    """
    show_m.window.submit_event(
        {"event_type": event_type, "key": key, "modifiers": modifiers}
    )
    draw_events(show_m)


def loader_assert_arc_pixels(image, *, center, pixel_ratio=1, outer_radius=72):
    """
    Assert that the three undimmed arcs surround `center` at their radii.

    Parameters
    ----------
    image : ndarray
        Rendered snapshot.
    center : tuple of float
        Spinner center in logical pixels.
    pixel_ratio : float, optional
        Physical pixels per logical pixel.
    outer_radius : float, optional
        Outer arc radius in logical pixels.
    """
    rgb = image[..., :3]
    color_masks = (
        (rgb[..., 2] > 240) & (rgb[..., 0] < 20) & (rgb[..., 1] < 20),
        (rgb[..., 0] > 240) & (rgb[..., 1] < 20) & (rgb[..., 2] < 20),
        (rgb[..., 0] > 240) & (rgb[..., 1] > 240) & (rgb[..., 2] < 20),
    )
    for mask, multiplier in zip(color_masks, (1.0, 0.8, 0.6), strict=True):
        radius = outer_radius * multiplier
        y, x = np.nonzero(mask)
        assert len(x) > 10 * pixel_ratio
        distances = np.hypot(
            (x + 0.5) / pixel_ratio - center[0],
            (y + 0.5) / pixel_ratio - center[1],
        )
        assert np.all(distances > radius - 6)
        assert np.all(distances < radius + 2)


def test_loader_dims_canvas_blocks_input_and_restores(ui_context):
    """The loader dims every screen, blocks input, and leaves no trace when hidden."""
    scenes = [Scene(background=(0.2, 0.55, 0.3)), Scene(background=(0.6, 0.2, 0.45))]
    button = TextButton2D(label="Count", position=(30, 30), size=(120, 50))
    clicks = []
    button.on_clicked = clicks.append
    scenes[0].add(button)
    show_m = ShowManager(
        scene=scenes,
        screen_config=[1, 1],
        size=(640, 360),
        pixel_ratio=1,
        window_type="offscreen",
    )
    try:
        original = draw_events(show_m)
        show_m.show_loader()
        loading = draw_events(show_m)
        for y, x in ((8, 8), (8, 628), (350, 8), (350, 628)):
            assert np.all(loading[y, x, :3] < original[y, x, :3])
        loader_assert_arc_pixels(loading, center=(320, 180))

        click_at(show_m, 60, 55)
        assert clicks == []
        assert not any(screen.controller.enabled for screen in show_m.screens)

        show_m.hide_loader()
        np.testing.assert_array_equal(draw_events(show_m), original)
        assert all(screen.controller.enabled for screen in show_m.screens)
        click_at(show_m, 60, 55)
        assert clicks == [button]

        show_m.show_loader()
        show_m.window.set_logical_size(800, 400)
        loader_assert_arc_pixels(draw_events(show_m), center=(400, 200))
    finally:
        show_m.close()


def test_loader_textbox_shift_released_while_blocked(ui_context):
    """A Shift release swallowed by the loader does not leave the textbox shifted."""
    scene = Scene()
    textbox = TextBox2D(width=20, height=3, text="", position=(20, 20))
    scene.add(textbox)
    show_m = ShowManager(
        scene=scene, size=(400, 300), pixel_ratio=1, window_type="offscreen"
    )
    try:
        draw_events(show_m)
        x, y = textbox.text.get_position()
        click_at(show_m, x + 5, y + 5)
        assert textbox._has_focus

        key_event(show_m, "key_down", "Shift", modifiers=("Shift",))
        show_m.show_loader()
        key_event(show_m, "key_up", "Shift")
        show_m.hide_loader()

        key_event(show_m, "key_down", "a")
        key_event(show_m, "key_up", "a")
        assert textbox._message == "a"
        assert ui_context.active_ui is textbox.text
    finally:
        show_m.close()


def test_loader_hover_recovers_on_same_button(ui_context):
    """Hover cleared by the loader returns on the next move over the same button."""
    scene = Scene()
    button = TextButton2D(
        label="MMMM",
        position=(30, 30),
        size=(160, 60),
        states={"default": (1, 0, 0), "hover": (0, 1, 0), "pressed": (0, 0, 1)},
    )
    scene.add(button)
    show_m = ShowManager(
        scene=scene, size=(400, 300), pixel_ratio=1, window_type="offscreen"
    )
    try:
        draw_events(show_m)
        pointer_event(show_m, "pointer_move", 35, 35)
        hovered = draw_events(show_m)
        assert button.is_hovered
        np.testing.assert_array_equal(hovered[35, 35, :3], (0, 255, 0))

        show_m.show_loader()
        draw_events(show_m)
        show_m.hide_loader()
        assert not button.is_hovered

        pointer_event(show_m, "pointer_move", 36, 35)
        recovered = draw_events(show_m)
        assert button.is_hovered
        np.testing.assert_array_equal(recovered[35, 35], hovered[35, 35])
    finally:
        show_m.close()


def test_loader_press_without_move_blurs_textbox(ui_context):
    """A press right after the loader hides targets the button and blurs the textbox."""
    scene = Scene()
    textbox = TextBox2D(width=20, height=1, text="Value", position=(20, 20))
    button = TextButton2D(label="Go", position=(220, 30), size=(120, 50))
    clicks = []
    button.on_clicked = clicks.append
    scene.add(textbox, button)
    show_m = ShowManager(
        scene=scene, size=(400, 300), pixel_ratio=1, window_type="offscreen"
    )
    try:
        draw_events(show_m)
        x, y = textbox.text.get_position()
        click_at(show_m, x + 5, y + 5)
        assert textbox._has_focus

        pointer_event(show_m, "pointer_move", 260, 55)
        show_m.show_loader()
        draw_events(show_m)
        show_m.hide_loader()
        pointer_event(show_m, "pointer_down", 260, 55, button=1, buttons=(1,))
        pointer_event(show_m, "pointer_up", 260, 55, button=1)
        assert clicks == [button]
        assert not textbox._has_focus

        key_event(show_m, "key_down", "a")
        key_event(show_m, "key_up", "a")
        assert textbox._message == "Value"
    finally:
        show_m.close()


def test_loader_shown_from_click_restores_controller(ui_context):
    """A loader shown by a button click does not leave the camera controller off."""
    scene = Scene()
    button = TextButton2D(label="Load", position=(30, 30), size=(120, 50))
    scene.add(button)
    show_m = ShowManager(
        scene=scene, size=(400, 300), pixel_ratio=1, window_type="offscreen"
    )
    button.on_clicked = lambda _button: show_m.show_loader()
    try:
        draw_events(show_m)
        click_at(show_m, 60, 55)
        show_m.hide_loader()

        assert all(screen.controller.enabled for screen in show_m.screens)
    finally:
        show_m.close()


def test_loader_two_managers_use_own_canvas_size(ui_context):
    """Each manager centers its loader and draws UI with its own canvas size."""
    scene_b = Scene(background=(0, 0, 0))
    text = TextBlock2D(
        text="Hi", position=(10, 10), size=(120, 30), font_size=16, color=(1, 1, 1)
    )
    scene_b.add(text)
    managers = [
        ShowManager(
            scene=Scene(background=(0.4, 0.4, 0.4)),
            size=(400, 300),
            pixel_ratio=1,
            window_type="offscreen",
        ),
        ShowManager(
            scene=scene_b, size=(200, 100), pixel_ratio=1, window_type="offscreen"
        ),
    ]
    manager_a, manager_b = managers
    try:
        draw_events(manager_a)
        draw_events(manager_b)
        draw_events(manager_b)

        manager_a.show_loader(message="Preparing")
        loader_assert_arc_pixels(draw_events(manager_a), center=(200, 150))
        manager_b.show_loader()
        loader_assert_arc_pixels(
            draw_events(manager_b), center=(100, 50), outer_radius=25
        )
        loader_assert_arc_pixels(draw_events(manager_a), center=(200, 150))

        manager_b.hide_loader()
        text.message = "Hello there"
        draw_events(manager_a)
        image = draw_events(manager_b)
        rows = np.flatnonzero(np.all(image[..., :3] > 200, axis=-1).any(axis=1))
        assert rows.size > 0
        assert rows.min() >= 10
        assert rows.max() <= 40
    finally:
        for manager in managers:
            manager.close()


def test_show_managers_place_event_ui_with_own_canvas_size(ui_context):
    """UI moved by one window's events uses that window's canvas height."""
    scene_a = Scene()
    rect = Rectangle2D(size=(60, 30), position=(20, 20), color=(1, 0, 0))
    scene_a.add(rect)
    managers = [
        ShowManager(
            scene=scene_a, size=(400, 300), pixel_ratio=1, window_type="offscreen"
        ),
        ShowManager(size=(200, 100), pixel_ratio=1, window_type="offscreen"),
    ]
    manager_a, manager_b = managers
    manager_a.window.add_event_handler(
        lambda _event: rect.set_position((20, 40)), "key_down"
    )
    try:
        draw_events(manager_a)
        draw_events(manager_b)
        key_event(manager_a, "key_down", "x")
        image = draw_events(manager_a)
        red = (image[..., 0] > 240) & (image[..., 1] < 20) & (image[..., 2] < 20)
        rows = np.flatnonzero(red.any(axis=1))
        assert (rows.min(), rows.max()) == (40, 69)
    finally:
        for manager in managers:
            manager.close()


def test_show_managers_route_keys_to_own_focus(ui_context):
    """A key typed in one window never reaches a textbox focused in another."""
    scene_a = Scene()
    box = TextBox2D(width=20, height=3, text="Value", position=(20, 20))
    scene_a.add(box)
    managers = [
        ShowManager(
            scene=scene_a, size=(400, 300), pixel_ratio=1, window_type="offscreen"
        ),
        ShowManager(size=(200, 100), pixel_ratio=1, window_type="offscreen"),
    ]
    manager_a, manager_b = managers
    try:
        draw_events(manager_a)
        draw_events(manager_b)
        x, y = box.text.get_position()
        click_at(manager_a, x + 5, y + 5)
        assert box._has_focus

        key_event(manager_b, "key_down", "a")
        key_event(manager_b, "key_up", "a")
        assert box._message == "Value"

        key_event(manager_a, "key_down", "a")
        key_event(manager_a, "key_up", "a")
        assert box._message == "Valuea"
    finally:
        for manager in managers:
            manager.close()


def test_loader_show_hide_lifecycle(ui_context):
    """Loader callbacks are registered once, replaced on reuse, and cleaned up."""
    show_m = ShowManager(size=(320, 240), pixel_ratio=1, window_type="offscreen")
    try:
        show_m.hide_loader()
        assert not show_m.callbacks

        with pytest.raises(TypeError, match="message must be a string or None"):
            show_m.show_loader(message=1)
        assert not show_m.callbacks

        show_m.show_loader(message="First")
        names = set(show_m.callbacks)
        assert len(names) == 1
        show_m.show_loader(message="Second")
        assert set(show_m.callbacks) == names
        assert show_m._loader.message == "Second"

        show_m.hide_loader()
        show_m.hide_loader()
        assert not show_m.callbacks

        show_m.show_loader()
        show_m.close()
        assert not show_m.callbacks
        with pytest.raises(RuntimeError, match="cannot show loader on a closed canvas"):
            show_m.show_loader()
    finally:
        show_m.close()


def test_loader_set_enable_events_while_visible(ui_context):
    """Enabling events under a visible loader keeps input blocked until it hides."""
    scene = Scene()
    button = TextButton2D(label="Count", position=(20, 20), size=(100, 40))
    clicks = []
    button.on_clicked = clicks.append
    scene.add(button)
    show_m = ShowManager(
        scene=scene, size=(160, 120), pixel_ratio=1, window_type="offscreen"
    )
    try:
        draw_events(show_m)
        show_m.show_loader()
        show_m.set_enable_events(True)
        click_at(show_m, 50, 40)
        assert clicks == []
        assert not show_m.screens[0].controller.enabled

        show_m.hide_loader()
        assert show_m.screens[0].controller.enabled
        click_at(show_m, 50, 40)
        assert clicks == [button]

        show_m.show_loader()
        show_m.set_enable_events(False)
        show_m.hide_loader()
        assert not show_m.screens[0].controller.enabled
    finally:
        show_m.close()


def test_loader_stops_on_canvas_close_event(ui_context):
    """A close event from the canvas cancels the loader's animation callback."""
    show_m = ShowManager(size=(160, 120), pixel_ratio=1, window_type="offscreen")
    try:
        show_m.show_loader()
        assert show_m.callbacks

        show_m.window.submit_event({"event_type": "close"})
        show_m.window._process_events()
        assert not show_m.callbacks
    finally:
        show_m.close()


def test_loader_shown_during_drag_restores_controller(ui_context):
    """A loader shown mid-drag does not leave the camera controller off."""
    scene = Scene()
    scene.add(TextButton2D(label="Drag", position=(20, 20), size=(100, 40)))
    show_m = ShowManager(
        scene=scene, size=(160, 120), pixel_ratio=1, window_type="offscreen"
    )
    try:
        draw_events(show_m)
        pointer_event(show_m, "pointer_move", 50, 40)
        pointer_event(show_m, "pointer_down", 50, 40, button=1, buttons=(1,))
        assert not show_m.screens[0].controller.enabled

        show_m.show_loader()
        show_m.hide_loader()
        assert show_m.screens[0].controller.enabled
    finally:
        show_m.close()


@pytest.mark.skipif(not have_imgui_bundle, reason="Needs ImGui Bundle")
def test_loader_blocks_imgui_input(ui_context):
    """ImGui widgets ignore clicks while the loader is visible and resume afterwards."""
    imgui = imgui_bundle.imgui
    state = {"checked": False, "position": None}

    def draw_gui():
        """Draw one fixed ImGui window with a checkbox."""
        imgui.set_next_window_pos((10, 10))
        imgui.set_next_window_size((220, 120))
        imgui.begin(
            "Loader input regression",
            flags=imgui.WindowFlags_.no_saved_settings
            | imgui.WindowFlags_.no_resize
            | imgui.WindowFlags_.no_move,
        )
        _, state["checked"] = imgui.checkbox("Enabled", state["checked"])
        minimum = imgui.get_item_rect_min()
        maximum = imgui.get_item_rect_max()
        state["position"] = (
            (minimum.x + maximum.x) / 2,
            (minimum.y + maximum.y) / 2,
        )
        imgui.end()

    show_m = ShowManager(
        size=(320, 240),
        pixel_ratio=1,
        window_type="offscreen",
        imgui=True,
        imgui_draw_function=draw_gui,
    )
    try:
        draw_events(show_m)
        draw_events(show_m)
        x, y = state["position"]
        click_at(show_m, x, y)
        assert state["checked"]

        show_m.show_loader(message="Working")
        click_at(show_m, x, y)
        assert state["checked"]

        show_m.hide_loader()
        draw_events(show_m)
        click_at(show_m, x, y)
        assert not state["checked"]
    finally:
        show_m.close()


def _pointer(show_m, event_type, x, y, *, pressed, target=None):
    """
    Dispatch a left-button pointer event to the renderer.

    Parameters
    ----------
    show_m : ShowManager
        Manager whose renderer receives the event.
    event_type : str
        Pointer event type, e.g. ``"pointer_down"``.
    x, y : float
        Logical pixel position, origin top-left.
    pressed : bool
        True if the left button is held during the event.
    target : object, optional
        Event target.
    """
    show_m.renderer.dispatch_event(
        PointerEvent(
            x=x,
            y=y,
            type=event_type,
            button=1,
            buttons=(1,) if pressed else (),
            target=target,
        )
    )


def _drag(show_m, pixels):
    """
    Press at the first pixel, move through the rest and release at the last.

    Parameters
    ----------
    show_m : ShowManager
        Manager whose renderer receives the events.
    pixels : sequence of (float, float)
        Logical pixel positions, origin top-left.
    """
    _pointer(show_m, "pointer_down", *pixels[0], pressed=True)
    for x, y in pixels[1:]:
        _pointer(show_m, "pointer_move", x, y, pressed=True)
    _pointer(show_m, "pointer_up", *pixels[-1], pressed=False)


def _strokes(show_m, screen=0):
    """
    List the line actors in a screen's scene.

    Parameters
    ----------
    show_m : ShowManager
        Manager owning the screen.
    screen : int, optional
        Screen index.

    Returns
    -------
    list of Line
        Line actors found in the main scene.
    """
    main_scene = show_m.screens[screen].scene.main_scene
    return list(main_scene.iter(lambda obj: isinstance(obj, actor.Line)))


def _stroke_points(stroke):
    """
    Get the points drawn so far in a stroke.

    Parameters
    ----------
    stroke : Line
        Stroke actor created by drawing.

    Returns
    -------
    ndarray, shape (n, 3)
        Positions inside the stroke's draw range.
    """
    positions = stroke.geometry.positions
    return np.asarray(positions.data[: positions.draw_range[1]], dtype=float)


def _sphere_manager(**kwargs):
    """
    Build an offscreen manager looking at a sphere centered on the origin.

    Parameters
    ----------
    **kwargs : dict
        Extra ``ShowManager`` arguments.

    Returns
    -------
    ShowManager
        Manager with a drawn 200x100 window.
    """
    scene = Scene()
    scene.add(sphere(np.zeros((1, 3)), material="basic", impostor=False))
    show_m = ShowManager(
        scene=scene, size=(200, 100), window_type="offscreen", pixel_ratio=1, **kwargs
    )
    show_m.render()
    show_m.window.draw()
    return show_m


def _project_to_pixels(show_m, points, screen=0):
    """
    Project world points to logical window pixels, origin top-left.

    Parameters
    ----------
    show_m : ShowManager
        Manager owning the screen.
    points : ndarray, shape (N, 3)
        World positions.
    screen : int, optional
        Screen index.

    Returns
    -------
    ndarray, shape (N, 2)
        Pixel positions.
    """
    scr = show_m.screens[screen]
    x0, y0, width, height = scr.viewport.rect
    view = np.linalg.inv(scr.camera.world.matrix)
    homogeneous = np.c_[points, np.ones(len(points))]
    clip = homogeneous @ (scr.camera.projection_matrix @ view).T
    ndc = clip[:, :2] / clip[:, 3:4]
    return np.c_[
        x0 + (ndc[:, 0] + 1) / 2 * width,
        y0 + (1 - ndc[:, 1]) / 2 * height,
    ]


def test_drawing_toggle_and_camera_controller():
    """Drawing is off by default and owns the camera controller while on."""
    show_m = _sphere_manager()
    controller = show_m.screens[0].controller
    assert show_m.drawing_enabled is False
    assert controller.enabled

    show_m.enable_drawing()
    assert show_m.drawing_enabled is True
    assert not controller.enabled

    _drag(show_m, [(20, 20), (60, 40), (90, 30)])
    assert not controller.enabled

    show_m.disable_drawing()
    assert show_m.drawing_enabled is False
    assert controller.enabled


def test_drawing_stroke_follows_pointer_on_camera_facing_plane():
    """A drag becomes one LineActor on the plane through the scene center."""
    show_m = _sphere_manager()
    camera = show_m.screens[0].camera
    show_m.enable_drawing(color=(0, 1, 0), thickness=5)
    pixels = np.array([[20.0, 20.0], [60, 40], [90, 30], [150, 80]])

    _drag(show_m, pixels)

    (stroke,) = _strokes(show_m)
    points = _stroke_points(stroke)
    np.testing.assert_allclose(
        _project_to_pixels(show_m, points)[[0, -1]], pixels[[0, -1]], atol=1e-2
    )
    depth = (points - camera.world.position) @ camera.world.forward
    expected_depth = (0.0 - np.asarray(camera.world.position)) @ camera.world.forward
    np.testing.assert_allclose(depth, expected_depth, rtol=1e-4)
    np.testing.assert_allclose(stroke.material.color.rgb, (0, 1, 0), atol=1e-6)
    assert stroke.material.thickness == 5


def test_drawing_strokes_keep_depth_after_camera_orbit():
    """Earlier strokes do not move the plane later strokes are drawn on."""
    show_m = _sphere_manager()
    screen = show_m.screens[0]
    show_m.enable_drawing()
    _drag(show_m, [(10, 10), (190, 90)])

    screen.camera.show_object(screen.scene.main_scene, view_dir=(1, 1, -1))
    _drag(show_m, [(10, 90), (190, 10)])

    camera = screen.camera
    expected_depth = (0.0 - np.asarray(camera.world.position)) @ camera.world.forward
    points = _stroke_points(_strokes(show_m)[-1])
    depth = (points - camera.world.position) @ camera.world.forward
    np.testing.assert_allclose(depth, expected_depth, rtol=1e-4)
    assert len(_strokes(show_m)) == 2


def test_drawing_in_empty_scene_uses_plane_in_front_of_camera():
    """With nothing to bound, the stroke plane lies inside the camera's depth range."""
    show_m = ShowManager(
        scene=Scene(), size=(200, 100), window_type="offscreen", pixel_ratio=1
    )
    camera = show_m.screens[0].camera
    show_m.enable_drawing()

    _drag(show_m, [(20, 20), (150, 80)])

    (stroke,) = _strokes(show_m)
    points = _stroke_points(stroke)
    depth = (points - camera.world.position) @ camera.world.forward
    assert camera.near < depth[0] < camera.far
    np.testing.assert_allclose(depth, depth[0], rtol=1e-4)


def test_drawing_long_stroke_keeps_every_point_in_order():
    """A stroke longer than its initial buffer keeps all points and its bounds."""
    show_m = _sphere_manager()
    show_m.enable_drawing()
    pixels = np.array([[10.0 + i, 20.0 + i % 7] for i in range(150)])

    _drag(show_m, pixels)

    (stroke,) = _strokes(show_m)
    np.testing.assert_allclose(
        _project_to_pixels(show_m, _stroke_points(stroke)), pixels, atol=1e-2
    )
    bounds = stroke.get_bounding_box()
    points = _stroke_points(stroke)
    np.testing.assert_allclose(bounds[0], points.min(axis=0), atol=1e-5)
    np.testing.assert_allclose(bounds[1], points.max(axis=0), atol=1e-5)


def test_drawing_disabled_ignores_pointer_but_keeps_strokes():
    """No stroke is created while disabled; earlier strokes remain."""
    show_m = _sphere_manager()
    _drag(show_m, [(20, 20), (60, 40)])
    assert _strokes(show_m) == []

    show_m.enable_drawing()
    _drag(show_m, [(20, 20), (60, 40)])
    show_m.disable_drawing()
    _drag(show_m, [(30, 30), (80, 60)])

    assert len(_strokes(show_m)) == 1


def test_drawing_click_without_move_draws_nothing():
    """A press and release at one pixel leaves no stroke behind."""
    show_m = _sphere_manager()
    show_m.enable_drawing()

    _drag(show_m, [(50, 50)])

    assert _strokes(show_m) == []


def test_clear_drawing_removes_strokes():
    """clear_drawing removes every stroke and drawing stays enabled."""
    show_m = _sphere_manager()
    show_m.enable_drawing()
    _drag(show_m, [(20, 20), (60, 40)])
    _drag(show_m, [(30, 60), (80, 10)])
    assert len(_strokes(show_m)) == 2

    show_m.clear_drawing()

    assert _strokes(show_m) == []
    assert show_m.drawing_enabled
    _drag(show_m, [(20, 20), (60, 40)])
    assert len(_strokes(show_m)) == 1


def test_clear_drawing_skips_strokes_removed_from_the_scene():
    """A stroke already removed through the scene does not break clear_drawing."""
    show_m = _sphere_manager()
    show_m.enable_drawing()
    _drag(show_m, [(20, 20), (60, 40)])
    _drag(show_m, [(30, 60), (80, 10)])
    first, _ = _strokes(show_m)
    show_m.screens[0].scene.remove(first)

    show_m.clear_drawing()

    assert _strokes(show_m) == []


def test_drawing_stroke_goes_to_screen_under_pointer():
    """The stroke lands in the scene of the screen where the press happened."""
    show_m = ShowManager(screen_config=[2], window_type="offscreen")
    show_m.enable_drawing()
    x, y, width, height = show_m.screens[1].viewport.rect

    _drag(
        show_m,
        [(x + 0.2 * width, y + 0.2 * height), (x + 0.8 * width, y + 0.7 * height)],
    )

    assert len(_strokes(show_m, screen=1)) == 1
    assert _strokes(show_m, screen=0) == []


def test_drawing_ignores_press_on_hot_ui():
    """A press over a UI element drives the element and draws nothing."""
    show_m = _sphere_manager()
    rectangle = Rectangle2D(size=(50, 50), position=(0, 0))
    show_m.screens[0].scene.add(rectangle)
    show_m.enable_drawing()
    try:
        _pointer(show_m, "pointer_enter", 10, 90, pressed=False, target=rectangle.actor)
        _drag(show_m, [(10, 90), (30, 80)])
    finally:
        UIContext.hot_ui = None

    assert _strokes(show_m) == []


def test_drawing_pencil_icon_follows_pointer_while_enabled():
    """A pencil is drawn with its tip at the pointer, only while drawing."""
    show_m = ShowManager(
        scene=Scene(), size=(200, 100), window_type="offscreen", pixel_ratio=1
    )

    def render():
        show_m.render()
        show_m.window.draw()
        return show_m.snapshot(fname=None)[..., :3].astype(int)

    baseline = render()
    _pointer(show_m, "pointer_move", 150, 60, pressed=False)
    assert (render() == baseline).all()

    show_m.enable_drawing()
    _pointer(show_m, "pointer_move", 150, 60, pressed=False)
    rows, cols = np.nonzero((render() != baseline).any(axis=-1))
    assert rows.size > 0
    assert 148 <= cols.min() and cols.max() <= 150 + 30
    assert 60 - 30 <= rows.min() and rows.max() <= 62

    show_m.disable_drawing()
    assert (render() == baseline).all()


def test_drawing_stroke_is_visible_over_scene_objects():
    """A stroke through the sphere is drawn over it, not hidden behind it."""
    show_m = _sphere_manager()
    show_m.enable_drawing(color=(1, 0, 0), thickness=8)
    _drag(show_m, [(10, 50), (100, 50), (190, 50)])

    show_m.render()
    show_m.window.draw()
    image = show_m.snapshot(fname=None)

    assert tuple(image[50, 100, :3]) == (255, 0, 0)


def test_drawing_hides_the_os_pointer_of_a_glfw_window():
    """The OS pointer is hidden while the pencil shows and restored after."""
    show_m = ShowManager(size=(200, 100))
    try:
        if not isinstance(show_m.window, GlfwCanvas):
            pytest.skip("Needs a GLFW window")

        def pointer_mode():
            return glfw.get_input_mode(show_m.window._window, glfw.CURSOR)

        assert pointer_mode() == glfw.CURSOR_NORMAL

        show_m.enable_drawing()
        _pointer(show_m, "pointer_move", 100, 50, pressed=False)
        assert pointer_mode() == glfw.CURSOR_HIDDEN

        show_m.disable_drawing()
        assert pointer_mode() == glfw.CURSOR_NORMAL
    finally:
        show_m.close()


def test_drawing_pencil_color_applies_on_every_enable():
    """The pencil takes the color of the latest enable_drawing call."""
    show_m = ShowManager(
        scene=Scene(), size=(200, 100), window_type="offscreen", pixel_ratio=1
    )

    def render():
        show_m.render()
        show_m.window.draw()
        return show_m.snapshot(fname=None)[..., :3].astype(int)

    baseline = render()
    for pencil_color, channel in (("#00ff00", 1), ("#ff0000", 0)):
        show_m.enable_drawing(pencil_color=pencil_color)
        _pointer(show_m, "pointer_move", 150, 60, pressed=False)
        image = render()
        pencil = image[(image != baseline).any(axis=-1)]
        assert pencil.mean(axis=0).argmax() == channel


def test_drawing_keeps_camera_controller_off_across_loader():
    """Drawing owns the camera controller whatever order the loader is used in."""
    show_m = _sphere_manager()
    controller = show_m.screens[0].controller
    try:
        show_m.show_loader()
        show_m.enable_drawing()
        show_m.hide_loader()
        assert not controller.enabled

        show_m.show_loader()
        show_m.set_enable_events(True)
        show_m.hide_loader()
        assert not controller.enabled

        show_m.show_loader()
        show_m.disable_drawing()
        show_m.hide_loader()
        assert controller.enabled
    finally:
        show_m.close()


def test_drawing_loader_hidden_after_drawing_disabled_restores_controller():
    """Ending drawing under a visible loader re-enables the camera on hide."""
    show_m = _sphere_manager()
    try:
        show_m.enable_drawing()
        show_m.show_loader()
        show_m.disable_drawing()
        show_m.hide_loader()
        assert show_m.screens[0].controller.enabled
    finally:
        show_m.close()


@pytest.mark.parametrize("interrupt", ["events_off", "loader"])
def test_drawing_stroke_ends_when_input_is_interrupted(interrupt):
    """A blocked pointer-up must not leave a stroke following the pointer."""
    show_m = _sphere_manager()
    try:
        show_m.enable_drawing()
        _pointer(show_m, "pointer_down", 20, 20, pressed=True)
        _pointer(show_m, "pointer_move", 40, 30, pressed=True)
        if interrupt == "events_off":
            show_m.set_enable_events(False)
            show_m.set_enable_events(True)
        else:
            show_m.show_loader()
            show_m.hide_loader()
        (stroke,) = _strokes(show_m)
        n_points = len(_stroke_points(stroke))

        _pointer(show_m, "pointer_move", 80, 50, pressed=False)
        assert len(_stroke_points(stroke)) == n_points

        _drag(show_m, [(20, 60), (60, 70)])
        assert len(_strokes(show_m)) == 2
    finally:
        show_m.close()


def test_drawing_pencil_hides_when_events_are_disabled():
    """Disabling events removes the pencil icon, which is gated from then on."""
    show_m = ShowManager(
        scene=Scene(), size=(200, 100), window_type="offscreen", pixel_ratio=1
    )

    def render():
        show_m.render()
        show_m.window.draw()
        return show_m.snapshot(fname=None)[..., :3].astype(int)

    try:
        baseline = render()
        show_m.enable_drawing()
        _pointer(show_m, "pointer_move", 150, 60, pressed=False)
        assert (render() != baseline).any()

        show_m.set_enable_events(False)
        assert (render() == baseline).all()
    finally:
        show_m.close()
