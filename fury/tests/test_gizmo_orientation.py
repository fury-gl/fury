import numpy as np
import numpy.testing as npt
import pylinalg as la
import pytest

from fury.lib import PointerEvent
from fury.window import ShowManager

AXES = {
    "-X": (-1, 0, 0),
    "+X": (1, 0, 0),
    "-Y": (0, -1, 0),
    "+Y": (0, 1, 0),
    "-Z": (0, 0, -1),
    "+Z": (0, 0, 1),
}
XY = ["-X", "+X", "-Y", "+Y"]


def _add_gizmo(show_m, screen=0):
    show_m.show_axes_gizmo(screen=screen, size=30)
    disks = dict(zip(AXES, show_m._axes_helper.children[1::3], strict=True))
    return show_m._axes_helper_anchor, disks


def _click(show_m, disk):
    show_m.renderer.dispatch_event(
        PointerEvent(x=-1, y=-1, type="pointer_down", button=1, target=disk)
    )


def _assert_labels_match_camera(show_m, anchor, disks, screen, labels):
    """Each disk is drawn where its world axis appears to the screen camera."""
    show_m.render()
    show_m.window.draw()
    ui = screen.scene.ui_camera.camera_matrix
    center = la.vec_transform(anchor.world.position, ui)
    for label in labels:
        drawn = la.vec_transform(disks[label].world.position, ui) - center
        # View space: x right, y up, z towards the viewer. NDC depth grows away.
        seen = screen.camera.view_matrix[:3, :3] @ AXES[label]
        npt.assert_allclose(
            drawn[:2] * np.asarray(screen.size) / 2 / 30,
            seen[:2],
            atol=1e-4,
            err_msg=label,
        )
        if abs(seen[2]) > 1e-4:
            assert np.sign(drawn[2]) == -np.sign(seen[2]), label


def test_default_z_labels_match_camera():
    show_m = ShowManager(window_type="offscreen", size=(300, 300))
    anchor, disks = _add_gizmo(show_m)
    _assert_labels_match_camera(show_m, anchor, disks, show_m.screens[0], ["-Z", "+Z"])


def _orbit(screen):
    # What a mouse drag does: azimuth then elevation, in radians.
    screen.controller.rotate((0.6, 0.4), (0, 0, 300, 300))
    screen.controller.tick()


def _roll(screen):
    screen.camera.world.rotation = la.quat_from_axis_angle((0, 0, 1), 0.5)


@pytest.mark.parametrize("move", [_orbit, _roll])
def test_labels_follow_moved_camera(move):
    show_m = ShowManager(window_type="offscreen", size=(300, 300))
    anchor, disks = _add_gizmo(show_m)
    screen = show_m.screens[0]
    move(screen)
    for func, *_ in show_m._callbacks.values():
        func()
    _assert_labels_match_camera(show_m, anchor, disks, screen, XY)


def test_each_screen_gizmo_follows_its_own_camera():
    show_m = ShowManager(window_type="offscreen", size=(600, 300), screen_config=[1, 1])
    first = _add_gizmo(show_m, screen=0)
    second = _add_gizmo(show_m, screen=1)
    # The -Y view has no roll, so only the multi-screen bug can fail here.
    _click(show_m, first[1]["-Y"])
    _assert_labels_match_camera(show_m, *first, show_m.screens[0], XY)

    # Unlike a click, a drag updates the gizmos only through their callbacks.
    for screen in show_m.screens:
        _orbit(screen)
    for func, *_ in show_m._callbacks.values():
        func()
    for gizmo, screen in zip([first, second], show_m.screens, strict=True):
        _assert_labels_match_camera(show_m, *gizmo, screen, XY)
