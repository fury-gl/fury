import numpy as np
import numpy.testing as npt
import pytest
from scipy.spatial import transform

from fury.actor import box
from fury.lib import PerspectiveCamera
from fury.motion import Animation, CameraAnimation
from fury.motion.interpolator import (
    cubic_bezier_interpolator,
    cubic_spline_interpolator,
    linear_interpolator,
    spline_interpolator,
    step_interpolator,
)


@pytest.fixture
def sample_actor():
    return box(
        np.array([[0, 0, 0]]),
        colors=np.array([[1, 0, 0]]),
        scales=np.array([[1, 1, 1]]),
    )


def assert_not_equal(x, y):
    npt.assert_equal(np.any(np.not_equal(x, y)), True)


def test_animation_record_requires_show_manager():
    anim = Animation()

    with pytest.raises(RuntimeError, match="ShowManager"):
        anim.record("animation.mp4")


def test_animation_creation(sample_actor):
    anim = Animation()

    anim.add(sample_actor)
    assert sample_actor in anim.actors
    assert sample_actor not in anim.static_actors

    anim.add_static_actor(sample_actor)
    assert sample_actor in anim.static_actors

    anim2 = Animation(actors=sample_actor)
    assert sample_actor in anim2.actors

    anim_main = Animation()
    anim_main.add_child_animation(anim)
    assert anim in anim_main.child_animations


def test_animation_keyframes():
    anim = Animation()

    anim.set_position(0, np.array([0, 0, 0]))
    anim.set_position(3, np.array([2, 2, 2]))
    anim.set_position(5, np.array([3, 15, 2]))
    anim.set_position(7, np.array([4, 2, 20]))

    npt.assert_almost_equal(anim.get_position(0), np.array([0, 0, 0]))
    npt.assert_almost_equal(anim.get_position(7), np.array([4, 2, 20]))

    anim.set_position(0, np.array([1, 1, 1]))
    npt.assert_almost_equal(anim.get_position(0), np.array([1, 1, 1]))

    anim.set_opacity(0, 0.0)
    anim.set_opacity(7, 1.0)
    npt.assert_almost_equal(anim.get_opacity(0), 0.0)
    npt.assert_almost_equal(anim.get_opacity(7), 1.0)

    anim.set_rotation(0, np.array([90, 0, 0]))
    anim.set_rotation(7, np.array([0, 180, 0]))

    anim.set_scale(0, np.array([1, 1, 1]))
    anim.set_scale(7, np.array([5, 5, 5]))
    npt.assert_almost_equal(anim.get_scale(0), np.array([1, 1, 1]))
    npt.assert_almost_equal(anim.get_scale(7), np.array([5, 5, 5]))

    anim.set_color(0, np.array([1, 0, 1]))
    anim.set_color(7, np.array([0.2, 0.2, 0.5]))


def test_animation_set_keyframes_batches_finalization():
    bulk = Animation()
    repeated = Animation()
    bulk_updates = []
    repeated_updates = []
    bulk.add_update_callback(bulk_updates.append)
    repeated.add_update_callback(repeated_updates.append)
    keys = {3: [3, 0, 0], 0: [0, 0, 0], 2: [2, 0, 0]}

    bulk.set_keyframes("position", keys)
    for timestamp, value in keys.items():
        repeated.set_keyframe("position", timestamp, value)

    for timestamp in (0, 1, 2, 3):
        npt.assert_almost_equal(
            bulk.get_position(timestamp), repeated.get_position(timestamp)
        )
    assert bulk._max_timestamp == bulk.duration == 3
    assert len(bulk_updates) == 1
    assert len(repeated_updates) == len(keys)

    bulk.set_keyframe("position", 3, [30, 0, 0])
    npt.assert_almost_equal(bulk.get_position(3), [30, 0, 0])
    assert bulk._max_timestamp == bulk.duration == 3


def test_animation_set_keyframes_empty_is_noop():
    anim = Animation()
    updates = []
    anim.add_update_callback(updates.append)

    anim.set_keyframes("position", {})

    assert anim.get_keyframes(attrib="position") == {}
    assert anim._max_timestamp == anim.duration == 0
    assert anim.current_timestamp == 0
    assert updates == []


def test_animation_set_keyframes_dict_metadata_matches_individual_keys():
    keys = {
        0: {"value": [0, 0, 0], "out_cp": [0, 3, 0]},
        2: {"value": [2, 0, 0], "in_cp": [2, 3, 0]},
    }
    bulk = Animation()
    individual = Animation()
    bulk.set_position_interpolator(cubic_bezier_interpolator)
    individual.set_position_interpolator(cubic_bezier_interpolator)

    bulk.set_keyframes("position", keys)
    for timestamp, keyframe in keys.items():
        individual.set_keyframe("position", timestamp, **keyframe)

    npt.assert_almost_equal(bulk.get_position(1), individual.get_position(1))
    npt.assert_almost_equal(bulk.get_position(1), [1, 2.25, 0])
    assert keys[0]["out_cp"] == [0, 3, 0]


def test_animation_interpolators():
    anim = Animation()

    anim.set_position(0, np.array([0, 0, 0]))
    anim.set_position(3, np.array([2, 1, 10]))
    anim.set_position(5, np.array([3, 2, 15]))
    anim.set_position(7, np.array([4, 2, 20]))

    anim.set_position_interpolator(linear_interpolator)
    npt.assert_almost_equal(anim.get_position(0), np.array([0, 0, 0]))
    npt.assert_almost_equal(anim.get_position(7), np.array([4, 2, 20]))

    anim.set_position_interpolator(cubic_bezier_interpolator)
    anim.set_position_interpolator(step_interpolator)
    anim.set_position_interpolator(cubic_spline_interpolator)
    anim.set_position_interpolator(spline_interpolator, degree=2)

    anim.set_rotation(0, np.array([0, 0, 0]))
    anim.set_rotation(7, np.array([90, 0, 0]))
    anim.set_rotation_interpolator(step_interpolator)

    anim.set_scale(0, np.array([1, 1, 1]))
    anim.set_scale(7, np.array([2, 2, 2]))
    anim.set_scale_interpolator(linear_interpolator)

    anim.set_opacity(0, 0.0)
    anim.set_opacity(7, 1.0)
    anim.set_opacity_interpolator(step_interpolator)

    anim.set_color(0, np.array([1, 0, 0]))
    anim.set_color(7, np.array([0, 1, 0]))
    anim.set_color_interpolator(linear_interpolator)


def test_animation_update_applies_pygfx_actor_state(sample_actor):
    anim = Animation(actors=sample_actor)

    anim.set_position(0, np.array([0, 0, 0]))
    anim.set_position(2, np.array([10, 10, 10]))
    anim.set_scale(0, np.array([1, 1, 1]))
    anim.set_scale(2, np.array([2, 2, 2]))
    anim.set_opacity(0, 0.0)
    anim.set_opacity(2, 1.0)
    anim.set_color(0, np.array([1, 0, 0]))
    anim.set_color(2, np.array([0, 1, 0]))

    anim.update_animation(time=1)

    npt.assert_almost_equal(sample_actor.local.matrix[:3, 3], np.array([5, 5, 5]))
    npt.assert_almost_equal(
        np.diag(sample_actor.local.matrix)[:3], np.array([1.5, 1.5, 1.5])
    )
    npt.assert_almost_equal(sample_actor.material.opacity, 0.5)
    colors = sample_actor.geometry.colors.data[:, :3]
    npt.assert_almost_equal(colors, np.repeat([[0.5, 0.5, 0.0]], len(colors), axis=0))


def test_animation_duration():
    anim = Animation()

    anim.set_position(0, np.array([0, 0, 0]))
    anim.set_position(5, np.array([1, 1, 1]))
    anim.set_scale(0, np.array([1, 1, 1]))
    anim.set_scale(10, np.array([2, 2, 2]))

    anim.update_duration()
    assert anim.duration == 10

    anim2 = Animation(length=20)
    anim2.set_position(0, np.array([0, 0, 0]))
    anim2.set_position(5, np.array([1, 1, 1]))
    anim2.update_duration()
    assert anim2.duration == 20


def test_animation_loop():
    anim = Animation(loop=True)
    assert anim.loop is True

    anim.loop = False
    assert anim.loop is False


def test_animation_child_animations_inherit_parent_transform(sample_actor):
    from fury.actor import box

    parent_actor = sample_actor
    child_actor = box(
        np.array([[0, 0, 0]]),
        colors=np.array([[0, 1, 0]]),
        scales=np.array([[1, 1, 1]]),
    )
    parent = Animation(actors=parent_actor)
    child = Animation(actors=child_actor)

    parent.set_position(0, np.array([1, 2, 3]))
    parent.set_rotation(0, np.array([0, 0, 90]))
    child.set_position(0, np.array([4, 0, 0]))
    parent.add_child_animation(child)

    parent.update_animation(time=0)

    npt.assert_almost_equal(child_actor.local.matrix[:3, 3], np.array([1, 6, 3]))


def test_animation_callbacks():
    anim = Animation()
    callback_values = []

    def test_callback(t):
        callback_values.append(t)

    anim.add_update_callback(test_callback)

    anim.update_animation(time=0)
    anim.update_animation(time=1)
    anim.update_animation(time=2)

    assert callback_values == [0, 1, 2]


@pytest.mark.parametrize("with_callbacks", [False, True])
def test_shared_transform_buffer(sample_actor, with_callbacks):
    anim = Animation(actors=sample_actor)
    position_times = []
    scale_times = []
    positions = []
    scales = []
    buffer = np.empty(3)

    def position(t):
        position_times.append(t)
        buffer[:] = [t, 0, 0]
        return buffer

    def scale(t):
        scale_times.append(t)
        buffer[:] = [2, 3, 4]
        return buffer

    anim.set_position_interpolator(position, is_evaluator=True)
    anim.set_scale_interpolator(scale, is_evaluator=True)
    if with_callbacks:
        anim.add_update_callback(positions.append, prop="position")
        anim.add_update_callback(scales.append, prop="scale")

    for t in (1, 2):
        anim.update_animation(time=t)
        matrix = sample_actor.local.matrix
        npt.assert_array_equal(matrix[:3, 3], [t, 0, 0])
        npt.assert_array_equal(np.diag(matrix)[:3], [2, 3, 4])

    assert position_times == scale_times == [1, 2]
    if with_callbacks:
        npt.assert_array_equal(positions, [[1, 0, 0], [2, 0, 0]])
        npt.assert_array_equal(scales, [[2, 3, 4], [2, 3, 4]])


def test_opacity_callback_preserves_nested_value(sample_actor):
    anim = Animation(actors=sample_actor)
    buffer = [[]]
    received = []

    def opacity(t):
        buffer[0][:] = [0.25]
        return buffer

    def color(t):
        buffer[0][:] = [0.75, 0, 0]
        return buffer

    anim.set_opacity_interpolator(opacity, is_evaluator=True)
    anim.set_color_interpolator(color, is_evaluator=True)
    anim.add_update_callback(received.append, prop="opacity")
    anim.update_animation(time=1)

    assert sample_actor.material.opacity == 0.25
    assert received == [[[0.25]]]


@pytest.mark.parametrize(
    "value", [[0, 0, 90], [[0, 0, 90]], [0, 0, 1, 1], [[0, 0, 1, 1]]]
)
def test_rotation_callback_receives_raw_value(sample_actor, value):
    anim = Animation(actors=sample_actor)
    times = []
    received = []

    def rotation(t):
        times.append(t)
        return np.array(value)

    anim.set_rotation_interpolator(rotation, is_evaluator=True)
    anim.add_update_callback(received.append, prop="rotation")
    anim.update_animation(time=1)

    assert times == [1]
    npt.assert_array_equal(received, [value])
    npt.assert_allclose(sample_actor.local.matrix[:3, 0], [0, 1, 0], atol=1e-12)
    assert anim.get_rotation(1, as_quat=True).shape == (4,)
    npt.assert_allclose(np.ravel(anim.get_rotation(1)), [0, 0, 90], atol=1e-12)


def test_callback_only_attribute():
    anim = Animation()
    received = []
    anim.set_interpolator("temperature", lambda t: 20 + t, is_evaluator=True)
    anim.add_update_callback(received.append, prop="temperature")
    anim.update_animation(time=1)

    assert received == [21]


def test_rotation_override_preserves_raw_callback_value(sample_actor):
    class RotatingAnimation(Animation):
        def get_rotation(self, t, *, as_quat=False):
            assert as_quat
            return transform.Rotation.from_euler("z", 90 * t, degrees=True).as_quat()

    anim = RotatingAnimation(actors=sample_actor)
    received = []
    anim.set_rotation_interpolator(lambda t: np.array([0, 0, t]), is_evaluator=True)
    anim.add_update_callback(received.append, prop="rotation")
    anim.update_animation(time=1)

    npt.assert_allclose(sample_actor.local.matrix[:3, 0], [0, 1, 0], atol=1e-12)
    npt.assert_array_equal(received, [[0, 0, 1]])


def test_camera_animation_position():
    camera = PerspectiveCamera()
    anim = CameraAnimation(camera=camera)

    assert anim.camera is camera

    anim.set_position(0, np.array([1, 2, 3]))
    anim.set_position(2, np.array([3, 2, 1]))
    anim.update_animation(time=1)

    npt.assert_almost_equal(camera.local.position, np.array([2, 2, 2]))


def test_camera_animation_focal_and_view_up():
    camera = PerspectiveCamera()
    anim = CameraAnimation(camera=camera)

    anim.set_position(0, np.array([0, 0, 10]))
    anim.set_focal(0, np.array([0, 0, 0]))
    anim.set_focal(2, np.array([2, 0, 0]))
    anim.set_view_up(0, np.array([0, 1, 0]))
    anim.set_view_up(2, np.array([0, 0, 1]))

    anim.update_animation(time=1)

    npt.assert_almost_equal(camera.local.position, np.array([0, 0, 10]))
    expected_up = np.array([0, 0.5, 0.5])
    expected_up = expected_up / np.linalg.norm(expected_up)
    npt.assert_almost_equal(camera.local.reference_up, expected_up)


def test_camera_animation_rotation():
    camera = PerspectiveCamera()
    anim = CameraAnimation(camera=camera)

    anim.set_position(0, np.array([1, 2, 3]))
    anim.set_rotation(0, np.array([0, 0, 90]))
    anim.update_animation(time=0)

    expected = transform.Rotation.from_euler(
        "zxy", np.array([90, 0, 0]), degrees=True
    ).as_matrix()
    npt.assert_almost_equal(camera.local.matrix[:3, :3], expected, decimal=6)
    npt.assert_almost_equal(camera.local.matrix[:3, 3], np.array([1, 2, 3]))


def test_camera_animation_without_camera_is_noop():
    anim = CameraAnimation()

    anim.set_position(0, np.array([1, 2, 3]))
    anim.update_animation(time=0)

    npt.assert_almost_equal(anim.current_timestamp, 0)


def test_camera_animation_update_before_add_to_scene():
    camera = PerspectiveCamera()
    anim = CameraAnimation(camera=camera)

    anim.set_position(0, np.array([1, 2, 3]))
    anim.update_animation()

    assert anim.current_timestamp < 1
