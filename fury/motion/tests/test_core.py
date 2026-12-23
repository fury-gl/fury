from unittest.mock import Mock, call

import numpy as np
import numpy.testing as npt
import pytest
from scipy.spatial import transform

from fury.actor import box
from fury.lib import PerspectiveCamera, linalg
from fury.motion import Animation, CameraAnimation
from fury.motion.helpers import compose_transform_matrix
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


def test_compose_transform_matrix():
    matrix = compose_transform_matrix(
        position=np.array([1, 2, 3]),
        rotation_quat=None,
        scale_factors=np.array([2, 3, 4]),
    )

    npt.assert_almost_equal(matrix[:3, 3], np.array([1, 2, 3]))
    npt.assert_almost_equal(np.diag(matrix)[:3], np.array([2, 3, 4]))

    rng = np.random.default_rng(1473)
    position = rng.uniform(-10, 10, 3)
    rotation_quat = rng.normal(size=4)
    rotation_quat /= np.linalg.norm(rotation_quat)
    scale_factors = rng.uniform(0.5, 3, 3)
    parent_quat = rng.normal(size=4)
    parent_quat /= np.linalg.norm(parent_quat)
    parent_matrix = linalg.mat_compose(
        rng.uniform(-10, 10, 3), parent_quat, rng.uniform(0.5, 3, 3)
    )

    matrix = compose_transform_matrix(
        position=position,
        rotation_quat=rotation_quat,
        scale_factors=scale_factors,
        parent_matrix=parent_matrix,
    )

    expected = parent_matrix @ linalg.mat_compose(
        position, rotation_quat, scale_factors
    )
    npt.assert_allclose(matrix, expected, rtol=1e-12, atol=1e-12)


def test_compose_transform_matrix_with_parent_rotation():
    parent = compose_transform_matrix(
        rotation_quat=transform.Rotation.from_euler("z", 90, degrees=True).as_quat()
    )
    matrix = compose_transform_matrix(
        position=np.array([1, 0, 0]), parent_matrix=parent
    )

    npt.assert_almost_equal(matrix[:3, 3], np.array([0, 1, 0]), decimal=6)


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


def test_position_evaluated_once_per_update(sample_actor):
    anim = Animation(actors=sample_actor)
    position = Mock(side_effect=lambda t: np.array([t, 0, 0]))
    anim.set_position_interpolator(position, is_evaluator=True)

    anim.update_animation(time=0)
    position.assert_called_once_with(0)

    events = []
    anim.add_update_callback(lambda p: events.append(("first", p[0])), prop="position")
    anim.add_update_callback(lambda p: events.append(("second", p[0])), prop="position")
    anim.add_update_callback(lambda t: events.append(("time", t)))
    for t in (1, 2, 2):
        anim.update_animation(time=t)
        npt.assert_allclose(sample_actor.local.matrix[:3, 3], [t, 0, 0])
        assert events == [("first", t), ("second", t), ("time", t)]
        events.clear()

    assert position.call_args_list == [call(0), call(1), call(2), call(2)]


@pytest.mark.parametrize(
    ("prop", "value"),
    [
        ("rotation", [0, 0, 90]),
        ("rotation", [0, 0, 1, 1]),
        ("scale", [2, 3, 4]),
        ("opacity", [[0.5]]),
        ("color", [[0.2, 0.4, 0.6, 0.8]]),
    ],
)
def test_callback_receives_raw_interpolated_value(sample_actor, prop, value):
    anim = Animation(actors=sample_actor)
    evaluator = Mock(return_value=np.array(value))
    anim.set_interpolator(prop, evaluator, is_evaluator=True)
    received = []
    anim.add_update_callback(received.append, prop=prop)

    anim.update_animation(time=1)

    evaluator.assert_called_once_with(1)
    npt.assert_array_equal(received, [value])
    if prop == "rotation":
        expected = transform.Rotation.from_euler("z", 90, degrees=True).as_matrix()
        npt.assert_allclose(sample_actor.local.matrix[:3, :3], expected, atol=1e-12)


@pytest.mark.parametrize("source", ["array", "list", "factory"])
def test_callback_preserves_value_from_shared_buffer(sample_actor, source):
    anim = Animation(actors=sample_actor)
    buffer = [0.0] * 3 if source == "list" else np.empty(3)

    def position(t):
        buffer[:] = [t, 2, 3]
        return buffer

    def color(t):
        buffer[:] = [0.1, 0.2, 0.3]
        return buffer

    evaluator = Mock(side_effect=position)
    if source == "factory":
        anim.set_position(0, [0, 0, 0])
        anim.set_position_interpolator(lambda keyframes: evaluator)
    else:
        anim.set_position_interpolator(evaluator, is_evaluator=True)
    anim.set_color_interpolator(color, is_evaluator=True)
    received = []
    anim.add_update_callback(lambda p: received.append(p.copy()), prop="position")

    anim.update_animation(time=1)

    evaluator.assert_called_once_with(1)
    npt.assert_array_equal(sample_actor.local.matrix[:3, 3], [1, 2, 3])
    assert isinstance(received[0], type(buffer))
    npt.assert_array_equal(received, [[1, 2, 3]])


def test_position_override_preserves_raw_callback_value(sample_actor):
    class ShiftedAnimation(Animation):
        def get_position(self, t):
            return super().get_position(t) + [10, 0, 0]

    anim = ShiftedAnimation(actors=sample_actor)
    position = Mock(side_effect=lambda t: np.array([t, 0, 0]))
    anim.set_position_interpolator(position, is_evaluator=True)
    received = []
    anim.add_update_callback(received.append, prop="position")

    anim.update_animation(time=1)

    npt.assert_array_equal(sample_actor.local.matrix[:3, 3], [11, 0, 0])
    npt.assert_array_equal(received, [[1, 0, 0]])
    position.assert_called_once_with(1)


def test_instance_position_getter_preserves_raw_callback_value(sample_actor):
    anim = Animation(actors=sample_actor)
    anim.set_position_interpolator(lambda t: np.array([t, 0, 0]), is_evaluator=True)
    anim.get_position = Mock(return_value=np.array([11, 0, 0]))
    received = []
    anim.add_update_callback(received.append, prop="position")

    anim.update_animation(time=1)

    anim.get_position.assert_called_once_with(1)
    npt.assert_array_equal(sample_actor.local.matrix[:3, 3], [11, 0, 0])
    npt.assert_array_equal(received, [[1, 0, 0]])


def test_instance_rotation_getter_preserves_raw_callback_value(sample_actor):
    anim = Animation(actors=sample_actor)
    anim.set_rotation_interpolator(lambda t: np.array([0, 0, t]), is_evaluator=True)
    anim.get_rotation = Mock(return_value=np.array([0, 0, 1, 0]))
    received = []
    anim.add_update_callback(received.append, prop="rotation")

    anim.update_animation(time=1)

    anim.get_rotation.assert_called_once_with(1, as_quat=True)
    npt.assert_allclose(sample_actor.local.matrix[:3, 0], [-1, 0, 0], atol=1e-12)
    npt.assert_array_equal(received, [[0, 0, 1]])


def test_rotation_override_preserves_raw_callback_value(sample_actor):
    class RotatingAnimation(Animation):
        def get_rotation(self, t, *, as_quat=False):
            assert as_quat
            return transform.Rotation.from_euler("z", 90 * t, degrees=True).as_quat()

    anim = RotatingAnimation(actors=sample_actor)
    rotation = Mock(side_effect=lambda t: np.array([0, 0, t]))
    anim.set_rotation_interpolator(rotation, is_evaluator=True)

    anim.update_animation(time=1)
    npt.assert_allclose(sample_actor.local.matrix[:3, 0], [0, 1, 0], atol=1e-12)
    rotation.assert_not_called()

    received = []
    anim.add_update_callback(received.append, prop="rotation")
    anim.update_animation(time=2)
    npt.assert_allclose(sample_actor.local.matrix[:3, 0], [-1, 0, 0], atol=1e-12)
    rotation.assert_called_once_with(2)
    npt.assert_array_equal(received, [[0, 0, 2]])


def test_callback_only_attributes_and_children(sample_actor):
    parent = Animation(length=2)
    child = Animation(actors=sample_actor)
    parent.set_position(0, [1, 0, 0])
    child.set_position(0, [0, 2, 0])
    parent.add_child_animation(child)
    temperature = Mock(side_effect=lambda t: 20 + t)
    unused = Mock()
    parent.set_interpolator("temperature", temperature, is_evaluator=True)
    parent.set_interpolator("unused", unused, is_evaluator=True)
    events = []
    parent.add_update_callback(events.append, prop="temperature")
    parent.add_update_callback(lambda t: events.append(("parent", t)))
    child.add_update_callback(
        lambda p: events.append(("child", p.tolist())), prop="position"
    )

    parent.update_animation(time=3)

    temperature.assert_called_once_with(1)
    unused.assert_not_called()
    assert events == [21, ("parent", 1), ("child", [0, 2, 0])]
    npt.assert_allclose(sample_actor.local.matrix[:3, 3], [1, 2, 0])


@pytest.mark.parametrize(
    ("time", "loop", "expected_times"),
    [(1, True, [1]), (3, True, [3, 1]), (3, False, [3, 2])],
)
def test_scene_evaluation_timestamps(sample_actor, time, loop, expected_times):
    anim = Animation(actors=sample_actor, length=2, loop=loop)
    visible = Mock(side_effect=lambda t: t <= 2)
    anim.set_interpolator("in_scene", visible, is_evaluator=True)
    anim.set_position_interpolator(lambda t: np.array([t, 0, 0]), is_evaluator=True)
    received = []
    anim.add_update_callback(received.append, prop="in_scene")

    anim.update_animation(time=time)

    assert visible.call_args_list == [call(t) for t in expected_times]
    assert received == [True]
    assert sample_actor.local.matrix[0, 3] == (1 if time == 1 else 0)


def test_hidden_animation_still_calls_property_callbacks(sample_actor):
    anim = Animation(actors=sample_actor, length=2, loop=False)
    anim.set_interpolator("in_scene", lambda t: t <= 2, is_evaluator=True)
    position = Mock(side_effect=lambda t: np.array([t, 0, 0]))
    anim.set_position_interpolator(position, is_evaluator=True)
    received = []
    anim.add_update_callback(received.append, prop="position")

    anim.update_animation(time=3)

    position.assert_called_once_with(2)
    npt.assert_array_equal(received, [[2, 0, 0]])
    npt.assert_array_equal(sample_actor.local.matrix, np.eye(4))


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
