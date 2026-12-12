import time

import numpy as np
import numpy.testing as npt
import pytest

import fury
from fury.actor.tests._helpers import (
    render_manager,
    render_snapshot,
    snapshot_mask,
)
from fury.motion import Animation, Timeline


def assert_not_equal(x, y):
    npt.assert_equal(np.any(np.not_equal(x, y)), True)


def test_timeline_playback_panel():
    tl = Timeline(playback_panel=True)

    assert tl.has_playback_panel is True
    assert tl.playback_panel.on_play.__self__ is tl
    assert tl.playback_panel.on_play.__func__ is tl.play.__func__
    assert tl.playback_panel.on_stop.__self__ is tl
    assert tl.playback_panel.on_stop.__func__ is tl.stop.__func__
    assert tl.playback_panel.on_pause.__self__ is tl
    assert tl.playback_panel.on_pause.__func__ is tl.pause.__func__


def assert_panel_state(tl, playing):
    """
    Assert the timeline, the panel and its button agree on the play state.

    Parameters
    ----------
    tl : Timeline
        Timeline with a playback panel.
    playing : bool
        Expected play state.
    """
    assert tl.playing is playing
    assert tl.playback_panel.playing is playing
    assert tl.playback_panel._play_pause_btn.toggled is playing


def test_timeline_playback_panel_sync():
    """Programmatic playback commands keep the panel and its button in sync."""
    tl = Timeline(playback_panel=True, length=10)
    assert_panel_state(tl, False)

    tl.play()
    assert_panel_state(tl, True)

    # The first click after programmatic playback pauses.
    tl.playback_panel._play_pause_btn.do_click()
    assert_panel_state(tl, False)

    tl.playback_panel._play_pause_btn.do_click()
    assert_panel_state(tl, True)

    tl.pause()
    assert_panel_state(tl, False)

    tl.restart()
    assert_panel_state(tl, True)

    tl.stop()
    assert_panel_state(tl, False)
    npt.assert_almost_equal(tl.playback_panel.current_time, 0)


def test_timeline_playback_panel_stop_button_after_play():
    """The panel stop button stops a timeline that was started programmatically."""
    tl = Timeline(playback_panel=True, length=10)
    tl.play()

    tl.playback_panel._stop_btn.do_click()

    assert_panel_state(tl, False)
    assert tl.stopped is True


def test_timeline_playback_panel_pauses_at_end_without_loop():
    """A non-looping timeline that reaches its end leaves the panel paused."""
    tl = Timeline(playback_panel=True, length=0.05, loop=False)
    tl.play()

    time.sleep(0.1)
    tl.update()

    assert_panel_state(tl, False)


def test_timeline_add_animation():
    tl = Timeline()
    anim = Animation()
    anim.set_position(0, np.array([0, 0, 0]))
    anim.set_position(5, np.array([1, 1, 1]))

    tl.add_animation(anim)
    tl.add_animation(anim)

    assert tl.animations == [anim]
    assert anim.timeline is tl
    assert tl.duration == 5


def test_timeline_add_pre_keyframed_child_to_attached_parent():
    parent = Animation()
    timeline = Timeline(animations=parent)

    child = Animation()
    child.set_position(0, [0, 0, 0])
    child.set_position(5, [1, 1, 1])

    parent.add_child_animation(child)

    assert child.timeline is timeline
    assert child.duration == 5
    assert parent.duration == 5
    assert timeline.duration == 5


def test_timeline_updates_duration_for_later_child_keyframes():
    parent = Animation()
    timeline = Timeline(animations=parent)

    child = Animation()
    parent.add_child_animation(child)

    assert child.timeline is timeline

    child.set_position(0, [0, 0, 0])
    child.set_position(5, [1, 1, 1])

    assert child.duration == 5
    assert parent.duration == 5
    assert timeline.duration == 5


def test_timeline_add_child_animations_as_batch():
    parent = Animation()
    timeline = Timeline(animations=parent, length=12)
    children = [Animation(), Animation()]
    children[0].set_position(0, [0, 0, 0])
    children[0].set_position(3, [1, 1, 1])
    children[1].set_position(0, [0, 0, 0])
    children[1].set_position(5, [1, 1, 1])

    parent.add_child_animation(children)

    assert parent.child_animations == children
    assert all(child.timeline is timeline for child in children)
    assert [child.duration for child in children] == [3, 5]
    assert parent.duration == 5
    assert timeline.duration == 12


def test_timeline_add_nested_child_animation_lists():
    parent = Animation()
    timeline = Timeline(animations=parent)
    c1, c2, c3 = Animation(), Animation(), Animation()
    c1.set_position(0, [0, 0, 0])
    c1.set_position(3, [1, 1, 1])
    c2.set_position(0, [0, 0, 0])
    c2.set_position(5, [1, 1, 1])
    c3.set_position(0, [0, 0, 0])
    c3.set_position(2, [1, 1, 1])

    parent.add_child_animation([[c1, [c2]], c3])

    assert parent.child_animations == [c1, c2, c3]
    assert all(child.timeline is timeline for child in [c1, c2, c3])
    assert [child.duration for child in [c1, c2, c3]] == [3, 5, 2]
    assert parent.duration == 5
    assert timeline.duration == 5


def test_grandchild_added_after_parent_timeline_updates_duration():
    root = Animation()
    timeline = Timeline(animations=root)
    mid = Animation()
    root.add_child_animation(mid)

    grandchild = Animation()
    mid.add_child_animation(grandchild)
    grandchild.set_position(0, [0, 0, 0])
    grandchild.set_position(8, [1, 1, 1])

    assert mid.timeline is timeline
    assert grandchild.timeline is timeline
    assert grandchild.duration == 8
    assert mid.duration == 8
    assert root.duration == 8
    assert timeline.duration == 8


def test_remove_animations_detaches_child_and_updates_timeline():
    parent = Animation()
    timeline = Timeline(animations=parent)

    child = Animation()
    child.set_position(0, [0, 0, 0])
    child.set_position(5, [1, 1, 1])
    parent.add_child_animation(child)

    assert parent.duration == 5
    assert timeline.duration == 5

    parent.remove_animations()

    assert parent.child_animations == []
    assert child.parent_animation is None
    assert child.timeline is None
    assert parent.duration == 0
    assert timeline.duration == 0

    child.set_position(10, [2, 2, 2])

    assert child.duration == 10
    assert parent.duration == 0
    assert timeline.duration == 0


def test_remove_animations_preserves_grandchild_parent_relationship():
    parent = Animation()
    timeline = Timeline(animations=parent)
    child = Animation()
    grandchild = Animation()
    grandchild.set_position(0, [0, 0, 0])
    grandchild.set_position(7, [1, 1, 1])
    child.add_child_animation(grandchild)
    parent.add_child_animation(child)

    assert parent.duration == 7
    assert timeline.duration == 7

    parent.remove_animations()

    assert parent.child_animations == []
    assert child.parent_animation is None
    assert child.timeline is None
    assert grandchild.parent_animation is child
    assert grandchild.timeline is None
    assert parent.duration == 0
    assert timeline.duration == 0


def test_timeline_with_animations_param():
    anim = Animation()
    anim.set_position(0, np.array([0, 0, 0]))
    anim.set_position(5, np.array([1, 1, 1]))

    anim2 = Animation()
    anim2.set_position(0, np.array([0, 0, 0]))
    anim2.set_position(8, np.array([1, 1, 1]))

    tl = Timeline(animations=[anim, anim2])

    assert tl.animations == [anim, anim2]
    assert tl.duration == 8


def test_timeline_fixed_length():
    anim = Animation()
    anim.set_position(0, np.array([0, 0, 0]))
    anim.set_position(12, np.array([1, 1, 1]))

    tl = Timeline(animations=anim, length=8)

    assert tl.duration == 8


def test_timeline_seek():
    tl = Timeline(length=10)

    tl.seek(5)
    npt.assert_almost_equal(tl.current_timestamp, 5)

    tl.seek(15)
    npt.assert_almost_equal(tl.current_timestamp, 10)

    tl.seek(-5)
    npt.assert_almost_equal(tl.current_timestamp, 0)


def test_timeline_seek_percent():
    tl = Timeline(length=10)

    tl.seek_percent(50)
    npt.assert_almost_equal(tl.current_timestamp, 5)


def test_timeline_playback():
    tl = Timeline(length=10)

    assert tl.stopped is True
    assert tl.paused is False
    assert tl.playing is False

    tl.play()
    assert tl.playing is True
    assert tl.stopped is False

    tl.pause()
    assert tl.paused is True
    assert tl.playing is False

    tl.stop()
    assert tl.stopped is True
    assert tl.paused is False
    npt.assert_almost_equal(tl.current_timestamp, 0)

    tl.seek(5)
    assert tl.paused is True


def test_timeline_pause_at_zero():
    tl = Timeline(length=10)

    tl.pause()
    assert tl.current_timestamp == 0
    assert tl.paused is True
    assert tl.stopped is False
    assert tl.playing is False

    tl.seek(5)
    tl.seek(0)
    assert tl.paused is True
    assert tl.stopped is False

    tl.play()
    assert tl.playing is True
    assert tl.paused is False
    tl.stop()
    assert tl.stopped is True
    assert tl.paused is False


def test_timeline_play_updates_time():
    tl = Timeline(length=10)

    tl.play()
    t_before = tl.current_timestamp
    time.sleep(0.01)
    t_after = tl.current_timestamp

    assert t_after > t_before
    assert tl.playing is True


def test_timeline_pause_freezes_time():
    tl = Timeline(length=10)

    tl.play()
    time.sleep(0.01)
    tl.pause()

    t_before = tl.current_timestamp
    time.sleep(0.01)
    t_after = tl.current_timestamp

    npt.assert_almost_equal(t_before, t_after)


def test_timeline_speed():
    tl = Timeline(length=10)

    assert tl.speed == 1.0

    tl.speed = 2.0
    assert tl.speed == 2.0

    tl.speed = 0
    assert tl.speed == 2.0


def test_timeline_restart():
    tl = Timeline(length=10)

    tl.seek(5)
    tl.restart()

    assert tl.current_timestamp < 0.1
    assert tl.playing is True


def test_timeline_update():
    updated_times = []
    anim = Animation()
    anim.add_update_callback(updated_times.append)
    anim.set_position(0, np.array([0, 0, 0]))
    anim.set_position(5, np.array([10, 10, 10]))
    tl = Timeline(animations=anim)

    tl.seek(2.5)
    tl.update(force=True)

    assert updated_times[-1] == 2.5


def test_timeline_add_and_remove_from_scene():
    scene = object()
    anim = Animation()
    tl = Timeline(animations=anim)

    tl.add_to_scene(scene)
    assert tl._scene is scene
    assert anim._scene is scene
    assert anim._added_to_scene is True

    tl.remove_from_scene(scene)

    assert tl._scene is None
    assert anim._added_to_scene is False


@pytest.mark.parametrize("loop", [False, True])
@pytest.mark.parametrize("speed", [0.5, 2.0])
@pytest.mark.parametrize("state", ["new", "playing", "paused", "stopped", "ended"])
def test_timeline_restart_resets_actor(loop, speed, state):
    """Restart resets the real playback clock and the rendered actor."""
    box = fury.actor.box(np.array([[0.0, 0.0, 0.0]]))
    reference = fury.actor.box(np.array([[0.0, 0.0, 0.0]]))
    reference.visible = False
    animation = Animation(actors=box, loop=False)
    animation.set_position(0, [-2, 0, 0])
    animation.set_position(10, [2, 0, 0])
    timeline = Timeline(animations=animation, loop=loop)
    timeline.speed = speed

    with render_manager(box, reference) as show_m:

        def compare_frame(position, position_tolerance):
            image = render_snapshot(show_m)
            box.visible = False
            reference.local.position = position
            reference.visible = True
            expected = render_snapshot(show_m)
            reference.visible = False
            box.visible = True

            bounds = []
            for frame in (image, expected):
                y, x = np.nonzero(snapshot_mask(frame))
                assert len(x)
                bounds.append([x.min(), x.max(), y.min(), y.max()])
            # Account for real elapsed time and pixel-boundary rounding.
            pixel_tolerance = np.ceil(position_tolerance * image.shape[1] / 8) + 1
            npt.assert_allclose(bounds[0], bounds[1], rtol=0, atol=pixel_tolerance)

        if state != "new":
            timeline.play()
            timeline.seek(3)
            timeline.update()
            if state == "paused":
                timeline.pause()
            elif state == "stopped":
                timeline.stop()
            elif state == "ended":
                timeline.seek(timeline.duration)
                timeline.update()
        time.sleep(0.01)

        before_restart = time.perf_counter()
        timeline.restart()
        assert timeline.playing
        timeline.pause()
        elapsed = time.perf_counter() - before_restart
        assert 0 <= timeline.current_timestamp <= elapsed * speed + 1e-6
        assert -2 - 1e-6 <= box.local.position[0] <= -2 + 0.4 * elapsed * speed + 1e-6
        npt.assert_array_equal(box.local.position[1:], [0, 0])
        compare_frame([-2, 0, 0], 0.4 * elapsed * speed)

        paused_time = timeline.current_timestamp
        paused_position = box.local.position[0]
        timeline.play()
        time.sleep(0.01)
        before_update = timeline.current_timestamp
        timeline.update()
        timeline.pause()
        after_update = timeline.current_timestamp
        assert after_update > paused_time
        assert box.local.position[0] > paused_position
        assert -2 + 0.4 * before_update - 1e-6 <= box.local.position[0]
        assert box.local.position[0] <= -2 + 0.4 * after_update + 1e-6
        compare_frame(
            [-2 + 0.4 * after_update, 0, 0], 0.4 * (after_update - before_update)
        )


def test_seek_while_playing_and_end():
    tl = Timeline(length=10, loop=False)
    tl.play()
    tl.seek(5)
    assert tl.playing
    assert 5 <= tl.current_timestamp < 6
    tl.seek(10)
    tl.update()
    assert tl.paused
    assert not tl.playing
    tl.play()
    assert tl.playing
    assert tl.current_timestamp < 1
