"""Test for components module."""

import contextlib
import logging
from os.path import join as pjoin
import warnings

import numpy as np
import numpy.testing as npt
import pytest

from fury import ui, window
from fury.colormap import hsv2rgb, rgb2hsv
from fury.data import DATA_DIR, read_viz_icons
from fury.io import load_image, save_image
from fury.lib import KeyboardEvent, PointerEvent
from fury.testing import VisualTest
from fury.ui.context import UIContext
from fury.ui.helpers import Anchor


def test_textured_button_2d_initialization():
    """Test TexturedButton2D initialization and texture loading."""
    states = {
        "default": read_viz_icons(fname="play.png"),
        "hover": read_viz_icons(fname="pause.png"),
        "pressed": read_viz_icons(fname="square.png"),
    }

    button_size = (50, 50)
    button_pos = (100, 100)

    button = ui.TexturedButton2D(states=states, position=button_pos, size=button_size)

    npt.assert_equal(button.size, button_size)
    npt.assert_array_equal(
        button.get_position(x_anchor=Anchor.LEFT, y_anchor=Anchor.TOP), button_pos
    )
    assert "default" in button.texture_map
    assert "hover" in button.texture_map
    assert button.child is not None


def test_textured_button_state_updates():
    """Test if TexturedButton2D updates its visual state on interaction."""
    states = {
        "default": read_viz_icons(fname="play.png"),
        "hover": read_viz_icons(fname="pause.png"),
    }

    button = ui.TexturedButton2D(states=states, size=(40, 40))
    button.update_visual_state()
    initial_tex = button.child.actor.material.map

    button.is_hovered = True
    button.update_visual_state()
    hover_tex = button.child.actor.material.map

    assert initial_tex != hover_tex


def test_text_button_2d_initialization_default():
    """Test TextButton2D with default states and labels."""
    label = "Click Me"
    button = ui.TextButton2D(label=label, size=(120, 50))

    npt.assert_equal(button.default_label, label)
    assert isinstance(button.child, ui.TextBlock2D)
    npt.assert_equal(button.child.message, label)

    npt.assert_equal(button.child.background.size, (120, 50))


def test_text_button_2d_custom_states():
    """Test TextButton2D with complex state dictionary (text + color)."""
    custom_states = {
        "default": {"text": "Idle", "color": (1, 1, 1)},
        "hover": {"text": "Hovering...", "color": (0, 1, 0)},
        "pressed": {"text": "Clicked!", "color": (1, 0, 0)},
    }

    button = ui.TextButton2D(label="Default", states=custom_states)

    button.update_visual_state()
    npt.assert_equal(button.child.message, "Idle")
    npt.assert_array_almost_equal(button.child.background.color, (1, 1, 1))

    button.is_hovered = True
    button.update_visual_state()
    npt.assert_equal(button.child.message, "Hovering...")
    npt.assert_array_almost_equal(button.child.background.color, (0, 1, 0))

    button.is_pressed = True
    button.update_visual_state()
    npt.assert_equal(button.child.message, "Clicked!")
    npt.assert_array_almost_equal(button.child.background.color, (1, 0, 0))


def test_text_button_2d_visual_snapshot():
    """Visual test to ensure TextButton2D background color renders."""
    rect_color = (0.0, 0.0, 1.0)
    states = {"default": rect_color}

    button = ui.TextButton2D(
        label="BlueBtn", states=states, size=(100, 50), position=(50, 50)
    )

    scene = window.Scene()
    scene.add(button)
    button.update_visual_state()

    arr = window.snapshot(scene=scene, fname=None, return_array=True)
    report = window.analyze_snapshot(arr, find_objects=True)
    assert report.objects >= 1

    mean_colors = np.mean(arr.reshape(-1, arr.shape[2]), axis=0)
    assert mean_colors[2] > mean_colors[0]
    assert mean_colors[2] > mean_colors[1]


def test_text_button_resize():
    """Test if resizing the button resizes the internal TextBlock."""
    button = ui.TextButton2D(label="ResizeTest", size=(100, 40))
    new_size = (200, 80)

    button.resize(new_size)

    npt.assert_equal(button.size, new_size)
    npt.assert_equal(button.child.background.size, new_size)


def test_line_slider_2d_functional_initialization():
    """Test property assignment and initial state calculation."""
    slider = ui.LineSlider2D(
        initial_value=25,
        min_value=0,
        max_value=100,
        length=250,
        orientation="horizontal",
        shape="square",
        handle_side=30,
    )

    #
    npt.assert_equal(slider.value, 25)
    npt.assert_almost_equal(slider.ratio, 0.25)
    npt.assert_equal(slider.shape, "square")
    npt.assert_equal(slider.orientation, "horizontal")

    assert isinstance(slider.handle, ui.Rectangle2D)
    npt.assert_equal(slider.handle.size, (30, 30))


def test_line_slider_2d_programmatic_clamping():
    """Verify that the value/ratio setters strictly enforce bounds."""
    slider = ui.LineSlider2D(min_value=0, max_value=10, initial_value=5)

    slider.value = 15
    npt.assert_equal(slider.value, 10)
    npt.assert_equal(slider.ratio, 1.0)

    slider.value = -5
    npt.assert_equal(slider.value, 0)
    npt.assert_equal(slider.ratio, 0.0)

    slider.ratio = 2.0
    npt.assert_equal(slider.ratio, 1.0)
    npt.assert_equal(slider.value, 10)


def test_line_slider_2d_synchronization():
    """Test if changing ratio updates value and vice versa."""
    slider = ui.LineSlider2D(min_value=100, max_value=200)

    slider.ratio = 0.5
    npt.assert_equal(slider.value, 150)

    slider.value = 110
    npt.assert_almost_equal(slider.ratio, 0.1)


def test_line_slider_2d_layout_logic():
    """Verify programmatic size and actor placement logic."""
    length = 300
    line_w = 10
    slider = ui.LineSlider2D(length=length, line_width=line_w, orientation="vertical")

    size = slider._get_size()

    npt.assert_equal(size[1], length)

    assert size[0] >= line_w

    slider.ratio = 0.0
    pos_start = slider.handle.get_position().copy()
    slider.ratio = 1.0
    pos_end = slider.handle.get_position().copy()

    assert pos_start[1] != pos_end[1]


def test_line_slider_2d_preserves_internal_z_order():
    """Test slider restores child z-order after parent z-order changes."""
    slider = ui.LineSlider2D(z_order=2)

    npt.assert_equal(slider.track.z_order, 2)
    npt.assert_equal(slider.handle.z_order, 3)
    npt.assert_equal(slider.text.z_order, 4)

    slider.z_order = 10
    npt.assert_equal(slider.track.z_order, 10)
    npt.assert_equal(slider.handle.z_order, 10)
    npt.assert_equal(slider.text.z_order, 10)

    slider.set_position((50, 50))
    npt.assert_equal(slider.track.z_order, 10)
    npt.assert_equal(slider.handle.z_order, 11)
    npt.assert_equal(slider.text.z_order, 12)


def test_line_slider_2d_text_formatting():
    """Test the template system for programmatic text updates."""
    custom_template = "Value: {value:.2f}"
    slider = ui.LineSlider2D(initial_value=5.678, text_template=custom_template)

    assert slider.text.message == "Value: 5.68"

    slider.value = 1.234
    assert slider.text.message == "Value: 1.23"


def test_line_slider_2d_callback_logic():
    """Test that setting values triggers the correct programmatic hooks."""
    slider = ui.LineSlider2D(initial_value=0)

    hooks_triggered = {"value_changed": False}

    def v_callback(u):
        hooks_triggered["value_changed"] = True

    slider.on_value_changed = v_callback

    slider.value = 10
    assert hooks_triggered["value_changed"] is True


def test_line_slider_2d_visibility_propagation():
    """
    Test if setting visibility on the parent propagates to sub-
    components.
    """
    slider = ui.LineSlider2D()

    slider.set_visibility(False)
    for actor in slider._get_actors():
        assert actor.visible is False

    slider.set_visibility(True)
    for actor in slider._get_actors():
        assert actor.visible is True


def test_playback_panel_functional_init():
    """Test PlaybackPanel initialization and default states."""
    panel_width = 800
    playback = ui.PlaybackPanel(width=panel_width, loop=True)

    npt.assert_equal(playback._width, panel_width)
    npt.assert_equal(playback._get_size(), np.array([panel_width, 55]))

    assert playback._loop is True
    assert playback._playing is False
    npt.assert_equal(playback.speed, 1.0)
    npt.assert_equal(playback.current_time, 0)
    assert playback.current_time_str == "00:00.00"


def test_playback_panel_state_commands():
    """Test programmatic play, pause, stop, and loop commands."""
    playback = ui.PlaybackPanel()

    playback.play()
    assert playback._playing is True
    assert playback._play_pause_btn.toggled is True

    playback.pause()
    assert playback._playing is False
    assert playback._play_pause_btn.toggled is False

    playback.current_time = 50
    playback.play()
    playback.stop()
    assert playback._playing is False
    npt.assert_equal(playback.current_time, 0)

    playback.play_once()
    assert playback._loop is False
    assert playback._loop_btn.toggled is False

    playback.loop()
    assert playback._loop is True
    assert playback._loop_btn.toggled is True


def test_playback_panel_playing_setter_does_not_fire_callbacks():
    """Setting the play state updates the panel without invoking callbacks."""
    playback = ui.PlaybackPanel()
    fired = []
    playback.on_play = lambda: fired.append("play")
    playback.on_pause = lambda: fired.append("pause")
    playback.on_stop = lambda: fired.append("stop")

    playback.playing = True
    assert playback.playing is True
    assert playback._play_pause_btn.toggled is True

    playback.playing = False
    assert playback.playing is False
    assert playback._play_pause_btn.toggled is False

    assert fired == []


def test_playback_panel_time_logic():
    """Test time formatting and slider synchronization."""
    playback = ui.PlaybackPanel()
    playback.final_time = 125  # 2 minutes, 5 seconds

    playback.current_time = 65.5
    npt.assert_equal(playback._progress_bar.value, 65.5)

    assert playback.current_time_str == "01:05.50"

    playback.final_time = 4000
    playback.current_time = 3661  # 1h, 1m, 1s
    assert playback.current_time_str == "01:01:01"


def test_playback_panel_speed_logic():
    """Test speed adjustment logic and string display."""
    playback = ui.PlaybackPanel()

    playback.speed = 2.0
    npt.assert_equal(playback.speed, 2.0)
    assert playback.speed_text.message == "2x"

    playback.speed = -1.0
    npt.assert_equal(playback.speed, 0.01)

    playback.speed = 1.500
    assert playback.speed_text.message == "1.5x"


def test_playback_panel_callback_logic():
    """Test that UI actions trigger the associated programmatic hooks."""
    playback = ui.PlaybackPanel()

    results = {"played": False, "speed": 0}

    def on_play():
        results["played"] = True

    def on_speed(val):
        results["speed"] = val

    playback.on_play = on_play
    playback.on_speed_changed = on_speed

    playback.play()
    assert results["played"] is True

    playback.speed = 4.0
    playback.on_speed_changed(playback.speed)
    npt.assert_equal(results["speed"], 4.0)


def test_playback_panel_layout_and_visibility():
    """Test visibility propagation and sub-component layout."""
    playback = ui.PlaybackPanel()

    assert playback.panel in playback._children
    assert playback._progress_bar in playback._children

    playback.set_visibility(False)
    assert playback.panel.actors[0].visible is False
    assert playback._progress_bar.track.actor.visible is False

    playback.set_visibility(True)
    assert playback.panel.actors[0].visible is True


def test_textbox_initialization():
    """Test property assignment and initial state."""
    tb = ui.TextBox2D(width=10, height=3, text="Hello")

    assert tb._message == "Hello"
    assert tb._width == 10
    assert tb._height == 3
    assert tb.init is True

    assert hasattr(tb, "text")
    assert tb.text is not None


def test_textbox_set_message():
    """Verify set_message updates internal state and actor."""
    tb = ui.TextBox2D(width=10, height=2, text="Old")
    tb.set_message("NewText")

    assert tb._message == "NewText"
    assert tb.caret_pos == len("NewText")

    assert "NewText" in tb.text.message.replace("\n", "")


def test_textbox_add_and_remove_character():
    """Test programmatic character insertion and deletion."""
    tb = ui.TextBox2D(width=5, height=1, text="")
    tb.edit_mode()

    tb.add_character("a")
    tb.add_character("b")
    tb.render_text(show_caret=False)

    assert tb._message == "ab"
    assert "ab" in tb.text.message.replace("\n", "")

    tb.remove_character()
    tb.render_text(show_caret=False)

    assert tb._message == "a"
    assert "a" in tb.text.message.replace("\n", "")


def test_textbox_caret_movement_bounds():
    """Caret should stay within valid range."""
    tb = ui.TextBox2D(width=5, height=1, text="abcd")
    tb.set_message("abcd")

    tb.move_left()
    tb.move_left()
    assert tb.caret_pos == 2

    tb.move_right()
    tb.move_right()
    assert tb.caret_pos == 4

    for _ in range(10):
        tb.move_right()
    assert tb.caret_pos == 4

    for _ in range(10):
        tb.move_left()
    assert tb.caret_pos == 0


def test_textbox_keypress_add_character():
    """Test adding characters through the handle_character method."""
    tb = ui.TextBox2D(width=10, height=1, text="")
    tb.edit_mode()

    tb.handle_character("x", "x")
    tb.handle_character("y", "y")

    tb.render_text(show_caret=False)

    assert tb._message == "xy"
    assert "xy" in tb.text.message.replace("\n", "")


def test_textbox_return_triggers_off_focus():
    """Pressing Return should trigger on_blur callback."""
    tb = ui.TextBox2D(width=5, height=1, text="Start")

    called = {"off": False}

    def off_cb(event):
        called["off"] = True

    tb.on_blur = off_cb

    tb.edit_mode()
    mock_event = KeyboardEvent(type="key_down", key="Return", modifiers=[])
    tb.key_press(mock_event)

    assert called["off"] is True
    assert tb._has_focus is False


def test_textbox_render_with_caret():
    """render_text(show_caret=True) should show caret marker."""
    tb = ui.TextBox2D(width=10, height=1, text="")
    tb.set_message("abc")

    tb.caret_pos = 1
    tb.render_text(show_caret=True)

    assert "_" in tb.text.message


def test_textbox_wrapping_logic():
    """Test width-based wrapping logic."""
    tb = ui.TextBox2D(width=3, height=2, text="")
    tb.set_message("abcdef")

    tb.render_text(show_caret=False)

    assert tb.text.message.count("\n") >= 1


def test_textbox_visibility_propagation():
    """Visibility should propagate to internal actors."""
    tb = ui.TextBox2D(width=5, height=1, text="vis")

    tb.set_visibility(False)
    for actor in tb._get_actors():
        assert actor.visible is False

    tb.set_visibility(True)
    for actor in tb._get_actors():
        assert actor.visible is True


def test_textbox_static_background():
    """Background size should remain constant regardless of text content."""
    width, height, font_size = 10, 2, 18
    tb = ui.TextBox2D(width=width, height=height, font_size=font_size, text="Hi")

    assert tb.text.dynamic_bbox is False

    initial_bg_size = tb.text.background.size

    expected_w = int(width * font_size * 0.5)
    expected_h = int(height * font_size * 1.5) + 10
    npt.assert_equal(initial_bg_size, (expected_w, expected_h))

    tb.set_message("A" * 50)
    tb.render_text(show_caret=False)
    npt.assert_equal(tb.text.background.size, initial_bg_size)

    tb.set_message("")
    tb.render_text(show_caret=False)
    npt.assert_equal(tb.text.background.size, initial_bg_size)


def test_textbox_shift_uppercase():
    """Shift modifier should produce uppercase letters."""
    tb = ui.TextBox2D(width=10, height=1, text="")
    tb.edit_mode()

    tb.handle_character("a", "a", modifiers=["Shift"])
    tb.handle_character("b", "b", modifiers=["Shift"])

    assert tb._message == "AB"


def test_textbox_capslock_uppercase():
    """CapsLock modifier should produce uppercase letters."""
    tb = ui.TextBox2D(width=10, height=1, text="")
    tb.edit_mode()

    tb.handle_character("a", "a", modifiers=["CapsLock"])
    tb.handle_character("b", "b", modifiers=["CapsLock"])

    assert tb._message == "AB"


def test_textbox_shift_and_capslock_lowercase():
    """Shift + CapsLock together should produce lowercase letters."""
    tb = ui.TextBox2D(width=10, height=1, text="")
    tb.edit_mode()

    tb.handle_character("a", "a", modifiers=["Shift", "CapsLock"])
    tb.handle_character("b", "b", modifiers=["Shift", "CapsLock"])

    assert tb._message == "ab"


def test_textbox_shift_symbols():
    """Shift should map number keys to their symbol equivalents."""
    tb = ui.TextBox2D(width=20, height=1, text="")
    tb.edit_mode()

    tb.handle_character("1", "1", modifiers=["Shift"])
    tb.handle_character("2", "2", modifiers=["Shift"])
    tb.handle_character("9", "9", modifiers=["Shift"])
    tb.handle_character("-", "-", modifiers=["Shift"])
    tb.handle_character(";", ";", modifiers=["Shift"])

    assert tb._message == "!@(_:"


def test_textbox_shift_enter_newline():
    """Shift+Enter should insert a newline instead of exiting."""
    tb = ui.TextBox2D(width=10, height=3, text="")
    tb.edit_mode()

    tb.handle_character("a", "a")
    result = tb.handle_character("Return", "", modifiers=["Shift"])

    assert result is False
    assert "\n" in tb._message
    assert tb._has_focus is True


def test_textbox_enter_exits_edit():
    """Enter without Shift should exit edit mode."""
    tb = ui.TextBox2D(width=10, height=1, text="")
    tb.edit_mode()

    called = {"off": False}
    tb.on_blur = lambda event: called.update({"off": True})

    mock_event = KeyboardEvent(type="key_down", key="Return", modifiers=[])
    tb.key_press(mock_event)

    assert tb._has_focus is False
    assert called["off"] is True


def test_textbox_width_set_text_newline_aware():
    """width_set_text should respect existing newlines."""
    tb = ui.TextBox2D(width=5, height=3, text="")

    result = tb.width_set_text("ab\ncd")
    assert result == "ab\ncd"

    result = tb.width_set_text("abcdefgh")
    assert result == "abcde\nfgh"


def test_textbox_width_set_text_empty_lines():
    """width_set_text should preserve empty lines."""
    tb = ui.TextBox2D(width=5, height=3, text="")

    result = tb.width_set_text("a\n\nb")
    assert result == "a\n\nb"


def test_textbox_render_text_overflow_clamp():
    """render_text should clamp output to self._height lines."""
    tb = ui.TextBox2D(width=5, height=2, text="")
    tb.edit_mode()

    for ch in "abcdefghijklmno":
        tb.add_character(ch)
    tb.render_text(show_caret=False)

    line_count = tb.text.message.count("\n") + 1
    assert line_count <= tb._height


def test_textbox_render_text_placeholder():
    """Empty textbox should show placeholder text."""
    tb = ui.TextBox2D(width=20, height=1, text="")
    tb.edit_mode()
    tb._message = ""
    tb.caret_pos = 0
    tb.render_text(show_caret=False)

    assert "Enter Text" in tb.text.message


def test_textbox_edit_mode_clears_init():
    """edit_mode should set init to False and enable focus."""
    tb = ui.TextBox2D(width=10, height=1, text="Hello")

    assert tb.init is True
    tb.edit_mode()
    assert tb.init is False
    assert tb._has_focus is True
    assert tb.caret_pos == len("Hello")


def test_textbox_edit_mode_clears_default_text():
    """edit_mode should clear 'Enter Text' default message."""
    tb = ui.TextBox2D(width=10, height=1, text="Enter Text")
    tb.edit_mode()

    assert tb._message == ""
    assert tb.caret_pos == 0


def test_textbox_blur():
    """blur_textbox should disable focus and trigger on_blur."""
    tb = ui.TextBox2D(width=10, height=1, text="test")

    called = {"off": False}
    tb.on_blur = lambda event: called.update({"off": True})

    tb.edit_mode()
    assert tb._has_focus is True

    tb.blur_textbox(None)
    assert tb._has_focus is False
    assert called["off"] is True


def test_textbox_blur_when_not_focused():
    """blur_textbox should be a no-op when not focused."""
    tb = ui.TextBox2D(width=10, height=1, text="test")

    called = {"off": False}
    tb.off_focus = lambda widget: called.update({"off": True})

    tb.blur_textbox()
    assert called["off"] is False


def test_textbox_move_up_down_multiline():
    """Up/down keys should move caret by one row in multiline box."""
    tb = ui.TextBox2D(width=5, height=3, text="")
    tb.edit_mode()

    for ch in "abcdefghij":
        tb.add_character(ch)

    tb.move_up()
    assert tb.caret_pos == 5

    tb.move_up()
    assert tb.caret_pos == 0

    tb.move_up()
    assert tb.caret_pos == 0

    tb.move_down()
    assert tb.caret_pos == 5


def test_textbox_move_up_down_singleline():
    """Up/down in single-line box should go to start/end."""
    tb = ui.TextBox2D(width=10, height=1, text="")
    tb.edit_mode()

    for ch in "hello":
        tb.add_character(ch)

    assert tb.caret_pos == 5

    tb.move_up()
    assert tb.caret_pos == 0

    tb.move_down()
    assert tb.caret_pos == 5


def test_textbox_backspace():
    """Backspace key should remove the character before the caret."""
    tb = ui.TextBox2D(width=10, height=1, text="")
    tb.edit_mode()

    tb.handle_character("a", "a")
    tb.handle_character("b", "b")
    tb.handle_character("c", "c")

    tb.handle_character("Backspace", "")

    assert tb._message == "ab"


def test_textbox_backspace_at_start():
    """Backspace at position 0 should be a no-op."""
    tb = ui.TextBox2D(width=10, height=1, text="")
    tb.edit_mode()
    tb._message = "abc"
    tb.caret_pos = 0

    tb.remove_character()
    assert tb._message == "abc"
    assert tb.caret_pos == 0


def test_textbox_arrow_keys():
    """Arrow keys should move the caret via handle_character."""
    tb = ui.TextBox2D(width=10, height=1, text="")
    tb.edit_mode()

    for ch in "abcd":
        tb.add_character(ch)

    assert tb.caret_pos == 4

    tb.handle_character("ArrowLeft", "")
    assert tb.caret_pos == 3

    tb.handle_character("ArrowRight", "")
    assert tb.caret_pos == 4

    tb.handle_character("left", "")
    assert tb.caret_pos == 3

    tb.handle_character("right", "")
    assert tb.caret_pos == 4


def test_textbox_space_character():
    """The 'space' key should insert a space character."""
    tb = ui.TextBox2D(width=10, height=1, text="")
    tb.edit_mode()

    tb.add_character("a")
    tb.add_character("space")
    tb.add_character("b")

    assert tb._message == "a b"


def test_textbox_showable_text_caret_marker():
    """showable_text with caret should include '_' marker."""
    tb = ui.TextBox2D(width=10, height=1, text="")
    tb.set_message("abc")
    tb.caret_pos = 1

    text_with = tb.showable_text(show_caret=True)
    text_without = tb.showable_text(show_caret=False)

    assert "_" in text_with
    assert "_" not in text_without


def test_textbox_showable_text_window_slice():
    """showable_text should only return the windowed portion."""
    tb = ui.TextBox2D(width=3, height=1, text="")
    tb.set_message("abcdef")

    text = tb.showable_text(show_caret=False)
    clean_text = text.replace("\x00", "")
    assert len(clean_text) <= tb._width * tb._height


def test_textbox_left_button_toggle():
    """Clicking should toggle between edit and blur."""
    tb = ui.TextBox2D(width=10, height=1, text="test")

    called = {"off": False}
    tb.on_blur = lambda event: called.update({"off": True})

    tb.left_button_press(None)
    assert tb._has_focus is True

    tb.left_button_press(None)
    assert tb._has_focus is False
    assert called["off"] is True


def test_textbox_multichar_key_ignored():
    """Multi-character keys (like 'Shift') should not add text."""
    tb = ui.TextBox2D(width=10, height=1, text="")
    tb.edit_mode()

    tb.add_character("Shift")
    assert tb._message == ""

    tb.add_character("Control")
    assert tb._message == ""


def test_textbox_handle_character_returns_false():
    """handle_character should return False for non-exit keys."""
    tb = ui.TextBox2D(width=10, height=1, text="")
    tb.edit_mode()

    result = tb.handle_character("a", "a")
    assert result is False

    result = tb.handle_character("Backspace", "")
    assert result is False


def test_ui_line_slider_2d_variations(recording=False):
    for orientation in ["horizontal", "vertical"]:
        for shape in ["disk", "square"]:
            filename = f"test_ui_line_slider_2d_{orientation}_{shape}"
            recording_filename = pjoin(DATA_DIR, filename + ".log.gz")
            expected_events_counts_filename = pjoin(DATA_DIR, filename + ".json")

            line_slider_2d_test = ui.LineSlider2D(
                initial_value=-2,
                min_value=-5,
                max_value=5,
                orientation=orientation,
                shape=shape,
                position=(300, 300),
            )

            # Assign the counter callback to every possible event.
            event_counter = VisualTest()
            event_counter.monitor(line_slider_2d_test)

            event_counter.record_or_test(
                recording_filename,
                expected_events_counts_filename,
                size=(600, 600),
                title=f"FURY {orientation.capitalize()} Line Slider ({shape})",
                recording=recording,
            )


def test_ring_slider_2d_functional_initialization():
    """Test property assignment and initial state calculation."""
    slider = ui.RingSlider2D(
        initial_value=90,
        min_value=0,
        max_value=360,
        slider_inner_radius=40,
        slider_outer_radius=50,
        handle_outer_radius=12,
    )

    npt.assert_equal(slider.value, 90)
    npt.assert_almost_equal(slider.ratio, 90 / 360)
    npt.assert_equal(slider.min_value, 0)
    npt.assert_equal(slider.max_value, 360)

    assert isinstance(slider.handle, ui.Disk2D)
    npt.assert_equal(slider.handle.outer_radius, 12)
    npt.assert_equal(slider.track.inner_radius, 40)
    npt.assert_equal(slider.track.outer_radius, 50)


def test_ring_slider_2d_programmatic_clamping():
    """Verify that the value/ratio setters strictly enforce bounds."""
    slider = ui.RingSlider2D(min_value=0, max_value=180, initial_value=90)

    slider.value = 300
    npt.assert_equal(slider.value, 180)
    npt.assert_equal(slider.ratio, 1.0)

    slider.value = -50
    npt.assert_equal(slider.value, 0)
    npt.assert_equal(slider.ratio, 0.0)

    slider.ratio = 2.0
    npt.assert_equal(slider.ratio, 1.0)
    npt.assert_equal(slider.value, 180)

    slider.ratio = -1.0
    npt.assert_equal(slider.ratio, 0.0)
    npt.assert_equal(slider.value, 0)


def test_ring_slider_2d_synchronization():
    """Test if changing ratio updates value and vice versa."""
    slider = ui.RingSlider2D(min_value=100, max_value=200)

    slider.ratio = 0.5
    npt.assert_equal(slider.value, 150)

    slider.value = 110
    npt.assert_almost_equal(slider.ratio, 0.1)


def test_ring_slider_2d_layout_logic():
    """Verify programmatic size and handle movement logic."""
    slider = ui.RingSlider2D(
        slider_inner_radius=40,
        slider_outer_radius=60,
    )

    size = slider._get_size()

    expected_diameter = 2 * (60 + slider.handle.outer_radius)
    npt.assert_equal(size[0], expected_diameter)
    npt.assert_equal(size[1], expected_diameter)

    slider.ratio = 0.0
    pos_start = slider.handle.get_position().copy()

    slider.ratio = 0.5
    pos_mid = slider.handle.get_position().copy()

    slider.ratio = 0.75
    pos_end = slider.handle.get_position().copy()

    assert not np.allclose(pos_start, pos_mid)
    assert not np.allclose(pos_start, pos_end)


def test_ring_slider_2d_text_formatting():
    """Test the template system for programmatic text updates."""
    custom_template = "Angle: {angle:.0f}"
    slider = ui.RingSlider2D(initial_value=90, text_template=custom_template)

    assert slider.text.message == "Angle: 90"

    slider.value = 180
    assert slider.text.message == "Angle: 180"


def test_ring_slider_2d_callback_logic():
    """Test that setting values triggers the correct programmatic hooks."""
    slider = ui.RingSlider2D(initial_value=0)

    hooks_triggered = {"value_changed": False}

    def v_callback(u):
        hooks_triggered["value_changed"] = True

    slider.on_value_changed = v_callback

    slider.value = 180
    assert hooks_triggered["value_changed"] is True


def test_ui_2d_ring_slider_hooks():
    """Test that programmatic value updates trigger correct hooks."""
    slider = ui.RingSlider2D(center=(300, 300))

    changed = 0
    value_changed = 0
    slider_moved = 0

    def on_change(s):
        nonlocal changed
        changed += 1

    def on_moving(s):
        nonlocal slider_moved
        slider_moved += 1

    def on_value_changed(s):
        nonlocal value_changed
        value_changed += 1

    slider.on_change = on_change
    slider.on_moving_slider = on_moving
    slider.on_value_changed = on_value_changed

    for i in range(360, -1, -1):
        slider.value = i

    assert changed > 0
    assert value_changed > 0
    assert slider_moved == 0

    assert changed == value_changed


def test_line_double_slider_2d_initialization():
    """Test property assignment and initial state for LineDoubleSlider2D."""
    slider = ui.LineDoubleSlider2D(
        initial_values=(20, 80),
        min_value=0,
        max_value=100,
        length=200,
        line_width=5,
        outer_radius=12,
        shape="disk",
    )

    npt.assert_equal(slider.left_disk_value, 20)
    npt.assert_equal(slider.right_disk_value, 80)
    npt.assert_equal(slider.min_value, 0)
    npt.assert_equal(slider.max_value, 100)

    assert isinstance(slider.track, ui.Rectangle2D)
    assert len(slider.handles) == 2
    assert isinstance(slider.handles[0], ui.Disk2D)
    assert isinstance(slider.handles[1], ui.Disk2D)
    assert len(slider.texts) == 2


def test_line_double_slider_2d_square_handles():
    """Test LineDoubleSlider2D with square handles."""
    slider = ui.LineDoubleSlider2D(
        shape="square",
        handle_side=15,
        min_value=0,
        max_value=100,
        initial_values=(30, 70),
    )

    assert isinstance(slider.handles[0], ui.Rectangle2D)
    assert isinstance(slider.handles[1], ui.Rectangle2D)
    npt.assert_equal(slider.handles[0].size, (15, 15))
    npt.assert_equal(slider.handles[1].size, (15, 15))


def test_line_double_slider_2d_invalid_shape():
    """Test that an invalid shape raises ValueError."""
    with npt.assert_raises(ValueError):
        ui.LineDoubleSlider2D(shape="triangle")


def test_line_double_slider_2d_programmatic_value_setting():
    """Test setting left_disk_value and right_disk_value programmatically."""
    slider = ui.LineDoubleSlider2D(min_value=0, max_value=100, initial_values=(0, 100))

    slider.left_disk_value = 25
    npt.assert_equal(slider.left_disk_value, 25)

    slider.right_disk_value = 75
    npt.assert_equal(slider.right_disk_value, 75)


def test_line_double_slider_2d_ratio_sync():
    """Test that ratios stay in sync with values."""
    slider = ui.LineDoubleSlider2D(min_value=0, max_value=200, initial_values=(0, 200))

    slider.left_disk_value = 100
    npt.assert_almost_equal(slider._ratios[0], 0.5)

    slider.right_disk_value = 150
    npt.assert_almost_equal(slider._ratios[1], 0.75)


def test_line_double_slider_2d_initial_order_swap():
    """Test that initial_values with left > right respects the constraint."""
    slider = ui.LineDoubleSlider2D(
        min_value=0,
        max_value=100,
        initial_values=(70, 30),
    )

    npt.assert_equal(slider._values[0], 70)
    npt.assert_equal(slider._values[1], 30)


def test_line_double_slider_2d_layout_horizontal():
    """Test size calculation for horizontal orientation."""
    slider = ui.LineDoubleSlider2D(
        orientation="horizontal",
        length=300,
        line_width=5,
    )

    size = slider._get_size()
    npt.assert_equal(size[0], 300)
    assert size[1] >= 5


def test_line_double_slider_2d_layout_vertical():
    """Test size calculation for vertical orientation."""
    slider = ui.LineDoubleSlider2D(
        orientation="vertical",
        length=300,
        line_width=5,
    )

    size = slider._get_size()
    assert size[0] >= 5
    npt.assert_equal(size[1], 300)


def test_line_double_slider_2d_handle_positions_change():
    """Verify that handle positions change when values are updated."""
    slider = ui.LineDoubleSlider2D(
        min_value=0,
        max_value=100,
        initial_values=(10, 90),
        length=200,
    )

    slider.left_disk_value = 10
    left_pos_initial = slider.handles[0].get_position().copy()

    slider.left_disk_value = 50
    left_pos_moved = slider.handles[0].get_position().copy()

    assert not np.allclose(left_pos_initial, left_pos_moved)


def test_line_double_slider_2d_text_formatting():
    """Test the template system for text updates."""
    slider = ui.LineDoubleSlider2D(
        initial_values=(25, 75),
        min_value=0,
        max_value=100,
        text_template="{value:.0f}",
    )

    text_left = slider.format_text(0)
    text_right = slider.format_text(1)
    assert text_left == "25"
    assert text_right == "75"

    slider.left_disk_value = 50
    assert slider.format_text(0) == "50"


def test_line_double_slider_2d_callable_text_template():
    """Test callable text template for LineDoubleSlider2D."""

    def custom(s, idx):
        return f"H{idx}:{s._values[idx]:.0f}"

    slider = ui.LineDoubleSlider2D(
        initial_values=(10, 90),
        text_template=custom,
    )

    assert slider.format_text(0) == "H0:10"
    assert slider.format_text(1) == "H1:90"


def test_line_double_slider_2d_hooks():
    """Test that programmatic value updates trigger correct hooks."""
    slider = ui.LineDoubleSlider2D(
        min_value=0,
        max_value=100,
        initial_values=(0, 100),
    )

    on_change_count = 0
    on_value_changed_count = 0
    on_moving_count = 0

    def on_change(s):
        nonlocal on_change_count
        on_change_count += 1

    def on_value_changed(s):
        nonlocal on_value_changed_count
        on_value_changed_count += 1

    def on_moving(s):
        nonlocal on_moving_count
        on_moving_count += 1

    slider.on_change = on_change
    slider.on_value_changed = on_value_changed
    slider.on_moving_slider = on_moving

    for i in range(0, 51):
        slider.left_disk_value = i
        slider.right_disk_value = 100 - i

    assert slider.left_disk_value == 50
    assert slider.right_disk_value == 50

    assert on_moving_count == 102


def test_line_double_slider_2d_min_max_properties():
    """Test min_value and max_value getters and setters."""
    slider = ui.LineDoubleSlider2D(min_value=10, max_value=50)

    npt.assert_equal(slider.min_value, 10)
    npt.assert_equal(slider.max_value, 50)

    slider.min_value = 0
    npt.assert_equal(slider.min_value, 0)

    slider.max_value = 200
    npt.assert_equal(slider.max_value, 200)


def test_range_slider_initialization():
    """Test RangeSlider default initialization."""
    rs = ui.RangeSlider()

    assert rs.range_slider is not None
    assert rs.value_slider is not None

    assert isinstance(rs.range_slider, ui.LineDoubleSlider2D)
    assert isinstance(rs.value_slider, ui.LineSlider2D)

    npt.assert_equal(rs.min_value, 0)
    npt.assert_equal(rs.max_value, 100)


def test_range_slider_custom_params():
    """Test RangeSlider with custom parameters."""
    rs = ui.RangeSlider(
        min_value=10,
        max_value=200,
        length=400,
        shape="square",
        handle_side=15,
        orientation="horizontal",
    )

    npt.assert_equal(rs.min_value, 10)
    npt.assert_equal(rs.max_value, 200)
    npt.assert_equal(rs.length, 400)
    npt.assert_equal(rs.shape, "square")

    expected_mid = (10 + 200) / 2
    npt.assert_almost_equal(rs.value_slider.value, expected_mid)


def test_range_slider_vertical():
    """Test RangeSlider with vertical orientation."""
    rs = ui.RangeSlider(orientation="vertical")

    npt.assert_equal(rs.orientation, "vertical")


def test_range_slider_subcomponent_structure():
    """Test that the RangeSlider composes a LineDoubleSlider2D and LineSlider2D."""
    rs = ui.RangeSlider(shape="disk")

    assert len(rs.range_slider.handles) == 2

    assert rs.value_slider.handle is not None


def test_range_slider_range_slider_callback():
    """Test that setting range slider values auto-updates value slider bounds."""
    rs = ui.RangeSlider(min_value=0, max_value=100)

    rs.range_slider.left_disk_value = 20
    rs.range_slider.right_disk_value = 80

    npt.assert_equal(rs.value_slider.min_value, 20)
    npt.assert_equal(rs.value_slider.max_value, 80)


def test_range_slider_value_clamping_after_range_change():
    """Test that the value slider clamps its value after range change."""
    rs = ui.RangeSlider(min_value=0, max_value=100)

    rs.value_slider.value = 90

    rs.range_slider.left_disk_value = 20
    rs.range_slider.right_disk_value = 60

    assert rs.value_slider.value <= 60


def test_range_slider_size():
    """Test RangeSlider size computation."""
    rs = ui.RangeSlider(length=200)

    size = rs._get_size()
    assert size[0] > 0
    assert size[1] > 0


def test_range_slider_text_templates():
    """Test that custom precision templates are applied."""
    rs = ui.RangeSlider(
        range_precision=2,
        value_precision=3,
    )

    assert "{value:.2f}" == rs.range_slider_text_template
    assert "{value:.3f}" == rs.value_slider_text_template


def test_line_double_slider_2d_min_max_validation():
    """Test that min/max setters raise ValueError on invalid values."""
    slider = ui.LineDoubleSlider2D(min_value=0, max_value=100)

    with npt.assert_raises(ValueError):
        slider.min_value = 100

    with npt.assert_raises(ValueError):
        slider.min_value = 150

    with npt.assert_raises(ValueError):
        slider.max_value = 0

    with npt.assert_raises(ValueError):
        slider.max_value = -10


def test_line_double_slider_2d_value_clamping():
    """Test that disk value setters clamp to [min_value, max_value]."""
    slider = ui.LineDoubleSlider2D(min_value=0, max_value=100, initial_values=(0, 100))

    slider.left_disk_value = -50
    npt.assert_equal(slider.left_disk_value, 0)

    slider.left_disk_value = 200
    npt.assert_equal(slider.left_disk_value, 100)

    slider.right_disk_value = -50
    npt.assert_equal(slider.right_disk_value, 0)

    slider.right_disk_value = 200
    npt.assert_equal(slider.right_disk_value, 100)


def test_line_double_slider_2d_initial_values_clamping():
    """Test that out-of-range initial_values are clamped."""
    slider = ui.LineDoubleSlider2D(
        min_value=10, max_value=90, initial_values=(-50, 200)
    )

    npt.assert_equal(slider.left_disk_value, 10)
    npt.assert_equal(slider.right_disk_value, 90)
    npt.assert_almost_equal(slider._ratios[0], 0.0)
    npt.assert_almost_equal(slider._ratios[1], 1.0)


def test_range_slider_size_horizontal():
    """Test that horizontal RangeSlider size encompasses its sub-sliders."""
    rs = ui.RangeSlider(length=200, orientation="horizontal")

    size = rs._get_size()
    expected_w = (
        max(
            rs.range_slider.size[0] + rs.range_slider.get_position()[0],
            rs.value_slider.size[0] + rs.value_slider.get_position()[0],
        )
        - rs.get_position()[0]
    )
    expected_h = (
        max(
            rs.range_slider.size[1] + rs.range_slider.get_position()[1],
            rs.value_slider.size[1] + rs.value_slider.get_position()[1],
        )
        - rs.get_position()[1]
    )
    npt.assert_equal(size[0], expected_w)
    npt.assert_equal(size[1], expected_h)


def test_range_slider_size_vertical():
    """Test that vertical RangeSlider size encompasses its sub-sliders."""
    rs = ui.RangeSlider(length=200, orientation="vertical")

    size = rs._get_size()
    expected_w = (
        max(
            rs.range_slider.size[0] + rs.range_slider.get_position()[0],
            rs.value_slider.size[0] + rs.value_slider.get_position()[0],
        )
        - rs.get_position()[0]
    )
    expected_h = (
        max(
            rs.range_slider.size[1] + rs.range_slider.get_position()[1],
            rs.value_slider.size[1] + rs.value_slider.get_position()[1],
        )
        - rs.get_position()[1]
    )
    npt.assert_equal(size[0], expected_w)
    npt.assert_equal(size[1], expected_h)


# def test_ui_option(interactive=False):
#     option_test = ui.Option(label="option 1", position=(10, 10))

#     npt.assert_equal(option_test.checked, False)

#     if interactive:
#         showm = window.ShowManager(size=(600, 600))
#         showm.scene.add(option_test)
#         showm.start()


# def test_ui_checkbox_initial_state(recording=False):
#     filename = "test_ui_checkbox_initial_state"
#     recording_filename = pjoin(DATA_DIR, filename + ".log.gz")
#     expected_events_counts_filename = pjoin(DATA_DIR, filename + ".json")

#     checkbox_test = ui.Checkbox(
#         labels=["option 1", "option 2\nOption 2", "option 3", "option 4"],
#         position=(100, 100),
#         checked_labels=["option 1", "option 4"],
#     )

#     # Collect the sequence of options that have been checked in this list.
#     selected_options = []

#     def _on_change(checkbox):
#         selected_options.append(list(checkbox.checked_labels))

#     # Set up a callback when selection changes
#     checkbox_test.on_change = _on_change

#     event_counter = EventCounter()
#     event_counter.monitor(checkbox_test)

#     # Create a show manager and record/play events.
#     show_manager = window.ShowManager(size=(600, 600), title="FURY Checkbox")
#     show_manager.scene.add(checkbox_test)

#     if recording:
#         show_manager.record_events_to_file(recording_filename)
#         print(list(event_counter.events_counts.items()))
#         event_counter.save(expected_events_counts_filename)
#         print(selected_options)
#     else:
#         show_manager.play_events_from_file(recording_filename)
#         expected = EventCounter.load(expected_events_counts_filename)
#         event_counter.check_counts(expected)

#         # Recorded events:
#         #  1. Click on button of option 1.
#         #  2. Click on button of option 2.
#         #  3. Click on button of option 1.
#         #  4. Click on text of option 3.
#         #  5. Click on text of option 1.
#         #  6. Click on button of option 4.
#         #  7. Click on text of option 1.
#         #  8. Click on text of option 2.
#         #  9. Click on text of option 4.
#         #  10. Click on button of option 3.
#         # Check if the right options were selected.
#         expected = [
#             ["option 4"],
#             ["option 4", "option 2\nOption 2"],
#             ["option 4", "option 2\nOption 2", "option 1"],
#             ["option 4", "option 2\nOption 2", "option 1", "option 3"],
#             ["option 4", "option 2\nOption 2", "option 3"],
#             ["option 2\nOption 2", "option 3"],
#             ["option 2\nOption 2", "option 3", "option 1"],
#             ["option 3", "option 1"],
#             ["option 3", "option 1", "option 4"],
#             ["option 1", "option 4"],
#         ]

#         npt.assert_equal(len(selected_options), len(expected))
#         assert_arrays_equal(selected_options, expected)


# def test_ui_checkbox_default(recording=False):
#     filename = "test_ui_checkbox_initial_state"
#     recording_filename = pjoin(DATA_DIR, filename + ".log.gz")
#     expected_events_counts_filename = pjoin(DATA_DIR, filename + ".json")

#     checkbox_test = ui.Checkbox(
#         labels=["option 1", "option 2\nOption 2", "option 3", "option 4"],
#         position=(10, 10),
#         checked_labels=[],
#     )

#     old_positions = []
#     for option in checkbox_test.options.values():
#         old_positions.append(option.position)

#     old_positions = np.asarray(old_positions)
#     checkbox_test.position = (100, 100)
#     new_positions = []
#     for option in checkbox_test.options.values():
#         new_positions.append(option.position)
#     new_positions = np.asarray(new_positions)
#     npt.assert_allclose(new_positions - old_positions, 90.0 * np.ones((4, 2)))

#     # Collect the sequence of options that have been checked in this list.
#     selected_options = []

#     def _on_change(checkbox):
#         selected_options.append(list(checkbox.checked_labels))

#     # Set up a callback when selection changes
#     checkbox_test.on_change = _on_change

#     event_counter = EventCounter()
#     event_counter.monitor(checkbox_test)

#     # Create a show manager and record/play events.
#     show_manager = window.ShowManager(size=(600, 600), title="FURY Checkbox")
#     show_manager.scene.add(checkbox_test)

#     if recording:
#         show_manager.record_events_to_file(recording_filename)
#         print(list(event_counter.events_counts.items()))
#         event_counter.save(expected_events_counts_filename)

#     else:
#         # Recorded events:
#         #  1. Click on button of option 1.
#         #  2. Click on button of option 2.
#         #  3. Click on button of option 1.
#         #  4. Click on text of option 3.
#         #  5. Click on text of option 1.
#         #  6. Click on button of option 4.
#         #  7. Click on text of option 1.
#         #  8. Click on text of option 2.
#         #  9. Click on text of option 4.
#         #  10. Click on button of option 3.
#         show_manager.play_events_from_file(recording_filename)
#         expected = EventCounter.load(expected_events_counts_filename)
#         event_counter.check_counts(expected)

#         # Check if the right options were selected.
#         expected = [
#             ["option 1"],
#             ["option 1", "option 2\nOption 2"],
#             ["option 2\nOption 2"],
#             ["option 2\nOption 2", "option 3"],
#             ["option 2\nOption 2", "option 3", "option 1"],
#             ["option 2\nOption 2", "option 3", "option 1", "option 4"],
#             ["option 2\nOption 2", "option 3", "option 4"],
#             ["option 3", "option 4"],
#             ["option 3"],
#             [],
#         ]
#         npt.assert_equal(len(selected_options), len(expected))
#         assert_arrays_equal(selected_options, expected)


# def test_ui_radio_button_initial_state(recording=False):
#     filename = "test_ui_radio_button_initial"
#     recording_filename = pjoin(DATA_DIR, filename + ".log.gz")
#     expected_events_counts_filename = pjoin(DATA_DIR, filename + ".json")

#     radio_button_test = ui.RadioButton(
#         labels=["option 1", "option 2\nOption 2", "option 3", "option 4"],
#         position=(100, 100),
#         checked_labels=["option 4"],
#     )

#     selected_option = []

#     def _on_change(radio_button):
#         selected_option.append(radio_button.checked_labels)

#     # Set up a callback when selection changes
#     radio_button_test.on_change = _on_change

#     event_counter = EventCounter()
#     event_counter.monitor(radio_button_test)

#     # Create a show manager and record/play events.
#     show_manager = window.ShowManager(size=(600, 600), title="FURY Checkbox")
#     show_manager.scene.add(radio_button_test)
#     if recording:
#         show_manager.record_events_to_file(recording_filename)
#         print(list(event_counter.events_counts.items()))
#         event_counter.save(expected_events_counts_filename)
#     else:
#         # Recorded events:
#         #  1. Click on button of option 1.
#         #  2. Click on button of option 2.
#         #  3. Click on button of option 2.
#         #  4. Click on text of option 2.
#         #  5. Click on button of option 1.
#         #  6. Click on text of option 3.
#         #  7. Click on button of option 4.
#         #  8. Click on text of option 4.
#         show_manager.play_events_from_file(recording_filename)
#         expected = EventCounter.load(expected_events_counts_filename)
#         event_counter.check_counts(expected)

#         # Check if the right options were selected.
#         expected = [
#             ["option 1"],
#             ["option 2\nOption 2"],
#             ["option 2\nOption 2"],
#             ["option 2\nOption 2"],
#             ["option 1"],
#             ["option 3"],
#             ["option 4"],
#             ["option 4"],
#         ]
#         npt.assert_equal(len(selected_option), len(expected))
#         assert_arrays_equal(selected_option, expected)


# def test_ui_radio_button_default(recording=False):
#     filename = "test_ui_radio_button_initial"
#     recording_filename = pjoin(DATA_DIR, filename + ".log.gz")
#     expected_events_counts_filename = pjoin(DATA_DIR, filename + ".json")

#     radio_button_test = ui.RadioButton(
#         labels=["option 1", "option 2\nOption 2", "option 3", "option 4"],
#         position=(10, 10),
#         checked_labels=[],
#     )

#     old_positions = []
#     for option in radio_button_test.options.values():
#         old_positions.append(option.position)
#     old_positions = np.asarray(old_positions)
#     radio_button_test.position = (100, 100)
#     new_positions = []
#     for option in radio_button_test.options.values():
#         new_positions.append(option.position)
#     new_positions = np.asarray(new_positions)
#     npt.assert_allclose(new_positions - old_positions, 90 * np.ones((4, 2)))

#     selected_option = []

#     def _on_change(radio_button):
#         selected_option.append(radio_button.checked_labels)

#     # Set up a callback when selection changes
#     radio_button_test.on_change = _on_change

#     event_counter = EventCounter()
#     event_counter.monitor(radio_button_test)

#     # Create a show manager and record/play events.
#     show_manager = window.ShowManager(size=(600, 600), title="FURY Checkbox")
#     show_manager.scene.add(radio_button_test)
#     if recording:
#         show_manager.record_events_to_file(recording_filename)
#         print(list(event_counter.events_counts.items()))
#         event_counter.save(expected_events_counts_filename)
#     else:
#         # Recorded events:
#         #  1. Click on button of option 1.
#         #  2. Click on button of option 2.
#         #  3. Click on button of option 2.
#         #  4. Click on text of option 2.
#         #  5. Click on button of option 1.
#         #  6. Click on text of option 3.
#         #  7. Click on button of option 4.
#         #  8. Click on text of option 4.
#         show_manager.play_events_from_file(recording_filename)
#         expected = EventCounter.load(expected_events_counts_filename)
#         event_counter.check_counts(expected)

#         # Check if the right options were selected.
#         expected = [
#             ["option 1"],
#             ["option 2\nOption 2"],
#             ["option 2\nOption 2"],
#             ["option 2\nOption 2"],
#             ["option 1"],
#             ["option 3"],
#             ["option 4"],
#             ["option 4"],
#         ]
#         npt.assert_equal(len(selected_option), len(expected))
#         assert_arrays_equal(selected_option, expected)


# def test_multiple_radio_button_pre_selected():
#     npt.assert_raises(
#         ValueError,
#         ui.RadioButton,
#         labels=["option 1", "option 2\nOption 2", "option 3", "option 4"],
#         checked_labels=["option 1", "option 4"],
#     )


# def test_ui_file_menu_2d(interactive=False):
#     filename = "test_ui_file_menu_2d"
#     recording_filename = pjoin(DATA_DIR, filename + ".log.gz")
#     expected_events_counts_filename = pjoin(DATA_DIR, filename + ".json")

#     with InTemporaryDirectory() as tmpdir:
#         test_dir = os.path.join(tmpdir, "testdir")
#         os.makedirs(os.path.join(test_dir, "tempdir"))
#         for i in range(10):
#             open(os.path.join(test_dir, "tempdir", f"test{i}.txt"), "w").close()
#         open(os.path.join(test_dir, "testfile.txt"), "w").close()

#         filemenu = ui.FileMenu2D(
#             size=(500, 500), extensions=["txt"], directory_path=test_dir
#         )

#         # We will collect the sequence of files that have been selected.
#         selected_files = []

#         def _on_change():
#             selected_files.append(list(filemenu.listbox.selected))

#         # Set up a callback when selection changes.
#         filemenu.listbox.on_change = _on_change

#         # Assign the counter callback to every possible event.
#         event_counter = EventCounter()
#         event_counter.monitor(filemenu)

#         # Create a show manager and record/play events.
#         show_manager = window.ShowManager(size=(600, 600), title="FURY FileMenu")
#         show_manager.scene.add(filemenu)

#         # Recorded events:
#         #  1. Click on 'testfile.txt'
#         #  2. Click on 'tempdir/'
#         #  3. Click on 'test0.txt'.
#         #  4. Shift + Click on 'test6.txt'.
#         #  5. Click on '../'.
#         #  2. Click on 'testfile.txt'.
#         show_manager.play_events_from_file(recording_filename)
#         expected = EventCounter.load(expected_events_counts_filename)
#         event_counter.check_counts(expected)

#         # Check if the right files were selected.
#         expected = [
#             ["testfile.txt"],
#             ["tempdir"],
#             ["test0.txt"],
#             [
#                 "test0.txt",
#                 "test1.txt",
#                 "test2.txt",
#                 "test3.txt",
#                 "test4.txt",
#                 "test5.txt",
#                 "test6.txt",
#             ],
#             ["../"],
#             ["testfile.txt"],
#         ]

#         npt.assert_equal(len(selected_files), len(expected))
#         assert_arrays_equal(selected_files, expected)
#         if interactive:
#             filemenu = ui.FileMenu2D(size=(500, 500), directory_path=os.getcwd())
#             show_manager = window.ShowManager(size=(600, 600), title="FURY FileMenu")
#             show_manager.scene.add(filemenu)
#             show_manager.start()


def test_ui_combobox_2d_initialization_and_properties():
    """Test ComboBox2D initialization, default parameters, layout, and properties."""
    values = ["Item0", "Item1", "Item2"]

    combobox = ui.ComboBox2D(
        items=values, position=(100, 100), size=(300, 200), placeholder="Pick one..."
    )
    npt.assert_equal(combobox.items, values)
    npt.assert_equal(combobox.selected_text, "Pick one...")
    npt.assert_equal(combobox._menu_visibility, False)
    assert combobox.selected_text_index is None
    assert combobox._drag_offset is None
    npt.assert_equal(combobox.size, (300, 200))
    npt.assert_equal(combobox.panel_size, (300, 200))
    assert combobox.panel in combobox._children

    default_cb = ui.ComboBox2D(items=["placeholder"])
    npt.assert_equal(default_cb._selection, "Choose selection...")
    npt.assert_equal(default_cb.draggable, True)
    npt.assert_equal(default_cb.font_size, 20)

    combobox.resize((450, 300))
    expected_text = (int(0.85 * 450), int(0.2 * 300))
    expected_menu = (450, int(0.8 * 300))
    expected_btn = (int(0.15 * 450), int(0.2 * 300))

    npt.assert_equal(combobox.text_block_size, expected_text)
    npt.assert_equal(combobox.drop_menu_size, expected_menu)
    npt.assert_equal(combobox.drop_button_size, expected_btn)

    # Test font scaling
    expected_font_size = int(20 * (300 / 200))  # 30
    npt.assert_equal(combobox.font_size, expected_font_size)
    npt.assert_equal(combobox.drop_down_menu.font_size, expected_font_size)
    npt.assert_equal(combobox.selection_box.font_size, expected_font_size)
    expected_slot_height = max(
        1, int(expected_font_size * combobox.drop_down_menu.line_spacing)
    )
    npt.assert_equal(combobox.drop_down_menu.slot_height, expected_slot_height)

    # Test appending
    combobox.append_item("C", "D")
    npt.assert_equal(combobox.items, ["Item0", "Item1", "Item2", "C", "D"])
    complex_list = [[1], (2, [[3, 4], 5])]
    combobox.append_item(*complex_list)
    combobox.append_item(42, 3.14)
    expected = [
        "Item0",
        "Item1",
        "Item2",
        "C",
        "D",
        "1",
        "2",
        "3",
        "4",
        "5",
        "42",
        "3.14",
    ]
    npt.assert_equal(combobox.items, expected)
    npt.assert_equal(combobox.drop_down_menu.values, expected)

    npt.assert_raises(TypeError, combobox.append_item, {"key": "value"})

    # Test items list copy
    original = ["A", "B"]
    copy_cb = ui.ComboBox2D(items=original)
    original.append("C")
    npt.assert_equal(copy_cb.items, ["A", "B"])


def test_ui_combobox_2d_interaction():
    """Test menu toggle, selection, and callbacks."""
    combobox = ui.ComboBox2D(items=["A", "B", "C"])

    # Test Toggle
    mock_event = window.PointerEvent(
        x=100, y=100, type=window.EventType.POINTER_DOWN, target="target"
    )
    combobox.menu_toggle_callback(mock_event)
    assert combobox._menu_visibility is True
    assert combobox.drop_down_button.toggled is True

    combobox.menu_toggle_callback(mock_event)
    assert combobox._menu_visibility is False

    # Test selection
    results = {"called": False, "selected": None}

    def on_change(cb):
        results["called"] = True
        results["selected"] = cb.selected_text

    combobox.on_change = on_change

    combobox.drop_down_menu.selected = ["B"]
    combobox.drop_down_menu.last_selection_idx = 1
    combobox._menu_visibility = True
    combobox.select_option_callback()

    npt.assert_equal(combobox.selected_text, "B")
    npt.assert_equal(combobox.selected_text_index, 1)
    assert combobox._menu_visibility is False
    assert results["called"] is True
    npt.assert_equal(results["selected"], "B")

    combobox.drop_down_menu.selected = []
    combobox.select_option_callback()
    npt.assert_equal(combobox.selected_text, "B")


def test_ui_combobox_2d_visibility():
    """Test set_visibility logic."""
    combobox = ui.ComboBox2D(items=["A", "B", "C"])

    combobox.set_visibility(False)
    assert combobox.panel.actors[0].visible is False
    combobox.set_visibility(True)
    assert combobox.panel.actors[0].visible is True
    assert combobox._menu_visibility is False

    combobox._menu_visibility = True
    combobox.drop_down_menu.set_visibility(True)
    combobox._menu_visibility = False
    combobox.set_visibility(True)
    assert combobox._menu_visibility is False


def test_ui_combobox_2d_drag_events():
    """Test drag properties and operations."""
    combobox = ui.ComboBox2D(items=["A"], position=(10, 10), draggable=True)

    event_press = window.PointerEvent(
        x=20, y=20, type=window.EventType.POINTER_DOWN, target="target"
    )
    combobox.left_button_pressed(event_press)
    npt.assert_array_almost_equal(combobox._drag_offset, [10, 10])

    event_drag = window.PointerEvent(
        x=50, y=60, type=window.EventType.POINTER_MOVE, target="target"
    )
    combobox.left_button_dragged(event_drag)
    npt.assert_array_almost_equal(combobox.get_position(), [40, 50])

    cb2 = ui.ComboBox2D(items=["A"], position=(10, 10), draggable=True)
    cb2.left_button_dragged(event_drag)
    npt.assert_array_almost_equal(cb2.get_position(), [10, 10])

    cb3 = ui.ComboBox2D(items=["A"], draggable=False)
    assert cb3.draggable is False

    assert combobox._menu_visibility is False
    event_press2 = window.PointerEvent(
        x=20, y=20, type=window.EventType.POINTER_DOWN, target="target"
    )
    combobox.left_button_pressed(event_press2)
    event_release = window.PointerEvent(
        x=20, y=20, type=window.EventType.POINTER_UP, target="target"
    )
    combobox.left_button_released(event_release)
    assert combobox._menu_visibility is True
    assert combobox._drag_offset is None

    combobox.left_button_pressed(event_press2)
    combobox.left_button_dragged(event_drag)
    assert combobox._is_dragging is True
    combobox.left_button_released(event_release)
    assert combobox._is_dragging is False
    assert combobox._menu_visibility is True
    assert combobox._drag_offset is None


def test_ui_combobox_2d_collapsed_allows_click_on_underlying_widget():
    """Verify that clicking a widget behind a collapsed ComboBox reaches it."""
    scene = window.Scene()
    underlying_clicked = []
    underlying_btn = ui.Rectangle2D(position=(150, 150), size=(100, 40))
    underlying_btn.on_left_mouse_button_clicked = lambda event: (
        underlying_clicked.append(True)
    )

    cb = ui.ComboBox2D(
        items=["Option 1", "Option 2"], position=(100, 250), size=(300, 200)
    )

    scene.add(cb)
    scene.add(underlying_btn)

    show_m = window.ShowManager(scene=scene, size=(800, 800), window_type="offscreen")
    try:
        show_m.render()
        show_m.window.draw()

        pick_pos = (180, 160)
        pick_info = show_m.renderer.get_pick_info(pick_pos)
        assert pick_info.get("world_object") in underlying_btn.actors
        assert pick_info.get("world_object") is not cb.panel.background.actor

        target_actor = pick_info["world_object"]
        click_event = window.PointerEvent(
            x=pick_pos[0],
            y=pick_pos[1],
            type=window.EventType.POINTER_DOWN,
            target=target_actor,
            button=1,
        )
        show_m.renderer.dispatch_event(click_event)
        release_event = window.PointerEvent(
            x=pick_pos[0],
            y=pick_pos[1],
            type=window.EventType.POINTER_UP,
            target=target_actor,
            button=1,
        )
        show_m.renderer.dispatch_event(release_event)
        assert len(underlying_clicked) == 1

        # Expand and collapse
        mock_toggle_event = window.PointerEvent(
            x=0, y=0, type=window.EventType.POINTER_DOWN, target="target"
        )
        cb.menu_toggle_callback(mock_toggle_event)
        assert cb._menu_visibility is True

        cb.drop_down_menu.selected = ["Option 2"]
        cb.drop_down_menu.last_selection_idx = 1
        cb.select_option_callback()
        assert cb._menu_visibility is False

        show_m.render()
        show_m.window.draw()

        pick_info_after = show_m.renderer.get_pick_info(pick_pos)
        assert pick_info_after.get("world_object") in underlying_btn.actors
        assert pick_info_after.get("world_object") is not cb.panel.background.actor

        target_actor_after = pick_info_after["world_object"]
        click_event2 = window.PointerEvent(
            x=pick_pos[0],
            y=pick_pos[1],
            type=window.EventType.POINTER_DOWN,
            target=target_actor_after,
            button=1,
        )
        show_m.renderer.dispatch_event(click_event2)
        release_event2 = window.PointerEvent(
            x=pick_pos[0],
            y=pick_pos[1],
            type=window.EventType.POINTER_UP,
            target=target_actor_after,
            button=1,
        )
        show_m.renderer.dispatch_event(release_event2)
        assert len(underlying_clicked) == 2
    finally:
        show_m.close()


#     skip_osx,
#     reason="This test does not work on macOS."
#     "It works on the local machines."
#     "The colors provided for shapes are "
#     "normalized values whereas when we test"
#     "it, the values returned are between "
#     "0-255. So while conversion from one"
#     "representation to another, there may be"
#     "something which causes these issues.",
# )
# def test_ui_draw_shape():
#     line = ui.DrawShape(shape_type="line", position=(150, 150))
#     quad = ui.DrawShape(shape_type="quad", position=(300, 300))
#     circle = ui.DrawShape(shape_type="circle", position=(150, 300))

#     with npt.assert_raises(IOError):
#         ui.DrawShape("poly")

#     line.resize((100, 5))
#     line.shape.color = (0, 1, 0)
#     quad.resize((150, 150))
#     quad.shape.color = (1, 0, 0)
#     circle.resize((25, 0))
#     circle.shape.color = (0, 0, 1)

#     line_color = np.round(255 * np.array(line.shape.color)).astype("uint8")
#     quad_color = np.round(255 * np.array(quad.shape.color)).astype("uint8")
#     circle_color = np.round(255 * np.array(circle.shape.color)).astype("uint8")

#     current_size = (900, 900)
#     scene = window.Scene()
#     show_manager = window.ShowManager(
#         scene=scene, size=current_size, title="DrawShape UI Example"
#     )
#     scene.add(line, circle, quad)

#     arr = window.snapshot(show_manager.scene, size=(800, 800))
#     report = window.analyze_snapshot(
#         arr, colors=[tuple(line_color), tuple(circle_color), tuple(quad_color)]
#     )
#     npt.assert_equal(report.objects, 3)
#     npt.assert_equal(report.colors_found, [True, True, True])


# def test_ui_draw_panel_basic(interactive=False):
#     filename = "test_ui_draw_panel_basic"
#     recording_filename = pjoin(DATA_DIR, filename + ".log.gz")
#     expected_events_counts_filename = pjoin(DATA_DIR, filename + ".json")

#     drawpanel = ui.DrawPanel(size=(600, 600), position=(30, 10))

#     # Assign the counter callback to every possible event.
#     event_counter = EventCounter()
#     event_counter.monitor(drawpanel)

#     current_size = (680, 680)
#     show_manager = window.ShowManager(
#         size=current_size, title="DrawPanel Basic UI Example"
#     )
#     show_manager.scene.add(drawpanel)

#     # Recorded events:
#     #  1. Check all mode selection button
#     #  2. Creation and clamping of shapes
#     #  3. Transformation and clamping of shapes

#     if interactive:
#         show_manager.record_events_to_file(recording_filename)
#         print(list(event_counter.events_counts.items()))
#         event_counter.save(expected_events_counts_filename)

#     else:
#         show_manager.play_events_from_file(recording_filename)
#         expected = EventCounter.load(expected_events_counts_filename)
#         event_counter.check_counts(expected)


# def test_ui_draw_panel_rotation(interactive=False):
#     filename = "test_ui_draw_panel_rotation"
#     recording_filename = pjoin(DATA_DIR, filename + ".log.gz")
#     expected_events_counts_filename = pjoin(DATA_DIR, filename + ".json")

#     drawpanel = ui.DrawPanel(size=(600, 600), position=(30, 10))

#     # Assign the counter callback to every possible event.
#     event_counter = EventCounter()
#     event_counter.monitor(drawpanel)

#     current_size = (680, 680)
#     show_manager = window.ShowManager(
#         size=current_size, title="DrawPanel Rotation UI Example"
#     )
#     show_manager.scene.add(drawpanel)

#     # Recorded events:
#     #  1. Rotation and clamping of shape

#     if interactive:
#         show_manager.record_events_to_file(recording_filename)
#         print(list(event_counter.events_counts.items()))
#         event_counter.save(expected_events_counts_filename)

#     else:
#         show_manager.play_events_from_file(recording_filename)
#         expected = EventCounter.load(expected_events_counts_filename)
#         event_counter.check_counts(expected)


# def test_playback_panel(interactive=False):
#     global playing, paused, stopped, loop, ts

#     playing = stopped = paused = loop = False
#     ts = 0

#     current_size = (900, 620)
#     show_manager = window.ShowManager(
#         size=current_size, title="PlaybackPanel UI Example"
#     )

#     filename = "test_playback_panel"
#     recording_filename = pjoin(DATA_DIR, filename + ".log.gz")
#     expected_events_counts_filename = pjoin(DATA_DIR, filename + ".json")

#     def play():
#         global playing
#         playing = True

#     def pause():
#         global paused
#         paused = True

#     def stop():
#         global stopped
#         stopped = True

#     def loop_toggle(value):
#         global loop
#         loop = True

#     def change_t(value):
#         global ts
#         ts = value
#         assert_greater_equal(playback.current_time, 0)
#         assert_less_equal(playback.current_time, playback.final_time)
#         assert_equal(playback.current_time, ts)

#     playback = PlaybackPanel()
#     playback.on_play = play
#     playback.on_pause = pause
#     playback.on_stop = stop
#     playback.on_loop_toggle = loop_toggle
#     playback.on_progress_bar_changed = change_t

#     show_manager.scene.add(playback)
#     event_counter = EventCounter()
#     event_counter.monitor(playback)

#     if interactive:
#         show_manager.record_events_to_file(recording_filename)
#         event_counter.save(expected_events_counts_filename)

#     else:
#         show_manager.play_events_from_file(recording_filename)
#         expected = EventCounter.load(expected_events_counts_filename)
#         event_counter.check_counts(expected)

#     assert_true(playing)
#     assert_true(paused)
#     assert_true(stopped)
#     assert_equal(playback.current_time, ts)
#     assert_greater(playback.current_time, 0)
#     assert_not_equal(playback.current_time_str, "00:00.00")
#     playback.current_time = 5
#     assert_equal(playback.current_time, 5)
#     assert_equal(playback.current_time_str, "00:05.00")
#     # test show/hide
#     playback.show()
#     ss = window.snapshot(show_manager.scene)
#     assert_not_equal(np.max(ss), 0)
#     playback.hide()
#     ss = window.snapshot(show_manager.scene)
#     assert_equal(np.max(ss), 0)


# def test_card_ui(interactive=False):
#     filename = "test_card_ui"
#     recording_filename = pjoin(DATA_DIR, filename + ".log.gz")
#     expected_events_counts_filename = pjoin(DATA_DIR, filename + ".json")

#     img_url = (
#         "https://raw.githubusercontent.com/fury-gl"
#         "/fury-communication-assets/main/fury-logo.png"
#     )

#     title = "FURY"
#     body = (
#         "FURY - Free Unified Rendering in pYthon."
#         "A software library for scientific visualization in Python."
#     )

#     card = ui.elements.Card2D(
#         image_path=img_url,
#         draggable=True,
#         title_text=title,
#         body_text=body,
#         image_scale=0.5,
#     )

#     # Assign the counter callback to every possible event.

#     event_counter = EventCounter()
#     event_counter.monitor(card)

#     npt.assert_equal(card.size, (400.0, 400.0))
#     npt.assert_equal(card.image.size[1], 200.0)
#     npt.assert_equal(card.title, title)
#     npt.assert_equal(card.body, body)
#     npt.assert_equal(card.color, (0.5, 0.5, 0.5))
#     npt.assert_equal(card.panel.position, (0, 0))

#     card.title = "Changed Title"
#     npt.assert_equal(card.title, "Changed Title")

#     card.body = "Changed Body"
#     npt.assert_equal(card.body, "Changed Body")

#     card.title = title
#     card.body = body
#     card.color = (1.0, 1.0, 1.0)
#     npt.assert_equal(card.color, (1.0, 1.0, 1.0))

#     card.resize((300, 300))
#     npt.assert_equal(card.image.size[1], 150.0)
#     current_size = (600, 600)
#     show_manager = window.ShowManager(size=current_size, title="FURY Card")
#     show_manager.scene.add(card)

#     if interactive:
#         show_manager.record_events_to_file(recording_filename)
#         print(list(event_counter.events_counts.items()))
#         event_counter.save(expected_events_counts_filename)
#     else:
#         show_manager.play_events_from_file(recording_filename)
#         expected = EventCounter.load(expected_events_counts_filename)
#         event_counter.check_counts(expected)


def test_spinbox_initialization():
    """Test SpinBox initial value clamping and child components."""
    spinbox = ui.SpinBox(size=(300, 200), min_val=-20, max_val=10, step=2)

    npt.assert_equal(spinbox.value, 10)
    npt.assert_equal(spinbox.textbox._message, "10")
    npt.assert_equal(spinbox.size, [300, 200])
    npt.assert_equal(isinstance(spinbox.textbox, ui.TextBox2D), True)
    npt.assert_equal(isinstance(spinbox.increment_button, ui.TexturedButton2D), True)
    npt.assert_equal(isinstance(spinbox.decrement_button, ui.TexturedButton2D), True)


def test_spinbox_value_clamping():
    """Test that SpinBox values are clamped to [min_val, max_val]."""
    spinbox = ui.SpinBox(size=(300, 200), min_val=-20, max_val=10, step=2)

    spinbox.value = 5
    npt.assert_equal(spinbox.value, 5)
    spinbox.value = 50
    npt.assert_equal(spinbox.value, 10)
    spinbox.value = -50
    npt.assert_equal(spinbox.value, -20)

    spinbox.min_val = -100
    spinbox.max_val = 100

    spinbox.value = 5
    npt.assert_equal(spinbox.value, 5)
    spinbox.value = 50
    npt.assert_equal(spinbox.value, 50)
    spinbox.value = -50
    npt.assert_equal(spinbox.value, -50)
    npt.assert_equal(spinbox.textbox._message, "-50")


def test_spinbox_buttons():
    """Test increment and decrement buttons step the value and fire on_change."""
    spinbox = ui.SpinBox(min_val=0, max_val=10, initial_val=4, step=3)
    changes = []
    spinbox.on_change = lambda sb: changes.append(sb.value)

    spinbox.increment_button.do_click()
    npt.assert_equal(spinbox.value, 7)
    spinbox.increment_button.do_click()
    npt.assert_equal(spinbox.value, 10)

    spinbox.decrement_button.do_click()
    npt.assert_equal(spinbox.value, 7)
    npt.assert_equal(changes, [7, 10, 7])


def test_spinbox_textbox_input():
    """Test typed textbox input updates the value when focus is lost."""
    spinbox = ui.SpinBox(min_val=0, max_val=100, initial_val=50)
    changes = []
    spinbox.on_change = lambda sb: changes.append(sb.value)

    spinbox.textbox.set_message("42")
    spinbox.textbox.on_blur(None)
    npt.assert_equal(spinbox.value, 42)

    spinbox.textbox.set_message("500")
    spinbox.textbox.on_blur(None)
    npt.assert_equal(spinbox.value, 100)

    spinbox.textbox.set_message("abc")
    spinbox.textbox.on_blur(None)
    npt.assert_equal(spinbox.value, 100)
    npt.assert_equal(spinbox.textbox._message, "100")
    npt.assert_equal(changes, [42, 100, 100])


def test_spinbox_textbox_signed_and_invalid_input():
    """Test negative, whitespace and invalid typed input."""
    spinbox = ui.SpinBox(min_val=-20, max_val=20, initial_val=0)

    spinbox.textbox.set_message("-5")
    spinbox.textbox.on_blur(None)
    npt.assert_equal(spinbox.value, -5)

    spinbox.textbox.set_message("-99")
    spinbox.textbox.on_blur(None)
    npt.assert_equal(spinbox.value, -20)

    spinbox.textbox.set_message(" 4")
    spinbox.textbox.on_blur(None)
    npt.assert_equal(spinbox.value, 4)

    for invalid in ["", "-", "²", "abc", "nan", "inf"]:
        spinbox.textbox.set_message(invalid)
        spinbox.textbox.on_blur(None)
        npt.assert_equal(spinbox.value, 4)


def test_spinbox_float_values():
    """Test float bounds, step and typed input."""
    spinbox = ui.SpinBox(min_val=-1.5, max_val=2.5, initial_val=0.5, step=0.5)

    spinbox.increment_button.do_click()
    npt.assert_equal(spinbox.value, 1.0)
    spinbox.decrement_button.do_click()
    spinbox.decrement_button.do_click()
    npt.assert_equal(spinbox.value, 0.0)

    spinbox.textbox.set_message("-1.25")
    spinbox.textbox.on_blur(None)
    npt.assert_equal(spinbox.value, -1.25)

    spinbox.textbox.set_message("9.75")
    spinbox.textbox.on_blur(None)
    npt.assert_equal(spinbox.value, 2.5)

    spinbox.textbox.set_message("2")
    spinbox.textbox.on_blur(None)
    npt.assert_equal(spinbox.value, 2)
    npt.assert_equal(spinbox.textbox._message, "2")


def test_spinbox_precision():
    """Test float values are rounded to ``precision`` decimal places."""
    spinbox = ui.SpinBox(min_val=0, max_val=1, initial_val=0.1, step=0.1)
    spinbox.increment_button.do_click()
    spinbox.increment_button.do_click()
    npt.assert_equal(spinbox.value, 0.3)
    npt.assert_equal(spinbox.textbox._message, "0.3")

    spinbox.textbox.set_message("0.4567")
    spinbox.textbox.on_blur(None)
    npt.assert_equal(spinbox.textbox._message, "0.46")

    spinbox = ui.SpinBox(min_val=0, max_val=10, initial_val=3.14159, precision=3)
    npt.assert_equal(spinbox.textbox._message, "3.142")

    spinbox = ui.SpinBox(
        min_val=0, max_val=1, initial_val=0.1, step=0.2, precision=None
    )
    spinbox.increment_button.do_click()
    npt.assert_equal(spinbox.textbox._message, str(0.1 + 0.2))


def test_spinbox_resize():
    """Test SpinBox resize updates child sizes and layout."""
    spinbox = ui.SpinBox(size=(160, 40), padding=4)

    spinbox.resize((200, 50))
    npt.assert_equal(spinbox.size, [200, 50])
    # Buttons are squares as tall as the textbox: 50 - 2 * 4 = 42.
    npt.assert_equal((42, 42), spinbox.button_size)
    npt.assert_equal((200 - 4 * 4 - 2 * 42, 42), spinbox.textbox_size)

    # Textbox, decrement and increment sit side by side on one row.
    offsets = {id(e): off for e, off in spinbox.panel.element_offsets}
    npt.assert_equal(offsets[id(spinbox.textbox)], (4, 4))
    npt.assert_equal(offsets[id(spinbox.decrement_button)], (4 + 100 + 4, 4))
    npt.assert_equal(offsets[id(spinbox.increment_button)], (4 + 100 + 4 + 42 + 4, 4))


def test_spinbox_padding():
    """Test that the padding argument sets the gaps instead of being overwritten."""
    spinbox = ui.SpinBox(size=(160, 40), padding=8)
    npt.assert_equal(spinbox.padding, 8)
    npt.assert_equal((24, 24), spinbox.button_size)
    npt.assert_equal((160 - 4 * 8 - 2 * 24, 24), spinbox.textbox_size)

    offsets = {id(e): off for e, off in spinbox.panel.element_offsets}
    npt.assert_equal(offsets[id(spinbox.textbox)], (8, 8))
    # The increment button ends one padding before the right edge.
    inc_x = offsets[id(spinbox.increment_button)][0]
    npt.assert_equal(inc_x + 24 + 8, 160)


def test_listbox_2d_functional_initialization():
    values = [
        "Item 1",
        "Item 2",
        "A extremely long string that will trigger the clip overflow algorithm",
    ]
    listbox = ui.ListBox2D(
        values=values, position=(0, 0), size=(200, 200), multiselection=True
    )

    npt.assert_equal(len(listbox.values), 3)
    npt.assert_equal(listbox.size, [200, 200])
    npt.assert_equal(len(listbox.slots), listbox.nb_slots)

    npt.assert_equal(listbox.slots[0].element, "Item 1")
    npt.assert_equal(listbox.slots[1].element, "Item 2")
    npt.assert_equal(
        listbox.slots[2].element,
        "A extremely long string that will trigger the clip overflow algorithm",
    )


def test_listbox_2d_visibility_and_scrollbar():
    values_few = ["Item 1", "Item 2"]
    values_many = [f"Item {i}" for i in range(50)]

    listbox_few = ui.ListBox2D(values=values_few, size=(100, 300))
    npt.assert_equal(listbox_few.scroll_bar.height, 1)
    npt.assert_equal(listbox_few.scroll_bar.actors[0].visible, False)

    listbox_many = ui.ListBox2D(values=values_many, size=(100, 300))
    npt.assert_equal(listbox_many.scroll_bar.actors[0].visible, True)
    assert listbox_many.scroll_bar.height > 0


def test_listbox_2d_selection_logic():
    values = ["Item 1", "Item 2", "Item 3"]
    listbox = ui.ListBox2D(values=values, size=(100, 300), multiselection=True)

    callbacks_triggered = []

    def on_change():
        callbacks_triggered.append(list(listbox.selected))

    listbox.on_change = on_change

    listbox.select(listbox.slots[0])
    npt.assert_equal(listbox.slots[0].selected, True)
    npt.assert_equal(listbox.selected, ["Item 1"])
    npt.assert_equal(callbacks_triggered[-1], ["Item 1"])

    listbox.select(listbox.slots[1], multiselect=True)
    npt.assert_equal(listbox.slots[1].selected, True)
    npt.assert_equal(listbox.selected, ["Item 1", "Item 2"])

    listbox.select(listbox.slots[2], multiselect=False)
    npt.assert_equal(listbox.slots[0].selected, False)
    npt.assert_equal(listbox.slots[1].selected, False)
    npt.assert_equal(listbox.slots[2].selected, True)
    npt.assert_equal(listbox.selected, ["Item 3"])


def test_listbox_2d_color_normalization():
    """Test ListBox2D normalizes hex / [0, 255] slot colors."""
    values = ["Item 1", "Item 2", "Item 3"]
    listbox = ui.ListBox2D(
        values=values,
        size=(100, 300),
        text_color="#0000FF",
        selected_color="#FF0000",
        unselected_color=(0, 255, 0),
    )

    slot = listbox.slots[0]
    npt.assert_array_almost_equal(slot.textblock.color, [0, 0, 1])

    slot.select()
    npt.assert_array_almost_equal(slot.background.color, [1, 0, 0])

    slot.deselect()
    npt.assert_array_almost_equal(slot.background.color, [0, 1, 0])


def test_listbox_2d_scrolling_logic():
    values = [f"Item {i}" for i in range(50)]
    listbox = ui.ListBox2D(values=values, size=(100, 300))

    npt.assert_equal(listbox.view_offset, 0)

    for _ in range(5):
        listbox.scroll_down()

    npt.assert_equal(listbox.view_offset, 5)
    npt.assert_equal(listbox.slots[0].element, "Item 5")

    for _ in range(2):
        listbox.scroll_up()

    npt.assert_equal(listbox.view_offset, 3)

    for _ in range(10):
        listbox.scroll_up()

    npt.assert_equal(listbox.view_offset, 0)


def test_listbox_2d_resize():
    values = [f"Item {i}" for i in range(10)]
    listbox = ui.ListBox2D(values=values, size=(100, 200))

    npt.assert_equal(listbox.size, [100, 200])

    new_size = (200, 400)
    listbox.resize(new_size)

    npt.assert_equal(listbox.size, [200, 400])
    npt.assert_equal(listbox.panel.size, new_size)

    new_scrollbar_width = int(new_size[0] / 20)
    expected_scroll_bar_x = int(new_size[0] - new_scrollbar_width - listbox.margin)
    npt.assert_equal(listbox._scroll_bar_x, expected_scroll_bar_x)

    expected_slot_width = int(new_size[0] - new_scrollbar_width - 3 * listbox.margin)
    npt.assert_equal(listbox.slot_width, expected_slot_width)

    npt.assert_equal(len(listbox.slots), listbox.nb_slots)


def test_ui_card2d_initialization():
    """Test Card2D initialization and layout logic."""
    img_path = read_viz_icons(fname="play.png")

    card = ui.Card2D(
        image_path=img_path,
        title_text="Test Title",
        body_text="Test Body",
        size=(400, 400),
        image_scale=0.5,
        padding=10,
        border_width=2,
    )

    npt.assert_equal(card.card_size, (400, 400))
    npt.assert_equal(card.title, "Test Title")
    npt.assert_equal(card.body, "Test Body")

    assert isinstance(card.image, ui.ImageContainer2D)
    assert isinstance(card.title_box, ui.TextBlock2D)
    assert isinstance(card.body_box, ui.TextBlock2D)
    assert isinstance(card.panel, ui.Panel2D)

    img_w = max(400 - 2 * 2, 1)
    img_h = max(int(0.5 * 400), 1)

    npt.assert_equal(card._image_size, (img_w, img_h))
    npt.assert_equal(card.image.size, (img_w, img_h))


def test_ui_card2d_properties():
    """Test Card2D getters and setters."""
    img_path = read_viz_icons(fname="play.png")

    card = ui.Card2D(
        image_path=img_path,
        title_text="Old Title",
        body_text="Old Body",
        bg_color=(1.0, 0.0, 0.0),
        bg_opacity=0.5,
    )

    card.title = "New Title"
    npt.assert_equal(card.title, "New Title")
    npt.assert_equal(card.title_box.message, "New Title")

    card.body = "New Body"
    npt.assert_equal(card.body, "New Body")
    npt.assert_equal(card.body_box.message, "New Body")

    card.color = (0.0, 1.0, 0.0)
    npt.assert_almost_equal(card.color, (0.0, 1.0, 0.0))

    card.opacity = 0.8
    npt.assert_almost_equal(card.opacity, 0.8)


def test_ui_card2d_resize():
    """Test Card2D resize propagates to internal components."""
    img_path = read_viz_icons(fname="play.png")

    card = ui.Card2D(image_path=img_path, size=(200, 200), border_width=0, padding=0)

    new_size = (300, 400)
    card.resize(new_size)

    npt.assert_equal(card.card_size, new_size)
    npt.assert_equal(card.panel.size, new_size)

    npt.assert_equal(card.image.size, (300, 200))
    npt.assert_equal(card._image_size, (300, 200))


def test_ui_card2d_events():
    """Test Card2D dragging events."""
    img_path = read_viz_icons(fname="play.png")

    card = ui.Card2D(image_path=img_path, position=(10, 10))

    event_press = window.PointerEvent(
        x=20, y=20, type=window.EventType.POINTER_DOWN, target="target"
    )
    card.left_button_pressed(event_press)

    npt.assert_array_almost_equal(card._drag_offset, [10, 10])

    event_drag = window.PointerEvent(
        x=50, y=60, type=window.EventType.POINTER_MOVE, target="target"
    )
    card.left_button_dragged(event_drag)

    npt.assert_array_almost_equal(card.get_position(), [40, 50])


def test_ui_textured_button_2d_visual(recording=False):
    states = {
        "default": read_viz_icons(fname="play.png"),
        "hover": read_viz_icons(fname="square.png"),
        "pressed": read_viz_icons(fname="pause.png"),
    }
    button = ui.TexturedButton2D(states=states, size=(50, 50), position=(300, 300))

    event_counter = VisualTest()
    event_counter.monitor(button)
    event_counter.record_or_test(
        pjoin(DATA_DIR, "test_ui_textured_button_2d.log.gz"),
        pjoin(DATA_DIR, "test_ui_textured_button_2d.json"),
        size=(600, 600),
        title="TexturedButton2D Visual Test",
        recording=recording,
    )


def test_ui_text_button_2d_visual(recording=False):
    button = ui.TextButton2D(label="Click Me", size=(120, 40), position=(300, 300))

    event_counter = VisualTest()
    event_counter.monitor(button)
    event_counter.record_or_test(
        pjoin(DATA_DIR, "test_ui_text_button_2d.log.gz"),
        pjoin(DATA_DIR, "test_ui_text_button_2d.json"),
        size=(600, 600),
        title="TextButton2D Visual Test",
        recording=recording,
    )


def test_ui_playback_panel_visual(recording=False):
    panel = ui.PlaybackPanel(width=400, position=(100, 100))

    event_counter = VisualTest()
    event_counter.monitor(panel)
    event_counter.record_or_test(
        pjoin(DATA_DIR, "test_ui_playback_panel_element.log.gz"),
        pjoin(DATA_DIR, "test_ui_playback_panel_element.json"),
        size=(600, 600),
        title="PlaybackPanel Visual Test",
        recording=recording,
    )


def test_ui_textbox2d_variations(recording=False):
    for multiline in [False, True]:
        filename = f"test_ui_textbox2d_multiline_{multiline}"
        textbox = ui.TextBox2D(
            20, 5 if multiline else 1, text="Type here...", position=(300, 300)
        )

        event_counter = VisualTest()
        event_counter.monitor(textbox)
        event_counter.record_or_test(
            pjoin(DATA_DIR, filename + ".log.gz"),
            pjoin(DATA_DIR, filename + ".json"),
            size=(600, 600),
            title=f"TextBox2D Multiline {multiline}",
            recording=recording,
        )


def test_ui_line_double_slider_2d_visual(recording=False):
    slider = ui.LineDoubleSlider2D(
        line_width=5,
        outer_radius=10,
        length=250,
        initial_values=(20, 80),
        min_value=0,
        max_value=100,
        position=(300, 300),
    )

    event_counter = VisualTest()
    event_counter.monitor(slider)
    event_counter.record_or_test(
        pjoin(DATA_DIR, "test_ui_line_double_slider_element.log.gz"),
        pjoin(DATA_DIR, "test_ui_line_double_slider_element.json"),
        size=(600, 600),
        title="LineDoubleSlider2D Visual Test",
        recording=recording,
    )


def test_ui_ring_slider_2d_visual(recording=False):
    slider = ui.RingSlider2D(
        initial_value=45,
        min_value=0,
        max_value=360,
    )

    event_counter = VisualTest()
    event_counter.monitor(slider)
    event_counter.record_or_test(
        pjoin(DATA_DIR, "test_ui_ring_slider_element.log.gz"),
        pjoin(DATA_DIR, "test_ui_ring_slider_element.json"),
        size=(600, 600),
        title="RingSlider2D Visual Test",
        recording=recording,
    )


def test_ui_range_slider_visual(recording=False):
    slider = ui.RangeSlider(
        range_slider_center=(300, 320),
        value_slider_center=(300, 280),
        min_value=0,
        max_value=100,
    )

    event_counter = VisualTest()
    event_counter.monitor(slider)
    event_counter.record_or_test(
        pjoin(DATA_DIR, "test_ui_range_slider_element.log.gz"),
        pjoin(DATA_DIR, "test_ui_range_slider_element.json"),
        size=(600, 600),
        title="RangeSlider Visual Test",
        recording=recording,
    )


def test_ui_combobox2d_visual(recording=False):
    combobox = ui.ComboBox2D(
        items=[
            "Option A",
            "Option B",
            "Option C",
            "Option D",
            "Option E",
            "Option F",
            "Option Very Very Very Very Big",
        ],
        position=(300, 300),
    )

    event_counter = VisualTest()
    event_counter.monitor(combobox)
    event_counter.record_or_test(
        pjoin(DATA_DIR, "test_ui_combobox_element.log.gz"),
        pjoin(DATA_DIR, "test_ui_combobox_element.json"),
        size=(600, 600),
        title="ComboBox2D Visual Test",
        recording=recording,
    )


def test_ui_listbox2d_visual(recording=False):
    listbox = ui.ListBox2D(
        values=[
            "First",
            "Second",
            "Third",
            "Fourth",
            "Very Very Very Very Big Line",
            "Fifth",
            "Sixth",
        ],
        size=(150, 150),
        position=(300, 300),
    )

    event_counter = VisualTest()
    event_counter.monitor(listbox)
    event_counter.record_or_test(
        pjoin(DATA_DIR, "test_ui_listbox_element.log.gz"),
        pjoin(DATA_DIR, "test_ui_listbox_element.json"),
        size=(600, 600),
        title="ListBox2D Visual Test",
        recording=recording,
    )


def test_ui_card2d_visual(recording=False):
    img_path = read_viz_icons(fname="play.png")
    card = ui.Card2D(
        image_path=img_path, size=(200, 250), border_width=1, position=(300, 300)
    )

    event_counter = VisualTest()
    event_counter.monitor(card)
    event_counter.record_or_test(
        pjoin(DATA_DIR, "test_ui_card_element.log.gz"),
        pjoin(DATA_DIR, "test_ui_card_element.json"),
        size=(600, 600),
        title="Card2D Visual Test",
        recording=recording,
    )


def test_ui_tree2d_initialization():
    """Test Tree2D initialization and structure parsing."""
    structure = [{"Root": ["Child1", "Child2"]}]
    tree = ui.elements.Tree2D(structure=structure, tree_name="TestTree")

    npt.assert_equal(tree.tree_name, "TestTree")
    npt.assert_equal(len(tree.nodes_dict), 3)
    assert "Root" in tree.nodes_dict
    assert "Child1" in tree.nodes_dict
    assert "Child2" in tree.nodes_dict

    root_node = tree.nodes_dict["Root"]
    assert root_node.parent is tree.base_node
    assert len(root_node._children) > 0
    assert tree.base_node.expandable is False
    assert tree.base_node.expanded is True


def test_ui_treenode2d_add_content():
    """Test adding content to a TreeNode2D via Tree2D."""
    structure = [{"Root": []}]
    tree = ui.elements.Tree2D(structure=structure, tree_name="TestTree")

    text_block = ui.TextBlock2D(text="My Content", size=(50, 50))
    tree.add_content("Root", text_block, (0.5, 0.5))

    root_node = tree.select_node("Root")
    assert text_block in root_node.content_panel._elements


def test_ui_tree2d_events():
    """Test Tree2D dragging events."""
    structure = [{"Root": []}]
    tree = ui.elements.Tree2D(
        structure=structure, tree_name="TestTree", position=(10, 10)
    )

    event_press = window.PointerEvent(
        x=20, y=20, type=window.EventType.POINTER_DOWN, target="target"
    )
    tree.base_node.left_button_pressed(event_press)

    npt.assert_array_almost_equal(tree.base_node._drag_offset, [10, 10])

    event_drag = window.PointerEvent(
        x=50, y=60, type=window.EventType.POINTER_MOVE, target="target"
    )
    tree.base_node.left_button_dragged(event_drag)

    npt.assert_array_almost_equal(tree.base_node.get_position(), [40, 50])


def test_ui_treenode2d_selection_logic():
    """Test TreeNode2D selection toggle and callbacks."""
    structure = [{"Root": []}]
    tree = ui.elements.Tree2D(structure=structure, tree_name="TestTree")
    root_node = tree.nodes_dict["Root"]

    callback_tracker = {"selected": False, "deselected": False}

    def on_select(node):
        callback_tracker["selected"] = True

    def on_deselect(node):
        callback_tracker["deselected"] = True

    root_node.on_node_select = on_select
    root_node.on_node_deselect = on_deselect

    assert root_node.selected is False

    root_node.select_node(None)
    assert root_node.selected is True
    assert callback_tracker["selected"] is True
    npt.assert_array_almost_equal(root_node.color, root_node.selected_color)

    root_node.select_node(None)
    assert root_node.selected is False
    assert callback_tracker["deselected"] is True
    npt.assert_array_almost_equal(root_node.color, root_node.unselected_color)


def test_ui_treenode2d_expand_collapse_logic():
    """Test TreeNode2D expansion and collapsing logic."""
    structure = [{"Root": ["Child1"]}]
    tree = ui.elements.Tree2D(structure=structure, tree_name="TestTree")
    root_node = tree.nodes_dict["Root"]

    assert root_node.expanded is False
    assert root_node.content_panel.actors[0].visible is False
    assert root_node.button.toggled is False

    event_click = window.PointerEvent(
        x=10, y=10, type=window.EventType.POINTER_DOWN, target="target"
    )

    root_node.toggle_view(event_click)
    assert root_node.expanded is True
    assert root_node.content_panel.actors[0].visible is True
    assert root_node.button.toggled is True

    root_node.toggle_view(event_click)
    assert root_node.expanded is False
    assert root_node.content_panel.actors[0].visible is False
    assert root_node.button.toggled is False


def test_ui_treenode2d_button_properties():
    """Test TreeNode2D button properties and position."""
    tree_start = ui.elements.Tree2D(structure=[{"Root": []}], button_position="start")
    node_start = tree_start.nodes_dict["Root"]
    assert node_start.button_position == "start"

    tree_end = ui.elements.Tree2D(structure=[{"Root": []}], button_position="end")
    node_end = tree_end.nodes_dict["Root"]
    assert node_end.button_position == "end"

    btn_x_start = node_start.button.get_position()[0]
    btn_x_end = node_end.button.get_position()[0]
    assert btn_x_start < btn_x_end


def test_ui_tree2d_scrolling_logic():
    """Test Tree2D scrollbar dragging and scrolling logic."""
    structure = [{"Root": [f"Child{i}" for i in range(20)]}]
    tree = ui.elements.Tree2D(
        structure=structure, tree_name="TestTree", size=(200, 200)
    )

    root_node = tree.nodes_dict["Root"]
    root_node.expanded = True
    tree.update_scrollbar()

    npt.assert_equal(tree.view_offset, 0)

    event_press = window.PointerEvent(
        x=0, y=50, type=window.EventType.POINTER_DOWN, target="target"
    )
    tree.scroll_click_callback(event_press)
    npt.assert_equal(tree.scroll_init_position, 50)
    npt.assert_array_almost_equal(tree.scroll_bar.color, tree.scroll_bar_active_color)

    event_drag = window.PointerEvent(
        x=0, y=100, type=window.EventType.POINTER_MOVE, target="target"
    )
    tree.scroll_drag_callback(event_drag)
    npt.assert_equal(tree.scroll_init_position, 100)

    assert tree.view_offset > 0

    event_release = window.PointerEvent(
        x=0, y=100, type=window.EventType.POINTER_UP, target="target"
    )
    tree.scroll_release_callback(event_release)
    npt.assert_array_almost_equal(tree.scroll_bar.color, tree.scroll_bar_inactive_color)


def test_ui_tree2d_wheel_scrolling_logic():
    """Test Tree2D wheel scrolling logic."""
    structure = [{"Root": [f"Child{i}" for i in range(20)]}]
    tree = ui.elements.Tree2D(
        structure=structure, tree_name="TestTree", size=(200, 200)
    )

    root_node = tree.nodes_dict["Root"]
    root_node.expanded = True
    tree.update_scrollbar()

    npt.assert_equal(tree.view_offset, 0)

    class MockWheelEvent:
        def __init__(self, dy):
            self.dy = dy

    event_up = MockWheelEvent(dy=1)
    tree.wheel_scroll(event_up)

    assert tree.view_offset == tree.base_node.child_height

    event_down = MockWheelEvent(dy=-1)
    tree.wheel_scroll(event_down)

    npt.assert_equal(tree.view_offset, 0)


def _click_event():
    """Build a real left-button pointer-down event for triggering handlers."""
    return window.PointerEvent(
        x=0, y=0, type=window.EventType.POINTER_DOWN, target="target"
    )


def test_button_group_not_public_but_subclasses_are():
    """ButtonGroup is internal; Checkbox and RadioButton are public."""
    assert not hasattr(ui, "ButtonGroup")
    assert hasattr(ui, "Checkbox")
    assert hasattr(ui, "RadioButton")


def test_checkbox_uses_lucide_state_icons():
    """Checkbox buttons load the four Lucide square state textures."""
    checkbox = ui.Checkbox(labels=["A"])

    button = checkbox.options["A"][0]
    npt.assert_equal(
        sorted(button.texture_map.keys()),
        ["default", "pressed", "pressed-selected", "selected"],
    )


def test_radio_button_uses_lucide_state_icons():
    """RadioButton buttons load the four Lucide circle state textures."""
    radio = ui.RadioButton(labels=["A"])

    button = radio.options["A"][0]
    npt.assert_equal(
        sorted(button.texture_map.keys()),
        ["default", "pressed", "pressed-selected", "selected"],
    )


def test_toggle_button_resolves_selected_state_icons():
    """A four-state toggle button resolves keys from selected x interaction."""
    states = {
        "default": read_viz_icons(fname="square.png"),
        "selected": read_viz_icons(fname="square-check.png"),
        "pressed": read_viz_icons(fname="square-pressed.png"),
        "pressed-selected": read_viz_icons(fname="square-check-pressed.png"),
    }
    button = ui.TexturedButton2D(states=states, size=(24, 24), is_toggle=True)

    keys = button.texture_map
    npt.assert_equal(button.resolve_state_key(keys), "default")

    button.is_hovered = True
    npt.assert_equal(button.resolve_state_key(keys), "pressed")

    button.is_hovered = False
    button.toggled = True
    npt.assert_equal(button.resolve_state_key(keys), "selected")

    button.is_hovered = True
    npt.assert_equal(button.resolve_state_key(keys), "pressed-selected")


def test_checkbox_toggle_swaps_displayed_texture():
    """Toggling a checkbox option swaps the shown texture to the selected one."""
    checkbox = ui.Checkbox(labels=["A"])
    button = checkbox.options["A"][0]

    default_tex = button.texture_map["default"]
    selected_tex = button.texture_map["selected"]

    assert button.child.actor.material.map.texture is default_tex
    button.do_click()
    assert button.child.actor.material.map.texture is selected_tex


def test_checkbox_initialization():
    """Checkbox builds an option per label with the right initial state."""
    checkbox = ui.Checkbox(
        labels=["Red", "Green", "Blue"],
        checked_labels=["Green"],
        position=(40, 40),
    )

    npt.assert_equal(checkbox.labels, ["Red", "Green", "Blue"])
    npt.assert_equal(sorted(checkbox.options.keys()), ["Blue", "Green", "Red"])
    npt.assert_equal(checkbox.checked_labels, ["Green"])

    for label, (button, text) in checkbox.options.items():
        assert isinstance(button, ui.TexturedButton2D)
        assert isinstance(text, ui.TextBlock2D)
        npt.assert_equal(button.toggled, label == "Green")


def test_checkbox_allows_multiple_selections():
    """Clicking checkbox options toggles them independently."""
    checkbox = ui.Checkbox(labels=["A", "B", "C"], checked_labels=["A"])

    changed = []
    checkbox.on_change = lambda group: changed.append(list(group.checked_labels))

    checkbox.options["B"][0].do_click()
    checkbox.options["C"][0].do_click()
    npt.assert_equal(sorted(checkbox.checked_labels), ["A", "B", "C"])

    checkbox.options["A"][0].do_click()
    npt.assert_equal(sorted(checkbox.checked_labels), ["B", "C"])

    # on_change fired once per click with the state at that time.
    npt.assert_equal(len(changed), 3)
    npt.assert_equal(sorted(changed[-1]), ["B", "C"])


def test_checkbox_click_on_label_toggles_option():
    """Clicking an option's text label toggles it, like clicking the button."""
    checkbox = ui.Checkbox(labels=["A", "B"])
    _, text = checkbox.options["A"]

    text.on_left_mouse_button_clicked(_click_event())
    npt.assert_equal(checkbox.checked_labels, ["A"])
    assert checkbox.options["A"][0].toggled is True

    text.on_left_mouse_button_clicked(_click_event())
    npt.assert_equal(checkbox.checked_labels, [])


def test_checkbox_select_and_deselect_helpers():
    """select() and deselect() update state and the button toggle."""
    checkbox = ui.Checkbox(labels=["A", "B"])

    checkbox.select("A")
    npt.assert_equal(checkbox.checked_labels, ["A"])
    assert checkbox.options["A"][0].toggled is True

    # Selecting again does not duplicate the label.
    checkbox.select("A")
    npt.assert_equal(checkbox.checked_labels, ["A"])

    checkbox.deselect("A")
    npt.assert_equal(checkbox.checked_labels, [])
    assert checkbox.options["A"][0].toggled is False


def test_checkbox_horizontal_layout_has_no_overlap():
    """In horizontal layout each option starts after the previous label."""
    checkbox = ui.Checkbox(
        labels=["Small", "Medium", "Large"],
        orientation="horizontal",
        font_size=20,
    )

    prev_text_right = None
    for label in checkbox.labels:
        button, text = checkbox.options[label]
        button_left = button.get_position()[0]
        if prev_text_right is not None:
            assert button_left >= prev_text_right
        prev_text_right = text.get_position()[0] + text.size[0]


def test_checkbox_vertical_layout_stacks_options():
    """In vertical layout options share an x and increase in y."""
    checkbox = ui.Checkbox(
        labels=["A", "B", "C"], orientation="vertical", position=(30, 30)
    )

    xs = [checkbox.options[lbl][0].get_position()[0] for lbl in checkbox.labels]
    ys = [checkbox.options[lbl][0].get_position()[1] for lbl in checkbox.labels]

    npt.assert_array_almost_equal(xs, [xs[0]] * 3)
    assert ys[0] < ys[1] < ys[2]


def test_checkbox_orientation_validation():
    """An unknown orientation raises a ValueError."""
    with npt.assert_raises(ValueError):
        ui.Checkbox(labels=["A"], orientation="diagonal")


def test_checkbox_visual_snapshot():
    """A checkbox renders visible marks against the scene."""
    checkbox = ui.Checkbox(
        labels=["Red", "Green", "Blue"],
        checked_labels=["Green"],
        position=(60, 60),
    )
    scene = window.Scene()
    scene.add(checkbox)

    arr = window.snapshot(scene=scene, fname=None, return_array=True)
    report = window.analyze_snapshot(arr, find_objects=True)
    assert report.objects >= 1


def test_checkbox_text_color_applies_to_labels():
    """A custom text color is applied to the option labels."""
    checkbox = ui.Checkbox(labels=["A", "B"], text_color=(0, 1, 0))

    for _, text in checkbox.options.values():
        npt.assert_array_almost_equal(text.color[:3], (0.0, 1.0, 0.0))


def test_radio_button_initialization():
    """RadioButton builds an option per label with a single initial choice."""
    radio = ui.RadioButton(
        labels=["Low", "Medium", "High"],
        checked_labels=["Medium"],
        position=(40, 40),
    )

    npt.assert_equal(radio.labels, ["Low", "Medium", "High"])
    npt.assert_equal(radio.checked_labels, ["Medium"])
    npt.assert_equal(radio.options["Medium"][0].toggled, True)
    npt.assert_equal(radio.options["Low"][0].toggled, False)


def test_radio_button_enforces_single_selection():
    """Selecting a radio option clears the previously selected one."""
    radio = ui.RadioButton(labels=["X", "Y", "Z"], checked_labels=["X"])

    changed = []
    radio.on_change = lambda group: changed.append(list(group.checked_labels))

    radio.options["Y"][0].do_click()
    npt.assert_equal(radio.checked_labels, ["Y"])
    npt.assert_equal(radio.options["X"][0].toggled, False)
    npt.assert_equal(radio.options["Y"][0].toggled, True)

    radio.options["Z"][0].do_click()
    npt.assert_equal(radio.checked_labels, ["Z"])
    npt.assert_equal(
        [radio.options[lbl][0].toggled for lbl in radio.labels],
        [False, False, True],
    )

    npt.assert_equal(changed, [["Y"], ["Z"]])


def test_radio_button_reclicking_selected_keeps_it_selected():
    """Clicking the already-selected radio option leaves it selected."""
    radio = ui.RadioButton(labels=["X", "Y"], checked_labels=["X"])

    radio.options["X"][0].do_click()
    npt.assert_equal(radio.checked_labels, ["X"])
    npt.assert_equal(radio.options["X"][0].toggled, True)


def test_radio_button_rejects_multiple_preselected():
    """Preselecting more than one radio option raises a ValueError."""
    with npt.assert_raises(ValueError):
        ui.RadioButton(labels=["A", "B"], checked_labels=["A", "B"])
    # A generator with more than one item is rejected too (not just lists).
    with npt.assert_raises(ValueError):
        ui.RadioButton(labels=["A", "B"], checked_labels=(x for x in ["A", "B"]))


def test_radio_button_accepts_generator_checked_labels():
    """checked_labels may be a one-shot generator, not only a sized sequence."""
    radio = ui.RadioButton(
        labels=["A", "B", "C"],
        checked_labels=(label for label in ["B"]),
    )
    npt.assert_equal(radio.checked_labels, ["B"])
    npt.assert_equal(radio.options["B"][0].toggled, True)


def test_button_group_construction_emits_no_warning():
    """Building a Checkbox/RadioButton must not warn (text layout succeeds)."""
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        ui.Checkbox(labels=["A", "B"], orientation="vertical")
        ui.Checkbox(labels=["A", "B"], orientation="horizontal")
        ui.RadioButton(labels=["A", "B"], checked_labels=["A"])
    messages = [str(w.message) for w in caught]
    npt.assert_equal(messages, [])


def test_radio_button_horizontal_layout_has_no_overlap():
    """In horizontal layout each radio option starts after the previous label."""
    radio = ui.RadioButton(
        labels=["Small", "Medium", "Large"],
        orientation="horizontal",
        font_size=20,
    )

    prev_text_right = None
    for label in radio.labels:
        button, text = radio.options[label]
        if prev_text_right is not None:
            assert button.get_position()[0] >= prev_text_right
        prev_text_right = text.get_position()[0] + text.size[0]


def test_radio_button_visual_snapshot():
    """A radio button renders visible marks against the scene."""
    radio = ui.RadioButton(
        labels=["Low", "Medium", "High"],
        checked_labels=["Medium"],
        position=(60, 60),
    )
    scene = window.Scene()
    scene.add(radio)

    arr = window.snapshot(scene=scene, fname=None, return_array=True)
    report = window.analyze_snapshot(arr, find_objects=True)
    assert report.objects >= 1


def test_icon2d_shows_named_icon():
    """Icon2D displays the coverage of the named Lucide icon at the given size."""
    icon = ui.Icon2D("house", position=(10, 20), size=(48, 48))
    pack_img = load_image(read_viz_icons(fname="house.png"))

    npt.assert_equal(icon.name, "house")
    npt.assert_array_equal(icon.size, (48, 48))
    npt.assert_array_equal(icon.img[..., 3], pack_img[..., 3])
    npt.assert_array_equal(icon.img[..., :3], 255)


def test_icon2d_name_setter_swaps_icon():
    """Assigning a new name replaces the displayed image."""
    icon = ui.Icon2D("play")
    play_alpha = icon.img[..., 3]

    icon.name = "pause"

    npt.assert_equal(icon.name, "pause")
    pause_img = load_image(read_viz_icons(fname="pause.png"))
    npt.assert_array_equal(icon.img[..., 3], pause_img[..., 3])
    assert not np.array_equal(icon.img[..., 3], play_alpha)


def test_icon2d_color_accepts_any_normalize_colors_form():
    """Icon2D renders the Lucide grey by default and accepts any color form."""
    kwargs = {"position": (20, 20), "size": (128, 128)}
    default = ui.Icon2D("square", **kwargs)
    npt.assert_allclose(default.color, 68 / 255)

    icons = [
        (default, (68, 68, 68)),
        (ui.Icon2D("square", color="#00FF00", **kwargs), (0, 255, 0)),
        (ui.Icon2D("square", color=(0, 255, 0), **kwargs), (0, 255, 0)),
        (ui.Icon2D("square", color=(0.0, 1.0, 0.0), **kwargs), (0, 255, 0)),
    ]
    recolored = ui.Icon2D("square", **kwargs)
    recolored.color = "#00FF00"
    icons.append((recolored, (0, 255, 0)))

    for icon, expected in icons:
        scene = window.Scene(background=(1, 1, 1, 1))
        scene.add(icon)
        arr = window.snapshot(scene=scene, fname=None, return_array=True)
        rgb = arr[..., :3].reshape(-1, 3).astype(int)
        npt.assert_allclose(rgb[rgb.sum(axis=1).argmin()], expected, atol=3)


def test_icon2d_unknown_name():
    """Unknown icon names raise a FileNotFoundError that says where to look."""
    with npt.assert_raises_regex(FileNotFoundError, r"lucide\.dev/icons"):
        ui.Icon2D("not-an-icon-name")

    icon = ui.Icon2D("play")
    with npt.assert_raises_regex(FileNotFoundError, r"lucide\.dev/icons"):
        icon.name = "not-an-icon-name"
    npt.assert_equal(icon.name, "play")


def test_textured_button_2d_icon_states():
    """Icon states are tinted per state and each state may use another icon."""
    states = {
        "default": {"icon": "heart", "color": "#102030"},
        "hover": {"icon": "heart", "color": (64, 80, 96)},
        "pressed": {"icon": "bookmark", "color": (1.0, 0.0, 0.0)},
    }
    button = ui.TexturedButton2D(states=states, is_toggle=True)

    def shown_glyph():
        """
        Read the displayed texture of the button.

        Returns
        -------
        tuple of ndarray
            The alpha channel and the unique RGB colors of the painted pixels.
        """
        data = button.child.actor.material.map.texture.data
        return data[..., 3], np.unique(data[data[..., 3] > 0, :3], axis=0)

    heart_alpha, colors = shown_glyph()
    npt.assert_array_equal(colors, [(16, 32, 48)])

    button.is_hovered = True
    button.update_visual_state()
    alpha, colors = shown_glyph()
    npt.assert_array_equal(colors, [(64, 80, 96)])
    npt.assert_array_equal(alpha, heart_alpha)

    button.do_click()
    alpha, colors = shown_glyph()
    npt.assert_array_equal(colors, [(255, 0, 0)])
    assert not np.array_equal(alpha, heart_alpha)


def test_card2d_actions_are_toggle_buttons_below_the_text():
    """Card2D builds one toggle icon button per action, in a footer row."""
    card = ui.Card2D(
        read_viz_icons(fname="play.png"),
        title_text="Title",
        body_text="Body",
        size=(300, 320),
        actions=["heart", "bookmark"],
    )

    npt.assert_equal(list(card.actions), ["heart", "bookmark"])
    heart, bookmark = card.actions.values()
    assert isinstance(heart, ui.TexturedButton2D)

    heart_x, heart_y = heart.get_position()
    bookmark_x, bookmark_y = bookmark.get_position()
    body_x, body_y = card.body_box.get_position()
    npt.assert_equal(heart_y, bookmark_y)
    assert bookmark_x > heart_x
    assert heart_y >= body_y + card.body_box.size[1]
    assert heart_y + heart.size[1] <= card.get_position()[1] + card.card_size[1]

    heart.do_click()
    npt.assert_equal(heart.toggled, True)
    npt.assert_equal(bookmark.toggled, False)


def test_card2d_without_actions_has_no_footer():
    """A card without actions leaves the room an action row would take."""
    image = read_viz_icons(fname="play.png")
    plain = ui.Card2D(image, size=(300, 320))
    with_actions = ui.Card2D(image, size=(300, 320), actions=["heart"])

    npt.assert_equal(plain.actions, {})
    assert plain.body_box.size[1] > with_actions.body_box.size[1]


def test_textured_button_2d_selected_icon_states_are_filled():
    """Selected icon states show the filled glyph."""
    states = {
        "default": {"icon": "heart"},
        "selected": {"icon": "heart", "color": "#F43F5E"},
        "pressed-selected": {"icon": "heart"},
    }
    button = ui.TexturedButton2D(states=states, is_toggle=True)

    def painted_pixels(state):
        """
        Count the pixels a state texture paints.

        Parameters
        ----------
        state : str
            Name of the button state.

        Returns
        -------
        int
            Number of pixels with a non-zero alpha.
        """
        return np.count_nonzero(button.texture_map[state].data[..., 3])

    assert painted_pixels("selected") > painted_pixels("default")
    npt.assert_equal(painted_pixels("pressed-selected"), painted_pixels("selected"))

    button.do_click()
    shown = button.child.actor.material.map.texture.data
    npt.assert_array_equal(shown, button.texture_map["selected"].data)
    npt.assert_array_equal(
        np.unique(shown[shown[..., 3] > 0, :3], axis=0), [(244, 63, 94)]
    )


def test_textured_button_2d_filled_icon_name_is_not_suffixed_twice():
    """A ``-filled`` icon name in a filled state is used as given."""
    states = {
        "default": {"icon": "heart-filled"},
        "selected": {"icon": "heart-filled"},
        "pressed-selected": {"icon": "heart-filled"},
    }
    button = ui.TexturedButton2D(states=states, is_toggle=True)
    expected = ui.Icon2D("heart-filled").img[..., 3]

    for state in states:
        npt.assert_array_equal(button.texture_map[state].data[..., 3], expected)


def test_icon2d_filled_variant():
    """The ``-filled`` suffix selects the filled version of any icon."""
    outline = ui.Icon2D("star")
    filled = ui.Icon2D("star-filled")

    npt.assert_equal(filled.name, "star-filled")
    assert np.count_nonzero(filled.img[..., 3]) > np.count_nonzero(outline.img[..., 3])


def test_card2d_toggled_action_is_filled_and_highlighted():
    """A liked card action turns into the solid highlighted icon."""
    card = ui.Card2D(read_viz_icons(fname="play.png"), actions=["heart"])
    heart = card.actions["heart"]

    idle = heart.child.actor.material.map.texture.data
    heart.do_click()
    liked = heart.child.actor.material.map.texture.data

    assert np.count_nonzero(liked[..., 3]) > np.count_nonzero(idle[..., 3])
    npt.assert_array_equal(
        np.unique(liked[liked[..., 3] > 0, :3], axis=0), [(244, 63, 94)]
    )


def test_card2d_actions_with_float_sizes_and_borders(tmp_path):
    """Action buttons stay laid out for aspect-ratio cards and float sizes."""
    image = read_viz_icons(fname="play.png")
    large_image = str(tmp_path / "large.png")
    save_image(np.full((200, 200, 4), 255, dtype=np.uint8), large_image)
    actions = ["heart", "bookmark"]

    aspect = ui.Card2D(large_image, maintain_aspect=True, actions=actions)
    floats = ui.Card2D(image, size=(300.0, 320.0), actions=actions)
    floats.resize((310.0, 330.0))
    bordered = ui.Card2D(image, size=(300, 320), border_width=12, actions=actions)

    for card in (aspect, floats, bordered):
        heart, bookmark = card.actions.values()
        assert bookmark.get_position()[0] > heart.get_position()[0]
        npt.assert_equal(heart.get_position()[1], bookmark.get_position()[1])

    border = bordered.border_width
    heart = bordered.actions["heart"]
    assert heart.get_position()[0] >= bordered.get_position()[0] + border
    body = bordered.body_box
    assert heart.get_position()[1] >= body.get_position()[1] + body.size[1]


def test_card2d_actions_must_be_unique():
    """Repeating an action name is an error instead of a silent merge."""
    with npt.assert_raises_regex(ValueError, "unique"):
        ui.Card2D(read_viz_icons(fname="play.png"), actions=["heart", "heart"])


def test_card2d_actions_must_fit_the_card():
    """Cards too narrow or too short for the action row raise a ValueError."""
    image = read_viz_icons(fname="play.png")
    too_small = [
        ((100, 400), ["heart", "bookmark", "share-2"]),
        ((300, 100), ["heart"]),
    ]
    for size, actions in too_small:
        with npt.assert_raises_regex(ValueError, "actions"):
            ui.Card2D(image, size=size, actions=actions)

    card = ui.Card2D(image, size=(300, 320), actions=["heart"])
    with npt.assert_raises_regex(ValueError, "actions"):
        card.resize((300, 100))
    npt.assert_equal(card.card_size, (300, 320))

    ui.Card2D(image, size=(30, 30))


def test_card2d_action_click_toggles_without_dragging_the_card():
    """Clicking and dragging on an action toggles it and never moves the card."""
    card = ui.Card2D(
        read_viz_icons(fname="play.png"),
        position=(10, 10),
        size=(200, 200),
        actions=["heart"],
    )
    heart = card.actions["heart"]
    scene = window.Scene()
    scene.add(card)

    show_m = window.ShowManager(scene=scene, size=(400, 400), window_type="offscreen")
    try:
        show_m.render()
        show_m.window.draw()

        x, y = heart.get_position() + np.asarray(heart.size) / 2
        target = show_m.renderer.get_pick_info((x, y))["world_object"]
        assert target is heart.child.actor

        for event_type, offset in (
            (window.EventType.POINTER_DOWN, 0),
            (window.EventType.POINTER_DRAG, 30),
            (window.EventType.POINTER_UP, 30),
        ):
            event = window.PointerEvent(
                x=x + offset, y=y + offset, type=event_type, target=target, button=1
            )
            show_m.renderer.dispatch_event(event)
    finally:
        show_m.close()

    npt.assert_equal(heart.toggled, True)
    npt.assert_equal(card._drag_offset, None)
    npt.assert_array_almost_equal(card.get_position(), [10, 10])


def test_icon_state_needs_an_icon_key():
    """A state dictionary without an icon name is a ValueError."""
    with npt.assert_raises_regex(ValueError, "no 'icon' key"):
        ui.TexturedButton2D(states={"default": {"color": "#FF0000"}})


def test_loader_rejects_non_string_message():
    """The constructor and the message setter accept only a string or None."""
    with npt.assert_raises_regex(TypeError, "message must be a string or None"):
        ui.Loader2D(message=1)
    loader = ui.Loader2D()
    with npt.assert_raises_regex(TypeError, "message must be a string or None"):
        loader.message = 1


def test_loader_rendering_message_and_visibility(ui_context):
    """A reusable loader dims its scene without dimming its arcs or message."""
    scene = window.Scene(background=(0.3, 0.4, 0.2))
    show_m = window.ShowManager(
        scene=scene, size=(320, 240), pixel_ratio=1, window_type="offscreen"
    )
    try:
        show_m.window.draw()
        original = show_m.snapshot()
        loader = ui.Loader2D(size=(320, 240), message="Reading\nvolume")
        scene.add(loader)
        show_m.window.draw()
        initial = show_m.snapshot()

        assert np.all(initial[8:20, 8:20, :3] > 0)
        assert np.all(initial[8:20, 8:20, :3] < original[8:20, 8:20, :3])
        text_region = initial[180:, :, :3]
        assert np.count_nonzero(np.all(text_region > 220, axis=-1)) > 20
        blue_pixels = (
            (initial[..., 2] > 240) & (initial[..., 0] < 20) & (initial[..., 1] < 20)
        )
        blue_y, blue_x = np.nonzero(blue_pixels)
        blue_distances = np.hypot(blue_x + 0.5 - 160, blue_y + 0.5 - 120)
        assert blue_distances.min() > 54
        assert 59 < blue_distances.max() < 61

        loader.advance(0.25)
        show_m.window.draw()
        advanced = show_m.snapshot()
        assert not np.array_equal(initial[68:173, 108:213], advanced[68:173, 108:213])

        loader.message = None
        show_m.window.draw()
        assert loader.message == ""
        assert not np.any(np.all(show_m.snapshot()[180:, :, :3] > 220, axis=-1))

        loader.set_visibility(False)
        loader.message = "Ready\nagain"
        show_m.window.draw()
        npt.assert_array_equal(show_m.snapshot(), original)
        assert not loader.text.actor.visible
    finally:
        show_m.close()


CENTER = {"x_anchor": Anchor.CENTER, "y_anchor": Anchor.CENTER}


def _press(element, x, y):
    element.mouse_button_down_callback(
        PointerEvent(type="pointer_down", x=x, y=y, button=1, buttons=(1,))
    )


def _drag(element, x, y):
    element.mouse_move_callback(
        PointerEvent(type="pointer_drag", x=x, y=y, button=1, buttons=(1,))
    )


def _render(element):
    scene = window.Scene()
    scene.add(element)
    return window.snapshot(scene=scene, fname=None, return_array=True)


def _pixel(image, point):
    scale = image.shape[1] / UIContext.canvas_size[0]
    x, y = (int(round(c * scale)) for c in point)
    return image[y, x, :3].astype(float)


def _expected(hsv):
    return np.asarray(hsv2rgb(np.asarray(hsv, dtype=float))) * 255


def _plane_point(plane, s, v):
    left, top = plane.get_position()
    width, height = plane.size
    return left + s * width, top + (1 - v) * height


def _picker(**kwargs):
    return ui.ColorPicker(position=(100, 100), side=200, bar_width=20, **kwargs)


def test_initial_color():
    npt.assert_allclose(_picker().color, (1, 0, 0), atol=1e-6)
    npt.assert_allclose(
        _picker(initial_color="#336699").color, (0.2, 0.4, 0.6), atol=1e-6
    )


def test_color_setter_round_trips_and_notifies_once():
    picker = _picker()
    calls = []
    picker.on_change = calls.append
    picker.color = (0.1, 0.5, 0.9)
    npt.assert_allclose(picker.color, (0.1, 0.5, 0.9), atol=1e-6)
    npt.assert_allclose(picker.hsv, rgb2hsv(np.array([0.1, 0.5, 0.9])), atol=1e-6)
    assert calls == [picker]


def test_color_accepts_rgb_in_0_255():
    picker = _picker()
    picker.color = (255, 128, 0)
    npt.assert_allclose(picker.color, (1, 128 / 255, 0), atol=1e-6)


def test_gray_and_black_keep_hue():
    picker = _picker()
    picker.color = hsv2rgb(np.array([2 / 3, 1.0, 1.0]))
    picker.color = (0.5, 0.5, 0.5)
    npt.assert_allclose(picker.hsv[0], 2 / 3, atol=1e-6)
    npt.assert_allclose(picker.hsv[1], 0, atol=1e-6)
    picker.color = (0, 0, 0)
    npt.assert_allclose(picker.hsv[0], 2 / 3, atol=1e-6)
    npt.assert_allclose(picker.hsv[2], 0, atol=1e-6)


def test_sv_press_and_clamped_drag():
    picker = _picker()
    calls = []
    picker.on_change = calls.append
    hue = picker.hsv[0]

    _press(picker.sv_plane, *_plane_point(picker.sv_plane, 0.25, 0.75))
    npt.assert_allclose(picker.hsv, (hue, 0.25, 0.75), atol=1e-6)

    left, top = picker.sv_plane.get_position()
    width, height = picker.sv_plane.size
    _drag(picker.sv_plane, left + width + 500, top + height + 500)
    npt.assert_allclose(picker.hsv, (hue, 1, 0), atol=1e-6)
    _drag(picker.sv_plane, left - 500, top - 500)
    npt.assert_allclose(picker.hsv, (hue, 0, 1), atol=1e-6)
    assert len(calls) == 3


def test_handle_drag_edits_like_plane():
    picker = _picker()
    _press(picker.sv_handle, *picker.sv_handle.get_position(**CENTER))
    _drag(picker.sv_handle, *_plane_point(picker.sv_plane, 0.5, 0.5))
    npt.assert_allclose(picker.hsv[1:], (0.5, 0.5), atol=1e-6)


def test_bar_press_sets_hue():
    picker = _picker()
    left, top = picker.hue_plane.get_position()
    width, height = picker.hue_plane.size
    _press(picker.hue_plane, left + width / 2, top + 0.5 * height)
    npt.assert_allclose(picker.hsv, (0.5, 1, 1), atol=1e-6)
    _drag(picker.hue_plane, left + 3, top + 10_000)
    npt.assert_allclose(picker.color, (1, 0, 0), atol=1e-6)


def test_hue_handle_drag_sets_hue():
    picker = _picker()
    calls = []
    picker.on_change = calls.append
    left, top = picker.hue_plane.get_position()
    height = picker.hue_plane.size[1]
    _press(picker.hue_handle, *picker.hue_handle.get_position(**CENTER))
    _drag(picker.hue_handle, left, top + 0.25 * height)
    npt.assert_allclose(picker.hsv, (0.25, 1, 1), atol=1e-6)
    assert calls == [picker, picker]


def test_hue_at_bottom_of_bar_keeps_its_handle():
    picker = _picker()
    left, top = picker.hue_plane.get_position()
    _press(picker.hue_plane, left, top)
    _drag(picker.hue_plane, left, top + 10_000)
    bottom = picker.hue_handle.get_position(**CENTER)
    assert bottom[1] > top + 0.999 * picker.hue_plane.size[1]
    picker.color = picker.color
    npt.assert_allclose(picker.hue_handle.get_position(**CENTER), bottom, atol=1e-3)


def test_handles_follow_state():
    picker = _picker()
    picker.color = hsv2rgb(np.array([0.25, 0.5, 0.5]))
    npt.assert_allclose(
        picker.sv_handle.get_position(**CENTER),
        _plane_point(picker.sv_plane, 0.5, 0.5),
    )
    left, top = picker.hue_plane.get_position()
    width, height = picker.hue_plane.size
    npt.assert_allclose(
        picker.hue_handle.get_position(**CENTER),
        (left + width / 2, top + 0.25 * height),
    )


def test_gradients_render_expected_colors():
    picker = _picker()
    hue = 2 / 3
    picker.color = hsv2rgb(np.array([hue, 1.0, 1.0]))
    image = _render(picker)

    for s, v in ((0.75, 0.25), (0.1, 0.9), (0.9, 0.9)):
        point = _plane_point(picker.sv_plane, s, v)
        npt.assert_allclose(_pixel(image, point), _expected([hue, s, v]), atol=4)

    left, top = picker.hue_plane.get_position()
    width, height = picker.hue_plane.size
    for fraction in (0.1, 0.5, 0.9):
        point = (left + width / 2, top + fraction * height)
        npt.assert_allclose(_pixel(image, point), _expected([fraction, 1, 1]), atol=4)


def test_hue_change_recolors_square():
    picker = _picker()
    point = _plane_point(picker.sv_plane, 0.9, 0.9)
    before = _pixel(_render(picker), point)
    picker.color = hsv2rgb(np.array([0.5, 1.0, 1.0]))
    after = _pixel(_render(picker), point)
    npt.assert_allclose(before, _expected([0, 0.9, 0.9]), atol=4)
    npt.assert_allclose(after, _expected([0.5, 0.9, 0.9]), atol=4)


def test_size_covers_children():
    picker = _picker()
    left, top = picker.get_position()
    width, height = picker.size
    for part in (picker.sv_plane, picker.hue_plane):
        x, y = part.get_position(x_anchor=Anchor.RIGHT, y_anchor=Anchor.BOTTOM)
        assert x <= left + width + 1e-6
        assert y <= top + height + 1e-6


@pytest.mark.parametrize("z_order", [0, 5])
def test_handles_stay_above_planes(z_order):
    picker = _picker(z_order=z_order)
    picker.z_order = z_order + 3
    picker.set_position((120, 130))
    planes = (picker.sv_plane, picker.hue_plane)
    handles = (picker.sv_handle, picker.hue_handle)
    for plane in planes:
        assert plane.z_order == z_order + 3
        for handle in handles:
            assert handle.z_order > plane.z_order
            assert handle.actor.render_order > plane.actor.render_order


def test_gap_and_handle_radius():
    picker = _picker(gap=30, handle_radius=12)
    sv_right = picker.sv_plane.get_position(x_anchor=Anchor.RIGHT)[0]
    assert picker.hue_plane.get_position()[0] == sv_right + 30
    assert picker.size[0] == 200 + 30 + 20
    assert picker.sv_handle.outer_radius == 12
    assert picker.hue_handle.inner_radius == 10


def test_set_visibility_hides_every_part():
    picker = _picker()
    parts = (picker.sv_plane, picker.hue_plane, picker.sv_handle, picker.hue_handle)
    picker.set_visibility(False)
    assert not any(actor.visible for part in parts for actor in part.actors)
    picker.set_visibility(True)
    assert all(actor.visible for part in parts for actor in part.actors)


def test_moving_picker_moves_handles():
    picker = _picker()
    picker.color = hsv2rgb(np.array([0.3, 0.6, 0.7]))
    before = np.asarray(picker.sv_handle.get_position(**CENTER))
    picker.set_position((300, 250))
    npt.assert_allclose(
        picker.sv_handle.get_position(**CENTER), before + [200, 150], atol=1e-6
    )


@contextlib.contextmanager
def _ui_scene():
    """Yield an offscreen ShowManager and its scene, then close it."""
    ui.UIContext.hot_ui = None
    ui.UIContext.active_ui = None
    scene = window.Scene(background=(0, 0, 0))
    show_manager = window.ShowManager(
        scene=scene, size=(400, 600), window_type="offscreen", pixel_ratio=1
    )
    try:
        yield show_manager, scene
    finally:
        show_manager.close()
        ui.UIContext.hot_ui = None
        ui.UIContext.active_ui = None


def _render_show_manager(show_manager):
    """Render the scene and return the snapshot."""
    show_manager.render()
    show_manager.window.draw()
    return show_manager.snapshot()


def _target_at(show_manager, x, y):
    """Render, then return the object drawn at (x, y) after hovering it."""
    _render_show_manager(show_manager)
    target = show_manager.renderer.get_pick_info((x, y))["world_object"]
    show_manager.renderer.dispatch_event(
        window.PointerEvent(
            type=window.EventType.POINTER_ENTER, x=x, y=y, target=target
        )
    )
    return target


def _pointer(show_manager, event_type, x, y, target):
    """Dispatch one left-button pointer event to a target."""
    show_manager.renderer.dispatch_event(
        window.PointerEvent(type=event_type, x=x, y=y, target=target, button=1)
    )


def _drag_from(show_manager, start, end):
    """Press at start, drag to end and release, over what is drawn at start."""
    target = _target_at(show_manager, *start)
    _pointer(show_manager, window.EventType.POINTER_DOWN, *start, target)
    _pointer(show_manager, window.EventType.POINTER_DRAG, *end, target)
    _pointer(show_manager, window.EventType.POINTER_UP, *end, target)


def _center(ui_element):
    """Return the center of a UI element in canvas coordinates."""
    return tuple(ui_element.get_position() + ui_element.size / 2)


def test_line_double_slider_2d_keeps_layers_when_z_order_is_set_again():
    """Setting the same z_order twice keeps handles above the track."""
    slider = ui.LineDoubleSlider2D(length=100)

    slider.z_order = 4
    slider.z_order = 4

    npt.assert_equal([handle.z_order for handle in slider.handles], [5, 5])
    npt.assert_equal([text.z_order for text in slider.texts], [6, 6])


def test_combobox2d_menu_opens_below_its_position():
    """The ComboBox2D panel starts at the combo box's own position."""
    with _ui_scene() as (_, scene):
        combobox = ui.ComboBox2D(
            items=["A", "B", "C"], position=(30, 30), size=(200, 150)
        )
        scene.add(combobox)

        npt.assert_array_equal(combobox.panel.get_position(), (30, 30))


def test_range_slider_set_position_moves_sub_sliders():
    """Moving a RangeSlider moves both of its sliders by the same amount."""
    slider = ui.RangeSlider(
        range_slider_center=(0, 60), value_slider_center=(0, 0), length=200
    )
    range_start = slider.range_slider.get_position().copy()
    value_start = slider.value_slider.get_position().copy()
    origin = slider.get_position().copy()

    slider.set_position((150, 220))

    shift = np.array((150, 220)) - origin
    npt.assert_array_equal(slider.range_slider.get_position(), range_start + shift)
    npt.assert_array_equal(slider.value_slider.get_position(), value_start + shift)


@pytest.mark.parametrize(
    "justification, vertical_justification",
    [("left", "top"), ("center", "middle"), ("right", "bottom")],
)
def test_textblock2d_text_stays_inside_its_box(justification, vertical_justification):
    """Justified text is drawn inside its bounding box on the matching side."""
    with _ui_scene() as (show_manager, scene):
        position, size = (60, 60), (240, 120)
        text = ui.TextBlock2D(
            text="Tree",
            position=position,
            size=size,
            font_size=20,
            color=(1, 1, 1),
            bg_color=(0, 0, 0),
            justification=justification,
            vertical_justification=vertical_justification,
        )
        scene.add(text)

        image = _render_show_manager(show_manager)
        rows, columns = np.nonzero(image[..., :3].max(axis=-1) > 128)

        assert rows.size > 0
        assert columns.min() >= position[0] and columns.max() < position[0] + size[0]
        assert rows.min() >= position[1] and rows.max() < position[1] + size[1]
        horizontal = (columns.mean() - position[0]) / size[0]
        vertical = (rows.mean() - position[1]) / size[1]
        expected = {"left": 0.0, "center": 0.5, "right": 1.0}[justification]
        expected_vertical = {"top": 0.0, "middle": 0.5, "bottom": 1.0}[
            vertical_justification
        ]
        assert abs(horizontal - expected) < 0.35
        assert abs(vertical - expected_vertical) < 0.35


def test_textblock2d_background_forwards_drag():
    """Dragging the background of a TextBlock2D reaches its drag callback."""
    with _ui_scene() as (show_manager, scene):
        text = ui.TextBlock2D(
            text="Drag", position=(60, 60), size=(200, 60), bg_color=(0.2, 0.2, 0.2)
        )
        scene.add(text)
        drags = []
        text.on_left_mouse_button_dragged = lambda event: drags.append(
            (event.x, event.y)
        )

        _drag_from(show_manager, (250, 110), (270, 130))

        npt.assert_equal(drags, [(270, 130)])


def test_line_double_slider_2d_layers_follow_z_order():
    """Handles and labels of a LineDoubleSlider2D stay above its track."""
    slider = ui.LineDoubleSlider2D(length=100)

    slider.z_order = 4

    npt.assert_equal(slider.track.z_order, 4)
    npt.assert_equal([handle.z_order for handle in slider.handles], [5, 5])
    npt.assert_equal([text.z_order for text in slider.texts], [6, 6])


def test_listbox2d_empty_slot_click_and_size(caplog):
    """
    Empty ListBox2D slots stay collapsed and ignore clicks without errors.

    The click goes straight to the collapsed slot, since a 1 px slot cannot be
    picked reliably; it checks the guard against clicks on empty slots.
    """
    with _ui_scene() as (show_manager, scene):
        listbox = ui.ListBox2D(values=["One"], size=(150, 150))
        scene.add(listbox)
        empty_slot = listbox.slots[-1]
        selections = []
        listbox.on_change = lambda: selections.append(list(listbox.selected))

        listbox.set_visibility(False)
        listbox.set_visibility(True)
        assert empty_slot.size[1] <= 1
        x, y = _center(empty_slot)
        _render_show_manager(show_manager)
        with caplog.at_level(logging.ERROR):
            for event_type in (
                window.EventType.POINTER_DOWN,
                window.EventType.POINTER_UP,
            ):
                _pointer(show_manager, event_type, x, y, empty_slot.background.actor)

        npt.assert_equal(listbox.selected, [])
        npt.assert_equal(selections, [])
        npt.assert_equal([record.getMessage() for record in caplog.records], [])
