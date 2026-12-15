"""
=====================
Free-hand Drawing
=====================

This example shows how to draw free-hand strokes over a scene with FURY.

``ShowManager.enable_drawing`` turns the left mouse button into a pencil:

* Each drag adds one line to the scene, on the plane facing the camera that
  passes through the center of the scene.
* A pencil icon replaces the mouse pointer while drawing is enabled.
* The camera controller is paused until ``ShowManager.disable_drawing`` is
  called, so dragging draws instead of rotating the view.

Here two buttons toggle drawing and clear the strokes. Press ``Draw`` and drag
over the spheres to sketch on top of them, then ``Release`` to orbit the view
again.
"""

from fury import actor, ui, window

###############################################################################
# 1. Create a scene with something to draw over

scene = window.Scene()
scene.add(
    actor.sphere(
        centers=[[-3, 0, 0], [0, 0, 0], [3, 0, 0]],
        colors=[(0, 0.4, 1), (0.2, 0.8, 0.3), (1, 0.7, 0)],
        radii=1.2,
    )
)

###############################################################################
# 2. Create the ShowManager
# Drawing is a ``ShowManager`` feature because it needs the window events and
# the screens' cameras.

show_manager = window.ShowManager(
    scene=scene, size=(800, 600), title="FURY Free-hand Drawing Example"
)

###############################################################################
# 3. A toggle button to enable and disable drawing
# ``enable_drawing`` takes the color and thickness (in pixels) of new strokes.
# Strokes already drawn stay in the scene after ``disable_drawing``. The button
# reads ``Draw`` while drawing is off and ``Release`` while it is on.


def toggle_drawing(button):
    if button.toggled:
        show_manager.enable_drawing(color=(1, 0.1, 0.1), thickness=4)
    else:
        show_manager.disable_drawing()


draw_button = ui.TextButton2D(
    label="Draw",
    position=(20, 540),
    size=(110, 40),
    font_size=22,
    is_toggle=True,
    states={
        "default": {"text": "Draw", "color": (1, 1, 1)},
        "hover": {"text": "Draw", "color": (0.9, 0.9, 0.9)},
        "pressed": {"text": "Release", "color": (0.5, 0.5, 0.5)},
    },
)
draw_button.on_clicked = toggle_drawing

###############################################################################
# 4. A button to remove every stroke
# ``drawing_enabled`` reports whether drawing is currently on.


def clear_strokes(_button):
    show_manager.clear_drawing()


clear_button = ui.TextButton2D(
    label="Clear", position=(150, 540), size=(100, 40), font_size=22
)
clear_button.on_clicked = clear_strokes

scene.add(draw_button, clear_button)

###############################################################################
# 5. Start the event loop

show_manager.start()
