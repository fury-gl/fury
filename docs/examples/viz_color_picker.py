"""
=====================
Paint Your Own Planet
=====================

In this tutorial we use a :class:`~fury.ui.ColorPicker` to paint a planet and
its ring: drag in the square to choose how vivid and bright the color is, and
along the bar to slide through the hues.
"""

import numpy as np

from fury import actor, ui, window
from fury.colormap import hsv2rgb

##############################################################################
# Step 1: a planet and a ring
# ---------------------------
#
# Two actors with a starting color. The ring is tilted towards us.

planet = actor.sphere(np.zeros((1, 3)), radii=3.0, colors=(0.24, 0.46, 0.8))
ring = actor.ring(
    np.zeros((1, 3)),
    inner_radius=4.4,
    outer_radius=6.2,
    directions=(-3.0, 0.3, 1.0),
    colors=(0.8, 0.7, 0.5),
    opacity=0.9,
)

##############################################################################
# Step 2: a color picker
# ----------------------
#
# The **bar** picks the *hue*, the **square** picks how *saturated* (left is
# washed out, right is vivid) and how *bright* (bottom is dark, top is bright)
# that hue is. Two rings mark the current choice. ``initial_color`` accepts a
# hex string, or RGB in [0, 1] or [0, 255].

picker = ui.ColorPicker(position=(30, 30), side=220, initial_color="#3D76CC")

##############################################################################
# Step 3: read the color
# ----------------------
#
# ``picker.color`` is RGB in [0, 1], ready to use as an actor color, and
# ``picker.hsv`` is the same color as hue, saturation and value in [0, 1].
#
# .. code-block:: python
#
#     print(picker.color)  # (0.239, 0.463, 0.8)
#     print(picker.hsv)  # (0.6, 0.701, 0.8)
#
# Assigning ``picker.color = "#ff8800"`` moves the handles for you, too.

##############################################################################
# Step 4: react to every change
# -----------------------------
#
# The picker calls ``picker.on_change`` with itself each time the color
# changes, by dragging or by assigning ``picker.color``. Ours paints the planet
# with the picked color and the ring with a neighbouring hue.


def paint(picker):
    """Paint the planet and its ring from the picker color."""
    hue, saturation, _ = picker.hsv
    ring_color = hsv2rgb(np.array([(hue + 0.08) % 1, 0.35 + 0.4 * saturation, 0.95]))
    for body, rgb in ((planet, picker.color), (ring, ring_color)):
        body.geometry.colors.data[..., :3] = rgb
        body.geometry.colors.update_full()


picker.on_change = paint
paint(picker)

##############################################################################
# Step 5: show it
# ---------------
#
# The callback only runs on a *change*, so we call it once to match the planet
# to the picker from the first frame.

scene = window.Scene(background=(0.01, 0.015, 0.05, 1))
scene.add(planet, ring, picker)

show_manager = window.ShowManager(
    scene=scene, size=(1000, 560), title="Paint Your Own Planet"
)

camera = show_manager.screens[0].camera
camera.local.position = (0.0, -6.0, 26.0)
camera.look_at((0.0, 0.0, 0.0))

if __name__ == "__main__":
    show_manager.start()
