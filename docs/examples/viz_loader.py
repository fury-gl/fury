"""
============
Modal Loader
============

This example shows how to show a loader while your application is busy.
:meth:`fury.window.ShowManager.show_loader` dims the whole window and draws a
spinner with a message. Mouse and keyboard input is ignored until
:meth:`fury.window.ShowManager.hide_loader` is called.
"""

import numpy as np

from fury.actor import sphere
from fury.ui import TextBlock2D, TextButton2D
from fury.window import Scene, ShowManager

###############################################################################
# First, we create a scene with three spheres, a text block for the status and
# a button to start loading.

scene = Scene(background=(0.12, 0.16, 0.22))
spheres = sphere(
    np.array([[-2, 0, 0], [0, 0, 0], [2, 0, 0]]),
    radii=0.65,
    colors=np.array([[0.2, 0.7, 1.0], [1.0, 0.4, 0.3], [1.0, 0.8, 0.2]]),
    material="basic",
    impostor=False,
)
status = TextBlock2D(text="Ready", position=(24, 24), size=(592, 30), font_size=18)
load_button = TextButton2D(
    label="Load again", position=(24, 72), size=(140, 44), font_size=18
)
scene.add(spheres, status, load_button)
show_m = ShowManager(scene=scene, size=(800, 800), title="FURY Loader Example")

###############################################################################
# The loader spins only while the event loop runs, so the work must not block
# it, for example with ``time.sleep``. Here a timer stands in for the work.
# When it fires, ``finish_loading`` calls
# :meth:`fury.window.ShowManager.hide_loader`.


def finish_loading():
    """Hide the loader once the work is done."""
    status.message = "Ready. Drag to rotate, or click Load again."
    show_m.hide_loader()


###############################################################################
# ``start_loading`` calls :meth:`fury.window.ShowManager.show_loader` and
# schedules the work with :meth:`fury.window.ShowManager.register_callback`.


def start_loading(_button=None):
    """Show the loader and schedule the work."""
    status.message = "Loading..."
    show_m.show_loader(message="Reading data...\nPlease wait")
    show_m.register_callback(
        finish_loading, time=3, repeat=False, name="finish_loading"
    )


###############################################################################
# Finally, we connect the button, start loading once, and run the window.

load_button.on_clicked = start_loading
start_loading()
show_m.start()
