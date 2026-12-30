.. _releasev2.2.1:

==============================
 Release notes v2.2.1
==============================

Quick Overview
--------------

FURY 2.2.1 is a patch release that fixes the axes gizmo.

**Fixes**

* ``+Z`` and ``-Z`` labels are no longer swapped.
* Labels stay correct when the camera is rolled.
* With several screens, each gizmo follows its own camera.

**Upgrade note:** code that passes the Z labels swapped to ``show_axes_gizmo`` to
work around the old behavior must swap them back.

Details
--------

GitHub stats for 2026/12/16 - 2026/12/29 (tag: v2.2.0)

These lists are automatically generated, and may be incomplete or contain duplicates.

The following 2 authors contributed 2 commits.

* Krishna
* Maharshi Gor


We closed a total of 2 issues, 1 pull requests and 1 regular issues;
this is the full list (generated with the script
:file:`tools/github_stats.py`):

Pull Requests (1):

* :ghissue:`1498`: BF: fix axes gizmo labels and camera tracking

Issues (1):

* :ghissue:`1495`: Axes gizmo labels do not match the camera: roll, Z labels and multiple screens
