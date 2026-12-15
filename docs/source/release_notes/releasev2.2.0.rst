.. _releasev2.2.0:

==============================
 Release notes v2.2.0
==============================

Quick Overview
--------------

FURY 2.2.0 adds new UI elements, richer scene and material tooling, and several animation and rendering fixes.

**New features**

* **UI:** ``ColorPicker``, ``Loader``, a Lucide icon pack with ``Icon2D`` and ``Card2D`` actions, and dynamic resizing for ``Panel2D``.
* **Drawing:** free-hand drawing in ``ShowManager``.
* **Axes and camera:**

  * Camera-facing labels on the axes actor.
  * Optional ``view_ups`` and ``flip_on_repeat`` in ``show_axes_gizmo``.
  * New ``view_dir`` and ``view_up`` parameters in ``update_camera``.

* **Colormaps and scalar bar:**

  * A ``scalar_bar`` actor in the planar module.
  * ``hsv_range`` and LUT helpers in ``colormap``.

* **Contours:** Taubin smoothing option for contour actors.
* **Streamlines:** per-streamline thickness.
* **Materials:** ``manifest_pbr`` and ``PBRMaterial`` for per-object PBR sweeps. Material factories and baked materials are now public.
* **glTF:** basic glTF support, then the glTF reader was replaced by scene load and save.
* **Website and docs:** a FURY website with the latest demos. Docs GIFs now live in fury-website releases.

**Fixes**

* **Animation and playback:**

  * The timeline is updated when a child animation is added.
  * The playback panel stays in sync with the timeline.
  * The timeline clock resets on restart.
  * Motion now distinguishes paused from stopped.

* **Geometry:**

  * Shared vertex normals are accumulated correctly in ``normals_from_v_f``.
  * ``prune_colinear`` handles 2 or fewer points.
  * GPU streamtube bounds are preserved after translation.

* **UI:** clicks now pass through a collapsed ``ComboBox``.
* **Snapshots:** snapshot background analysis is fixed.

**Maintenance**

* **Policy and tooling:**

  * AI contribution policy and a pull request policy window input.
  * Maintainer detection from repository role.
  * DIPY pre-commit hooks and commit-message checks.

* **Housekeeping:** regular pre-commit and GitHub Actions dependency updates.

Details
--------

GitHub stats for 2026/10/19 - 2026/12/15 (tag: v2.1.0)

These lists are automatically generated, and may be incomplete or contain duplicates.

The following 13 authors contributed 121 commits.

* Aaryan Shelar
* Anthony
* Eleftherios Garyfallidis
* Garv Sanveria
* Ishaan Bansal
* Krishna
* Maharshi Gor
* Olayinka Vaughan
* Praneeth Shetty
* Prashan
* Serge Koudoro
* dependabot[bot]
* hassan


We closed a total of 76 issues, 41 pull requests and 35 regular issues;
this is the full list (generated with the script
:file:`tools/github_stats.py`):

Pull Requests (41):

* :ghissue:`1459`: RF: Offload docs GIFs to fury-website releases
* :ghissue:`1458`: RF: Replace glTF reader with scene load and save
* :ghissue:`1452`: NF: Add ColorPicker UI element
* :ghissue:`1444`: NF: Add free-hand drawing to ShowManager
* :ghissue:`1456`: Update pre-commit hooks
* :ghissue:`1451`: NF: Add camera-facing labels to axes actor
* :ghissue:`1422`: BF: Update timeline when adding child animation
* :ghissue:`1360`: NF: Loader UI Element
* :ghissue:`1387`: fix snapshot background analysis
* :ghissue:`1399`: fix: preserve translated GPU streamtube bounds
* :ghissue:`1430`: NF: Add manifest_pbr and PBRMaterial for per-object PBR sweeps
* :ghissue:`1380`: FIX: synchronize playback panel with timeline state
* :ghissue:`1450`: NF: FURY website with latest demos
* :ghissue:`1438`: NF: Add Dynamic resizing to Panel2D
* :ghissue:`1446`: NF: add optional view_ups and flip_on_repeat to show_axes_gizmo
* :ghissue:`1404`: NF: Add Taubin smoothing option to contour actors
* :ghissue:`1402`: NF: Add scalar_bar actor to planar module
* :ghissue:`1401`: NF: Add hsv_range and LUT helpers to colormap
* :ghissue:`1418`: NF: Add Lucide icon pack, Icon2D and Card2D actions
* :ghissue:`1443`: RF: use update_camera view_dir and view_up for gizmo disk clicks
* :ghissue:`1425`: RF: Make material factories and baked materials public
* :ghissue:`1439`: Update pre-commit hooks
* :ghissue:`1435`: BF: Detect maintainers from their repository role
* :ghissue:`1434`: CI: Add a window input to the pull request policy
* :ghissue:`1433`: MNT: AI contribution policy
* :ghissue:`1413`: ENH: add view_dir and view_up params to update_camera
* :ghissue:`1388`: NF: Basic gltf support in fury
* :ghissue:`1381`: fix(motion): distinguish paused from stopped
* :ghissue:`1428`: Update pre-commit hooks
* :ghissue:`1427`: chore(deps): bump peter-evans/create-pull-request from 8.1.1 to 8.1.3 in the actions group
* :ghissue:`1408`: FIX: handle edge cases with <= 2 points in prune_colinear
* :ghissue:`1410`: MNT: Adopt DIPY pre-commit hooks and commit-message checks
* :ghissue:`1414`: Update pre-commit hooks
* :ghissue:`1396`: BUG: allow clicks through collapsed ComboBox
* :ghissue:`1397`: Update pre-commit hooks
* :ghissue:`1378`: FIX: correctly accumulate shared vertex normals in normals_from_v_f
* :ghissue:`1359`: Add per-streamline thickness
* :ghissue:`1382`: Update pre-commit hooks
* :ghissue:`1373`: fix: reset timeline clock when restarting playback
* :ghissue:`1375`: RF: Fix automatic upload of FURY website
* :ghissue:`1371`: REL: release preparation for 2.1.0

Issues (35):

* :ghissue:`423`: The axes actor needs improvements.
* :ghissue:`1398`: GPU based streamtubes does not appear at center
* :ghissue:`1379`: Playback panel does not sync with animation on the start.
* :ghissue:`1423`: Panel2D requires dynamic resize.
* :ghissue:`1390`: Contour should provide smooth option
* :ghissue:`1392`: FURY requires a scalar color bar to show based on colormap
* :ghissue:`1393`: FURY Should support custom color map
* :ghissue:`1411`: update_camera under does not provide reference up or view direction options
* :ghissue:`1420`: BUG: load_image URL overwrites and deletes an existing local file
* :ghissue:`1426`: BUG: Unconditional attribute access on optional pygfx causes TripWireError during import
* :ghissue:`1407`: BUG: prune_colinear crashes with IndexError on empty array and duplicates single points
* :ghissue:`1409`: Update pre-commit checks with CRLF -> LF, keyword arguments and commit-message
* :ghissue:`1391`: The streamline API does not update outline_thickness beyond 0.5
* :ghissue:`196`: window.snapshot() memory leak?
* :ghissue:`159`: MouseWheelForwardEvent FAILED
* :ghissue:`141`: Kernel dies continuously on running the first code example
* :ghissue:`133`: window.record always crashes the desktop environment
* :ghissue:`114`: Textblock disappears when lod=True in actor.streamtube
* :ghissue:`113`: Antialiasing does not work with snapshot but works with Showmanager
* :ghissue:`95`: Strange behavior in Linux only machines concerning event_recording and testing
* :ghissue:`78`: --random_colors not distinguishable
* :ghissue:`74`: Possibly remove or rename on_change
* :ghissue:`70`: Warning window did not resize in the allotted time
* :ghissue:`64`: Restructuring ui and actors module
* :ghissue:`38`: The`reset_camera` keyword doesn't do what you'd expect
* :ghissue:`35`: Changes to actor.dots, actor.point, actor.sphere
* :ghissue:`34`: Slicer problem + clamping
* :ghissue:`33`: Plans for viz module
* :ghissue:`16`: viz.ui.FileMenu2D
* :ghissue:`10`: Reorienting peak_slicer and ODF_slicer
* :ghissue:`9`: With VTK 6.3, streamlines color map bar text disappears when using streamtubes
* :ghissue:`1194`: Text background does not align as expected.
* :ghissue:`1377`: BUG: normals_from_v_f() silently overwrites vertex normals when indices repeat in the same column
* :ghissue:`860`: In need of per-streamline linewidth
* :ghissue:`1358`: FURY 2.1.0 Release plan
