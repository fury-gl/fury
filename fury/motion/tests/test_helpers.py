import numpy as np
import numpy.testing as npt
import pytest
from scipy.spatial.transform import Rotation

import fury.motion.helpers as helpers
import fury.testing as ft


def test_compose_transform_matrix():
    rng = np.random.default_rng(1473)
    position = rng.uniform(-10, 10, 3)
    quat = rng.normal(size=4)
    scale = rng.uniform(0.5, 3, 3)

    translation = np.eye(4)
    translation[:3, 3] = position
    rotation = np.eye(4)
    rotation[:3, :3] = Rotation.from_quat(quat).as_matrix()
    scaling = np.diag([*scale, 1])
    parent = np.eye(4)
    parent[:3, :3] = Rotation.from_quat(rng.normal(size=4)).as_matrix()
    parent[:3, 3] = rng.uniform(-10, 10, 3)

    matrix = helpers.compose_transform_matrix(
        position=position, rotation_quat=quat, scale_factors=scale, parent_matrix=parent
    )
    expected = parent @ translation @ rotation @ scaling
    npt.assert_allclose(matrix, expected, rtol=1e-12, atol=1e-12)


def test_compose_transform_matrix_defaults():
    npt.assert_array_equal(helpers.compose_transform_matrix(), np.eye(4))

    parent = np.eye(4)
    parent[:3, 3] = [1, 2, 3]
    npt.assert_array_equal(
        helpers.compose_transform_matrix(parent_matrix=parent), parent
    )

    matrix = helpers.compose_transform_matrix(scale_factors=[-2, 0, 3])
    npt.assert_array_equal(matrix, np.diag([-2, 0, 3, 1]))


@pytest.mark.parametrize("quat", [np.array([0.0, 0.0, 2.0, 2.0]), [[0, 0, 2, 2]]])
def test_compose_transform_matrix_normalizes_quaternion(quat):
    original = np.copy(quat)
    matrix = helpers.compose_transform_matrix(rotation_quat=quat)
    expected = np.eye(4)
    expected[:3, :3] = Rotation.from_euler("z", 90, degrees=True).as_matrix()
    npt.assert_allclose(matrix, expected, rtol=1e-12, atol=1e-12)
    npt.assert_array_equal(quat, original)


@pytest.mark.parametrize("quat", [np.zeros(4), [0, 0, 0, np.nan], [1, 2, 3]])
def test_compose_transform_matrix_invalid_quaternion(quat):
    with pytest.raises(ValueError):
        helpers.compose_transform_matrix(rotation_quat=quat)


def test_get_timestamps_from_keyframes():
    keyframes = {
        0: {"value": np.array([0, 0, 0])},
        1: {"value": np.array([1, 0, 0])},
        2: {"value": np.array([2, 0, 0])},
    }
    # Test `get_timestamps_from_keyframes`
    timestamps = helpers.get_timestamps_from_keyframes(keyframes)
    npt.assert_equal(len(timestamps), len(keyframes))
    npt.assert_equal(np.array(sorted(keyframes.keys())), timestamps)


def test_lerp():
    v0 = np.array([0, 0, 0, 0, 0])
    v1 = np.array([1, 1, 1, 1, 1])
    t0 = 1
    t1 = 2
    for t in range(-100, 100, 1):
        t /= 10
        # lerp
        interp_value = helpers.lerp(v0, v1, t0, t1, t)
        npt.assert_array_equal(
            helpers.get_time_tau(t, t0, t1) * (v1 - v0) + v0, interp_value
        )
    npt.assert_array_equal(helpers.lerp(v0, v1, t0, t1, t0), v0)
    npt.assert_array_equal(helpers.lerp(v0, v1, t0, t1, t1), v1)


def test_get_values_from_keyframes():
    keyframes = {
        0: {"value": np.array([0, 0, 0])},
        1: {"value": np.array([1, 0, 0])},
        2: {"value": np.array([2, 0, 0])},
    }
    values = helpers.get_values_from_keyframes(keyframes)
    npt.assert_array_equal(values, np.array([i["value"] for i in keyframes.values()]))

    values = helpers.get_values_from_keyframes({})
    npt.assert_array_equal(values, np.array([]))

    values = helpers.get_values_from_keyframes({1: {}})
    npt.assert_array_equal(values, np.array([None]))


def test_get_next_timestamp():
    timestamps = np.array([1, 2, 3, 4, 5, 6])
    for t in range(-100, 100, 1):
        t /= 10
        next_ts = helpers.get_next_timestamp(timestamps, t)
        npt.assert_(next_ts in timestamps, "Timestamp is not valid")
        ft.assert_greater_equal(next_ts, min(max(timestamps), t))
        next_ts_2 = helpers.get_next_timestamp(timestamps, t, include_first=True)
        ft.assert_less_equal(next_ts_2, next_ts)
        npt.assert_(next_ts_2 in timestamps, "Timestamp is not valid")

    ts = helpers.get_next_timestamp(timestamps, 0.5, include_first=False)
    ft.assert_equal(ts, 2)
    ts = helpers.get_next_timestamp(timestamps, 0.5, include_first=True)
    ft.assert_equal(ts, 1)


def test_get_previous_timestamp():
    timestamps = np.array([1, 2, 3, 4, 5, 6])
    for t in range(-100, 100, 1):
        t /= 10
        previous_ts = helpers.get_previous_timestamp(timestamps, t)
        npt.assert_(previous_ts in timestamps, "Timestamp is not valid")
        ft.assert_less_equal(previous_ts, max(min(timestamps), t))
        previous_ts_2 = helpers.get_previous_timestamp(timestamps, t, include_last=True)
        ft.assert_greater_equal(previous_ts_2, previous_ts)
        npt.assert_(previous_ts_2 in timestamps, "Timestamp is not valid")

    ts = helpers.get_previous_timestamp(timestamps, 5.5, include_last=False)
    ft.assert_equal(ts, 5)
    ts = helpers.get_previous_timestamp(timestamps, 5.5, include_last=True)
    ft.assert_equal(ts, 5)
    ts = helpers.get_previous_timestamp(timestamps, 7, include_last=False)
    ft.assert_equal(ts, 5)
    ts = helpers.get_previous_timestamp(timestamps, 7, include_last=True)
    ft.assert_equal(ts, 6)


@pytest.mark.parametrize(
    ("time", "previous", "previous_last", "next_", "next_first"),
    [
        (0, 1, 1, 3, 1),
        (1, 1, 1, 3, 3),
        (2, 1, 1, 3, 3),
        (3, 3, 3, 5, 5),
        (4, 3, 3, 5, 5),
        (5, 3, 5, 5, 5),
        (6, 3, 5, 5, 5),
    ],
)
def test_timestamp_boundaries(time, previous, previous_last, next_, next_first):
    timestamps = np.array([1, 3, 5])
    for result, expected in (
        (helpers.get_previous_timestamp(timestamps, time), previous),
        (
            helpers.get_previous_timestamp(timestamps, time, include_last=True),
            previous_last,
        ),
        (helpers.get_next_timestamp(timestamps, time), next_),
        (helpers.get_next_timestamp(timestamps, time, include_first=True), next_first),
    ):
        assert result == expected
        assert isinstance(result, timestamps.dtype.type)


@pytest.mark.parametrize("timestamps", [np.array([3]), np.array([1, 5])])
def test_timestamp_short_arrays(timestamps):
    for time in (0, 1, 3, 5, 6):
        for flag in (False, True):
            previous = next(
                (
                    v
                    for v in (timestamps[::-1] if flag else timestamps[-2::-1])
                    if v <= time
                ),
                timestamps[0],
            )
            following = next(
                (v for v in (timestamps if flag else timestamps[1:]) if v > time),
                timestamps[-1],
            )
            assert (
                helpers.get_previous_timestamp(timestamps, time, include_last=flag)
                == previous
            )
            assert (
                helpers.get_next_timestamp(timestamps, time, include_first=flag)
                == following
            )


@pytest.mark.parametrize(
    ("function", "flag"),
    [
        (helpers.get_previous_timestamp, "include_last"),
        (helpers.get_next_timestamp, "include_first"),
    ],
)
@pytest.mark.parametrize("enabled", [False, True])
def test_timestamp_empty(function, flag, enabled):
    with pytest.raises(IndexError):
        function(np.array([]), 0, **{flag: enabled})


@pytest.mark.parametrize(
    "timestamps",
    [
        np.array([1, 3, 3, 5]),
        np.array([1, 3, 3, 5], dtype=np.float32),
        np.array([1, 3, 3, 5], dtype=np.float64),
        np.array([2**53, 2**53 + 1, 2**53 + 2], dtype=np.int64),
    ],
)
def test_timestamp_matches_scalar_scan(timestamps):
    times = (
        0,
        1,
        2.99999999,
        3,
        4,
        5,
        6,
        float("nan"),
        np.float32(3),
        np.float64(3),
        np.int64(3),
        np.uint64(2**53),
    )
    for time in times:
        for flag in (False, True):
            previous = next(
                (
                    v
                    for v in (timestamps[::-1] if flag else timestamps[-2::-1])
                    if v <= time
                ),
                timestamps[0],
            )
            following = next(
                (v for v in (timestamps if flag else timestamps[1:]) if v > time),
                timestamps[-1],
            )
            assert (
                helpers.get_previous_timestamp(timestamps, time, include_last=flag)
                == previous
            )
            assert (
                helpers.get_next_timestamp(timestamps, time, include_first=flag)
                == following
            )


def test_timestamp_float32_near_key():
    timestamps = np.array([1, 2, 3], dtype=np.float32)
    time = 1.99999999
    # Compare against the actual scalar comparisons on the installed NumPy.
    previous = next((v for v in timestamps[::-1] if v <= time), timestamps[0])
    following = next((v for v in timestamps if v > time), timestamps[-1])
    assert (
        helpers.get_previous_timestamp(timestamps, time, include_last=True) == previous
    )
    assert helpers.get_next_timestamp(timestamps, time, include_first=True) == following


def test_get_time_tau():
    t0 = 5
    t1 = 20
    for t in range(-100, 100, 1):
        t /= 10
        tt = helpers.get_time_tau(t, t0, t1)
        ft.assert_greater_equal(tt, 0)
        ft.assert_less_equal(tt, 1)
    ft.assert_equal(helpers.get_time_tau(5, 5, 20), 0)
    ft.assert_equal(helpers.get_time_tau(20, 5, 20), 1)
    ft.assert_equal(helpers.get_time_tau(14, 5, 20), 0.6)
    ft.assert_equal(helpers.get_time_tau(1.5, 1, 2), 0.5)


def test_euclidean_distances():
    points = [
        np.array([0, 0, 0]),
        np.array([1, 0, 0]),
        np.array([2, 0, 0]),
        np.array([0, 0, 0]),
    ]
    distance = helpers.euclidean_distances(points)
    expected_distances = np.array([1, 1, 2])
    npt.assert_equal(distance, expected_distances)
