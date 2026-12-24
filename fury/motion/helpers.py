"""Interpolation functions for keyframes."""

from bisect import bisect_right
from math import hypot, isfinite

import numpy as np

from fury.lib import linalg


def compose_transform_matrix(
    *, position=None, rotation_quat=None, scale_factors=None, parent_matrix=None
):
    """
    Compose a 4x4 transformation matrix from position, rotation, and scale.

    Parameters
    ----------
    position : ndarray, shape (3,), optional
        Translation vector.
    rotation_quat : ndarray, shape (4,), optional
        Rotation quaternion [x, y, z, w], normalized before composition.
    scale_factors : ndarray, shape (3,), optional
        Scale factors for x, y, z.
    parent_matrix : ndarray, shape (4, 4), optional
        Parent transformation matrix to multiply with.

    Returns
    -------
    ndarray, shape (4, 4)
        The composed transformation matrix.

    Raises
    ------
    ValueError
        If the supplied rotation is not a single quaternion with a finite,
        nonzero norm.
    """
    if position is None:
        position = (0, 0, 0)
    if scale_factors is None:
        scale_factors = (1, 1, 1)
    if rotation_quat is None:
        rotation_quat = (0, 0, 0, 1)
    else:
        rotation_quat = np.asarray(rotation_quat, dtype=float)
        if rotation_quat.shape == (1, 4):
            rotation_quat = rotation_quat[0]
        if rotation_quat.shape != (4,):
            raise ValueError("Expected a single quaternion with four components.")
        norm = hypot(*rotation_quat)
        if norm == 0 or not isfinite(norm):
            raise ValueError("Quaternion norm must be finite and nonzero.")
        if norm != 1:
            rotation_quat = rotation_quat / norm

    local = linalg.mat_compose(position, rotation_quat, scale_factors)
    if parent_matrix is not None:
        return parent_matrix @ local
    return local


def get_previous_timestamp(timestamps, current_time, *, include_last=False):
    """
    Return the maximum previous timestamp of a given time.

    Parameters
    ----------
    timestamps : ndarray
        Sorted list of timestamps.
    current_time : float or int
        The time to get previous timestamp for.
    include_last : bool, optional
        If `True`, even the last timestamp will be considered a valid previous
        timestamp.

    Returns
    -------
    float or int
        The previous timestamp.
    """
    if current_time != current_time:
        return timestamps[0]
    last_index = len(timestamps) - (1 if include_last else 2)
    index = max(0, min(bisect_right(timestamps, current_time) - 1, last_index))
    return timestamps[index]


def get_next_timestamp(timestamps, current_time, *, include_first=False):
    """
    Return the minimum next timestamp of a given time.

    Parameters
    ----------
    timestamps : ndarray
        Sorted list of timestamps.
    current_time : float or int
        The time to get next timestamp for.
    include_first : bool, optional
        If `True`, even the first timestamp will be considered a valid next
        timestamp.

    Returns
    -------
    float or int
        The next timestamp.
    """
    if current_time != current_time:
        return timestamps[-1]
    first_index = 0 if include_first else 1
    index = min(
        max(bisect_right(timestamps, current_time), first_index), len(timestamps) - 1
    )
    return timestamps[index]


def get_timestamps_from_keyframes(keyframes):
    """
    Return a sorted array of timestamps given dict of keyframes.

    Parameters
    ----------
    keyframes : dict
        Keyframes dict that contains timestamps as keys.

    Returns
    -------
    ndarray
        Array of sorted timestamps extracted from the keyframes.
    """
    return np.sort(np.array(list(keyframes)), axis=None)


def get_values_from_keyframes(keyframes):
    """
    Return an array of keyframes values sorted using timestamps.

    Parameters
    ----------
    keyframes : dict
        Keyframes dict that contains timestamps as keys and data as values.

    Returns
    -------
    ndarray
        Array of sorted values extracted from the keyframes.
    """
    return np.asarray(
        [keyframes.get(t, {}).get("value", None) for t in sorted(keyframes.keys())]
    )


def get_time_tau(t, t0, t1):
    """
    Return a capped time tau between 0 and 1.

    Parameters
    ----------
    t : float or int
        Current time to calculate tau for.
    t0 : float or int
        Lower timestamp of the time period.
    t1 : float or int
        Higher timestamp of the time period.

    Returns
    -------
    float
        The time tau.
    """
    return 0 if t <= t0 else 1 if t >= t1 else (t - t0) / (t1 - t0)


def lerp(v0, v1, t0, t1, t):
    """
    Return a linearly interpolated value.

    Parameters
    ----------
    v0 : ndarray or float or int
        The first value.
    v1 : ndarray or float or int
        The second value.
    t0 : float or int
        Timestamp associated with v0.
    t1 : float or int
        Timestamp associated with v1.
    t : float or int
        Current time to interpolate at.

    Returns
    -------
    ndarray or float
        The interpolated value.
    """
    if t0 == t1:
        return v0
    v = v1 - v0
    dt = get_time_tau(t, t0, t1)
    return dt * v + v0


def euclidean_distances(points):
    """
    Return a list of euclidean distances of a list of points or values.

    Parameters
    ----------
    points : ndarray
        Array of points or valued to calculate euclidean distances between.

    Returns
    -------
    list
        A List of euclidean distance between each consecutive points or values.
    """
    return [np.linalg.norm(x - y) for x, y in zip(points, points[1:], strict=False)]
