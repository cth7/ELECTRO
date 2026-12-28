import math

import numpy as np
from array_api_compat import array_namespace

from . import seqs


def square(point, num_points, offset=0, n0=0, dtype=np.float64):
    """Generates an incremental sequence of points that wrap the unit square.

    Args:
        point: The sequence is incremented by this value.
        num_points: Total number of points to generate in this sequence.
        offset: The sequence is shifted by this value.
        n0: By default the sequence starts with n=0, 1, 2,... Change this
            integer to start the sequence at a later point. For example, use 2
            to start with n=2, 3, 4,...

    Returns:
        out: Array with shape (num_points, len(point)).
    """
    point = np.array(point, dtype=dtype)
    if offset != 0:
        offset = np.array(offset, dtype=dtype)
        assert offset.shape == point.shape

    n = np.arange(n0, num_points + n0).reshape((-1, 1))
    out = np.mod(n * point + offset, 1)
    return out


def square_to_sphere(points, half_sphere=False):
    """Maps a set of points in the unit square to the unit sphere.

    Args:
        points: Array with shape (num_points, 2).
        half_sphere: Boolean. If true points get mapped to the top hemisphere
            only.

    Returns:
        out: Array with shape (num_points, 3) corresponding to (x, y, z)
            coordinates.
    """
    xp = array_namespace(points)
    z = 1 - points[:, 0] if half_sphere else 1 - 2 * points[:, 0]
    r = (1 - z ** 2) ** 0.5
    azimuthal_angle = 2 * math.pi * points[:, 1]
    x = r * xp.cos(azimuthal_angle)
    y = r * xp.sin(azimuthal_angle)
    out = xp.stack([x, y, z], axis=1)
    return out


def random_square(num_points, rng=None):
    """Generates a random set of points in the unit square.

    Generates from a uniform distribution.

    Args:
        num_points: Integer specifying the number of points.
        rng: NumPy Generator instance.

    Returns:
        Array with shape (num_points, 2).
    """
    if rng is None:
        rng = np.random.default_rng()

    return rng.uniform(low=0, high=1, size=(num_points, 2))


def random_sphere(num_points, rng=None, half_sphere=False):
    """Generates points randomly distributed on the unit sphere.

    Args:
        num_points: Integer specifying the number of points.
        rng: NumPy Generator instance.
        half_sphere: Boolean. If true points get mapped to the top hemisphere
            only.

    Returns:
        points: Array with shape (num_points, 3).
    """
    points = random_square(num_points, rng=rng)
    points = square_to_sphere(points, half_sphere=half_sphere)
    return points


def orient_spokes(points, alternate=False):
    """Chooses which end of each spoke is its head.

    The head of spoke i is out[i], and its tail is the antipode -out[i]. The
    first spoke keeps its head at points[0]. The head of each subsequent spoke
    is chosen by comparing to the previous spoke.

    If alternate is False, consecutive heads are at most 90 degrees apart. If
    alternate is True, each head is closer to the previous tail, so consecutive
    spokes go in roughly opposite directions. bSSFP sequences would not want
    alternating spokes, while multi-echo sequences (with several spokes per
    excitation) would want alternating directions. This function is typically
    used after optimization.

    For a circular sequence that is repeated, the last and first spokes are
    not compared, since their heads are already fixed by the other spokes.

    Args:
        points: Array with shape (num_points, 3), in the order of acquisition.
            Points are expected to be on the unit sphere. This should not
            include antipodes.
        alternate: If True, the heads of consecutive spokes are arranged in
            (roughly) opposite directions.

    Returns:
        out: Array with the shape of points. out[i] is either points[i] or its
            antipode.
    """
    xp = array_namespace(points)
    # Dot products of consecutive points
    dots = xp.sum(points[:-1, :] * points[1:, :], axis=1)
    # Whether spoke i + 1 is to be flipped relative to spoke i
    if alternate:
        flip = dots > 0
    else:
        flip = dots < 0
    # Each flip also flips all the spokes after it, so the sign of spoke i + 1
    # is -1 to the power of the number of flips up to spoke i. include_initial
    # prepends a 0.
    num_flips = xp.cumulative_sum(xp.astype(flip, xp.int64),
                                  include_initial=True)
    signs = (-1) ** num_flips
    out = xp.astype(xp.expand_dims(signs, axis=1), points.dtype) * points
    return out


def halton(num_points, bases=(2, 3), n0=0):
    """Generates the Halton sequence of points in the unit hypercube.

    Each dimension is the van der Corput sequence for one of the bases. With
    two bases, the points are in the unit square. The bases should not share a
    common factor, or the points will not fill the hypercube evenly.

    Args:
        num_points: Integer specifying the number of points.
        bases: Sequence of integers, one base per dimension of the Halton
            sequence. The default is the 2D sequence used by Huynh et al.
            (2024).
        n0: By default the sequence starts with n=0, 1, 2,... Change this
            integer to start the sequence at a later point. For example, use 1
            to skip the point at the origin.

    Returns:
        out: NumPy float64 array with shape (num_points, len(bases)).
    """
    columns = [seqs.van_der_corput(num_points, base, n0=n0) for base in bases]
    out = np.stack(columns, axis=1)
    return out


def uniform_spiral(num_points, half_sphere=False):
    """Generates points along a spiral that covers the unit sphere evenly.

    The spiral goes from bottom to top. The points are evenly spaced in z, and
    the azimuthal angle increases with latitude. Consecutive points are close
    together, so they are usually reordered before acquisition.

    Ported from C code provided by Kevin M. Johnson.

    Args:
        num_points: Integer specifying the number of points.
        half_sphere: If True, the points cover only the top hemisphere, for
            full spokes whose antipodes cover the bottom hemisphere.

    Returns:
        out: NumPy float64 array with shape (num_points, 3).
    """
    # The azimuthal angle increases by turn_rate radians per radian of
    # latitude. This rate makes the distance between turns of the spiral
    # about the same as the distance between consecutive points along it.
    n = np.arange(num_points)
    if half_sphere:
        # Midpoints of num_points equal intervals in (0, 1)
        z = (2 * n + 1) / (2 * num_points)
        # The points cover half the area, so they are twice as dense
        turn_rate = math.sqrt(2 * num_points * math.pi)
    else:
        # Midpoints of num_points equal intervals in (-1, 1)
        z = (2 * n + 1 - num_points) / num_points
        turn_rate = math.sqrt(num_points * math.pi)

    latitude = np.arcsin(z)
    azimuthal_angle = turn_rate * latitude
    r = np.sqrt(1 - z ** 2)
    x = r * np.cos(azimuthal_angle)
    y = r * np.sin(azimuthal_angle)
    out = np.stack([x, y, z], axis=1)
    return out


def bit_reversed_2d(num_readouts, num_interleaves, half_sphere=False):
    """Generates the 2D bit-reversed ordering of a uniform spiral.

    The points of uniform_spiral are reordered by seqs.bit_reversal_2d, so
    that consecutive readouts are far apart and each interleave is spread over
    the sphere.

    Args:
        num_readouts: Positive integer specifying the number of readouts per
            interleave.
        num_interleaves: Positive integer specifying the number of
            interleaves.
        half_sphere: If True, the points cover only the top hemisphere, for
            full spokes whose antipodes cover the bottom hemisphere.

    Returns:
        out: NumPy float64 array with shape
            (num_readouts * num_interleaves, 3), in acquisition order.
    """
    num_points = num_readouts * num_interleaves
    spiral = uniform_spiral(num_points, half_sphere=half_sphere)
    order = seqs.bit_reversal_2d(num_readouts, num_interleaves)
    out = spiral[order, :]
    return out
