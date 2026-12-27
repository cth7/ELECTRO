import math

import array_api_compat
import numpy as np
from array_api_compat import array_namespace

from . import geometry


def nearest_neighbors(points, indices, block_size):
    """Finds the nearest neighbor of the points specified by indices.

    Distances are calculated in blocks of rows to limit memory use. Each block
    uses arrays with shape (block_size, num_points).

    Args:
        points: Array with shape (num_points, num_dims).
        indices: Integer array of the indices of the points to find the nearest
            neighbors of.
        block_size: Integer specifying the number of rows in each block.

    Returns:
        out: Integer array with the shape of indices. out[k] is the index of
            the nearest neighbor of the point with index indices[k].
    """
    xp = array_namespace(points, indices)
    device = array_api_compat.device(points)
    num_points, num_dims = points.shape

    # Uses all columns for each block
    columns = xp.arange(num_points, device=device)
    inf = xp.asarray(math.inf, dtype=points.dtype, device=device)

    out = []
    for start in range(0, indices.shape[0], block_size):
        rows = indices[start:start + block_size]
        block = xp.take(points, rows, axis=0)
        # Adding one coordinate (e.g. x, y, z) at a time only needs 2D arrays,
        # which is faster on the CPU than a 3D array of differences. Insert
        # axes so that each row broadcasts against each column.
        distances_sq = xp.zeros((rows.shape[0], num_points),
                                dtype=points.dtype, device=device)
        for k in range(num_dims):
            diff = (xp.expand_dims(block[:, k], axis=1)
                    - xp.expand_dims(points[:, k], axis=0))
            distances_sq += diff * diff
        # Exclude the distance from each point to itself
        is_self = xp.expand_dims(rows, axis=1) == xp.expand_dims(columns,
                                                                 axis=0)
        distances_sq = xp.where(is_self, inf, distances_sq)
        out.append(xp.argmin(distances_sq, axis=1))

    return xp.concat(out, axis=0)


def crr(points, block_size=256):
    """Calculates the CRR metric for a set of points in the unit square.

    CRR stands for Clustered-Random-Regular. This metric decreases to 0 as
    points become more clustered. This metric has a value of around 1 when
    points are randomly distributed. This metric increases as points become
    more evenly spaced.

    Args:
        points: Array with shape (num_points, 2). Points are expected to be in
            the unit square.
        block_size: Integer specifying the number of rows in each block of
            the nearest neighbor search. The numerical result does not depend
            on it.

    Returns:
        out: Python float with the value of the metric.

    References:
        P. J. Clark et al. (1954). Distance to Nearest Neighbor as a Measure of
        Spatial Relationships in Populations. Ecology.
        https://doi.org/10.2307/1931034

        M. J. Dry et al. (2012). Clustering, Randomness, and Regularity:
        Spatial Distributions and Human Performance on the Traveling
        Salesperson Problem and Minimum Spanning Tree Problem. The Journal of
        Problem Solving.
    """
    xp = array_namespace(points)
    device = array_api_compat.device(points)
    num_points = points.shape[0]

    # Include all points in the calculation of CRR, i.e. no regional analysis
    # like the NMNA metric.
    indices = xp.arange(num_points, device=device)
    # Find the indices of the nearest points
    nearest = nearest_neighbors(points, indices, block_size)
    # Calculate the distance to the nearest neighbor
    diff = points - xp.take(points, nearest, axis=0)
    min_d = xp.linalg.vector_norm(diff, axis=1)

    # Then calculate the normalizing factor. This is the expected value of the
    # nearest neighbor distance for randomly distributed points.
    expected_value = 0.5 / num_points ** 0.5

    out = float(xp.mean(min_d)) / expected_value
    return out


def expected_nearest_angle(num_points, antipodal=False):
    """Calculates the expected value of the nearest neighbor angular distance.

    This is the normalizing factor in the NMNA metric. The expected value is
    calculated for all values of N up to and including num_points.

    For N points randomly distributed on the unit sphere, the expected value of
    the angular distance from a point to its nearest neighbor is
    pi * comb(2 * K, K) / 4 ** K, where K = N - 1. This product (excluding the
    pi) can be calculated by cumulatively multiplying the factor
    (2 * k - 1) / (2 * k) for k from 1 to K, where each partial product can be
    used to calculate the expected value for a different value of N.

    The cumulative product gives the values for all K at once, and is much
    faster than math.comb, which is slow for large integers.

    For N random spokes through the center of the sphere, the expected value of
    the angle between a spoke and its nearest neighbor is the Wallis integral
    W(K), where K = N - 1. Its values can be defined recursively as
    W(K) = (K - 1) / K * W(K - 2), with W(0) = pi / 2 and W(1) = 1. There are
    separate cumulative products for the even and odd K.

    Args:
        num_points: Integer specifying the largest number of points in this
            cumulative calculation (excluding antipodes).
        antipodal: If True, calculates the expected value for random spokes
            instead of random points.

    Returns:
        out: NumPy float64 array with shape (num_points + 1,). out[N] is the
            expected value for N points or spokes. out[0] and out[1] are NaN.
    """
    out = np.full(num_points + 1, np.nan)
    if num_points < 2:
        return out

    if not antipodal:
        k = np.arange(1, num_points)
        out[2:] = math.pi * np.cumprod((2 * k - 1) / (2 * k))
        return out

    # w[K] is W(K) for K from 0 to num_points - 1
    w = np.empty(num_points)
    w[0] = math.pi / 2
    w[1] = 1.0
    # The following goes up to and includes num_points - 1
    k = np.arange(2, num_points)
    ratios = (k - 1) / k
    w[2::2] = math.pi / 2 * np.cumprod(ratios[0::2])
    w[3::2] = np.cumprod(ratios[1::2])
    # K = N - 1 (out is indexed by N while w is indexed by K)
    out[2:] = w[1:]
    return out


def nmna(points, polar_angle=0, azimuthal_angle=0, cap_angle=math.pi,
         antipodal=False, expected_value=None, block_size=256):
    """Calculates the NMNA metric for a set of points on the unit sphere.

    The Normalized Mean Nearest neighbor Angular distance metric. This metric
    decreases to 0 as points become more clustered. This metric has a value of
    around 1 when points are randomly distributed. This metric increases as
    points become more evenly spaced.

    This metric can be calculated for a region of the sphere. The region is a
    spherical cap. Under default parameters, the metric is calculated for the
    entire sphere.

    If antipodal is True, the metric is calculated for spokes by considering
    each point and its antipode. The angle between two spokes is the smaller of
    the angles between their ends, which is at most pi / 2. A spoke is on the
    spherical cap if either of its ends is on it.

    Args:
        points: Array with shape (num_points, 3). Points are expected to be on
            the unit sphere. This should include all points, even those not on
            the spherical cap. This should not include antipodes, as those
            points will be created inside this function when antipodal is True.
        polar_angle: Polar angle coordinate of the position of the spherical
            cap in radians.
        azimuthal_angle: Azimuthal angle coordinate of the position of the
            spherical cap in radians.
        cap_angle: Size of the spherical cap. Angle between the center and the
            edge of the cap in radians.
        antipodal: If True, calculates the metric for the spokes from each
            point to its antipode instead.
        expected_value: Float of the expected value of the nearest neighbor
            angular distance for num_points random points (or spokes if
            antipodal is True), which can be calculated by
            expected_nearest_angle. Calculated in this function if None.
        block_size: Integer specifying the number of rows in each block of
            the nearest neighbor search. The numerical result does not depend
            on it.

    Returns:
        out: Python float with the value of the metric, or NaN if no points
            are on the spherical cap.
    """
    xp = array_namespace(points)
    device = array_api_compat.device(points)
    num_points = points.shape[0]

    # Need to figure out which points are on the spherical cap
    # First rotate points to the top of the sphere
    # Calculate rotation matrix
    R_y = geometry.rotation_matrix_3d_y(-polar_angle)
    R_z = geometry.rotation_matrix_3d_z(-azimuthal_angle)
    R = xp.asarray(R_y @ R_z, dtype=points.dtype, device=device)
    # Rotate. Each point is a row, so multiply by the transpose of R.
    points_r = points @ R.T

    # Points that are higher than this z coordinate are on the cap
    z = math.cos(cap_angle)
    heights = points_r[:, 2]
    if antipodal:
        # The antipode is on the cap if the point is below -z
        heights = xp.abs(heights)
    # Indices of points (or spokes) on the cap
    indices = xp.nonzero(heights >= z)[0]
    if indices.shape[0] == 0:
        return math.nan

    candidates = points
    if antipodal:
        # The nearest end of another spoke gives the angle between the spokes.
        # The first num_points rows are the original points, so indices and
        # self exclusion in nearest_neighbors still refer to the original
        # points.
        candidates = xp.concat((points, -points), axis=0)

    # The nearest neighbor by straight-line distance is also the nearest
    # neighbor by angle. So this avoids the additional angle calculation during
    # the nearest neighbor search.
    nearest = nearest_neighbors(candidates, indices, block_size)
    min_d = geometry.angular_distances(xp.take(points, indices, axis=0),
                                       xp.take(candidates, nearest, axis=0))

    # Expected value of the nearest neighbor angular distance for randomly
    # distributed points (or spokes) on the sphere
    if expected_value is None:
        expected_value = float(
            expected_nearest_angle(num_points, antipodal=antipodal)[-1])

    out = float(xp.mean(min_d)) / expected_value
    return out


def consecutive_angles(points, circular=False):
    """Calculates the angle between each point and the next one.

    For full spokes, the angle is measured between heads, so the spokes should
    be oriented first, for example with points.orient_spokes.

    Args:
        points: Array with shape (num_points, 3). Points are expected to be on
            the unit sphere.
        circular: If True, also includes the angle from the last point back to
            the first.

    Returns:
        out: Array of angles in radians with shape (num_points - 1,), or
            (num_points,) if circular is True. out[i] is the angle between
            points[i] and the next point.
    """
    xp = array_namespace(points)
    if circular:
        next_points = xp.roll(points, -1, axis=0)
        return geometry.angular_distances(points, next_points)
    out = geometry.angular_distances(points[:-1, :], points[1:, :])
    return out
