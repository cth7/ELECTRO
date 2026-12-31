import numpy as np


def supergolden_ratio():
    # Polynomial coefficients
    coeffs = [1, -1, 0, -1]
    roots = np.roots(coeffs)
    # Take the only real root
    real_roots = roots[roots.imag == 0]
    assert len(real_roots) == 1
    root = real_roots[0].real
    assert root > 0
    return root


def golden_mean_2d(reverse=False):
    """Returns the 2D golden mean.

    Args:
        reverse: Boolean specifying whether to reverse the order of the
            components. True corresponds to the order used in Chan et al.

    References:
        R. W. Chan et al. (2009). Temporal stability of adaptive 3D radial MRI
        using multidimensional golden means. Magnetic Resonance in Medicine.
        https://doi.org/10.1002/mrm.21837
    """
    p = supergolden_ratio()
    if reverse:
        return np.array([1 / p ** 2, 1 / p])
    else:
        return np.array([1 / p, 1 / p ** 2])


def tiny_golden_mean_2d(order, reverse=False):
    """Returns the 2D tiny golden mean.

    Larger orders give smaller angles between consecutive points. Order 1 is
    the 2D golden mean from golden_mean_2d.

    Args:
        order: Positive integer specifying the tiny order N.
        reverse: Boolean specifying whether to reverse the order of the
            components. True corresponds to the order used in Chan et al.
            and Fyrdahl et al.

    References:
        A. Fyrdahl et al. (2021). Generalization of three-dimensional
        golden-angle radial acquisition to reduce eddy current artifacts in
        bSSFP CMR imaging. Magnetic Resonance Materials in Physics, Biology
        and Medicine. https://doi.org/10.1007/s10334-020-00859-z

        R. W. Chan et al. (2009). Temporal stability of adaptive 3D radial MRI
        using multidimensional golden means. Magnetic Resonance in Medicine.
        https://doi.org/10.1002/mrm.21837
    """
    phi_1, phi_2 = golden_mean_2d(reverse=True)
    tiny_2 = 1 / (order - 1 + 1 / phi_2)
    tiny_1 = tiny_2 / (1 + phi_1)
    if reverse:
        return np.array([tiny_1, tiny_2])
    else:
        return np.array([tiny_2, tiny_1])


def plastic_ratio():
    # Polynomial coefficients
    coeffs = [1, 0, -1, -1]
    roots = np.roots(coeffs)
    # Take the only real root
    real_roots = roots[roots.imag == 0]
    assert len(real_roots) == 1
    root = real_roots[0].real
    assert root > 0
    return root


def plastic_point(reverse=False):
    """Returns the 2D point corresponding to the plastic ratio.

    Args:
        reverse: Boolean specifying whether to reverse the order of the
            components.
    """
    p = plastic_ratio()
    if reverse:
        return np.array([1 / p ** 2, 1 / p])
    else:
        return np.array([1 / p, 1 / p ** 2])
