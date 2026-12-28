import numpy as np


def narayanas_cows(num_terms):
    """Returns Narayana's cows sequence.

    Each term in the sequence is the sum of the previous term and the term
    three places before it. The first three terms are 1, 1, 1. The ratio
    between consecutive terms approaches the supergolden ratio.

    Args:
        num_terms: Integer specifying the total number of terms in the
            sequence to return.

    Returns:
        out: Array containing the sequence of integers.

    References:
        The On-line Encyclopedia of Integer Sequences. Entry A000930.
        https://oeis.org/A000930
    """
    seq = np.zeros(num_terms, dtype=int)
    seq[:3] = 1
    for i in range(3, num_terms):
        seq[i] = seq[i - 1] + seq[i - 3]

    return seq


def van_der_corput(num_terms, base, n0=0):
    """Returns the van der Corput sequence for the given base.

    Term n reverses the base digits of n across the radix point. For example,
    in base 10, n = 123 gives 0.321. The terms are in [0, 1).

    Args:
        num_terms: Integer specifying the total number of terms in the
            sequence to return.
        base: Integer of at least 2. Base in which the number n is represented.
        n0: By default the sequence starts with n=0, 1, 2,... Change this
            integer to start the sequence at a later term. For example, use 1
            to skip the term 0.

    Returns:
        out: NumPy float64 array with shape (num_terms,).
    """
    n = np.arange(n0, num_terms + n0)
    out = np.zeros(num_terms)
    scale = 1 / base
    # Each pass moves the last remaining digit of n to the next place after
    # the radix point
    while np.any(n > 0):
        # n % base gets the rightmost digit of n when n is written in the given
        # base. The obtained digit is divided by base ** k to put it in the
        # k-th place after the radix point.
        out += (n % base) * scale
        # This floor division discards the rightmost digit of n when n is
        # written in the given base.
        n = n // base
        # Increase the power of the base by 1 so that the next digit is placed
        # in the next place after the radix point.
        scale /= base

    return out


def bit_reversal(num_terms):
    """Returns the bit-reversal permutation of 0, 1, ..., num_terms - 1.

    For a power of 2, term n is n with its binary digits reversed. Other
    lengths use the first num_terms terms of the next power of 2, ranked
    from 0 to num_terms - 1.

    Args:
        num_terms: Positive integer specifying the length of the permutation.

    Returns:
        out: NumPy integer array with shape (num_terms,).
    """
    # The base-2 van der Corput sequence is the bit reversal divided by the
    # next power of 2, so its ranks are the same as the bit reversal's
    values = van_der_corput(num_terms, 2)
    out = np.argsort(np.argsort(values))
    return out


def bit_reversal_2d(num_readouts, num_interleaves):
    """Returns the 2D bit-reversal ordering of a set of readouts.

    The readouts are numbered 0, 1, ..., num_readouts * num_interleaves - 1,
    for example along a uniform spiral. They are split into num_readouts
    blocks of num_interleaves consecutive readouts. Readout i of interleave j
    is taken from the block bit_reversal(num_readouts)[(i + j) % num_readouts]
    at the position bit_reversal(num_interleaves)[j] within the block.

    Translated from MATLAB code provided by Kevin M. Johnson.

    Args:
        num_readouts: Positive integer specifying the number of readouts per
            interleave.
        num_interleaves: Positive integer specifying the number of
            interleaves.

    Returns:
        out: NumPy integer array with shape
            (num_readouts * num_interleaves,). Interleaves are consecutive,
            and out[k] is the number of the k-th readout acquired.
    """
    block_order = bit_reversal(num_readouts)
    position_order = bit_reversal(num_interleaves)
    # Rows are interleaves and columns are readouts within an interleave
    interleave = np.arange(num_interleaves).reshape((-1, 1))
    readout = np.arange(num_readouts).reshape((1, -1))
    # Each interleave starts at a different block
    block = block_order[(readout + interleave) % num_readouts]
    position = position_order[interleave]
    out = (num_interleaves * block + position).ravel()
    return out
