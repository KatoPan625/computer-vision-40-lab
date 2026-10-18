"""AI-written reference: 2D convolution with zero padding and same-size output."""

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view


def convolve2d(image, kernel):
    """Convolve nonempty real 2D arrays; return float64 with image.shape.

    Outside-image values are zero. For even kernels, use the same alignment
    as a centered crop of full convolution starting at (kernel_size - 1) // 2.
    Neither input is modified; negative responses are preserved.
    """
    image = np.asarray(image)
    kernel = np.asarray(kernel)
    for array in (image, kernel):
        if array.ndim != 2 or array.size == 0:
            raise ValueError("image and kernel must be nonempty 2D arrays")
        if array.dtype.kind not in "buif":
            raise TypeError("image and kernel must contain real numeric values")
        if not np.isfinite(array).all():
            raise ValueError("image and kernel must contain finite values")

    image = image.astype(np.float64, copy=False)
    kernel = kernel.astype(np.float64, copy=False)
    kh, kw = kernel.shape
    padded = np.pad(
        image,
        ((kh // 2, (kh - 1) // 2), (kw // 2, (kw - 1) // 2)),
        mode="constant",
    )
    windows = sliding_window_view(padded, (kh, kw))
    return np.einsum("ijmn,mn->ij", windows, kernel[::-1, ::-1])


if __name__ == "__main__":
    image = np.arange(25, dtype=np.uint8).reshape(5, 5)
    original = image.copy()
    np.testing.assert_array_equal(convolve2d(image, [[1]]), image)
    np.testing.assert_array_equal(image, original)

    # An asymmetric kernel reveals a missing flip (correlation instead of convolution).
    impulse = np.zeros((5, 5))
    impulse[2, 2] = 1
    kernel = np.arange(1, 10).reshape(3, 3)
    expected = np.zeros((5, 5))
    expected[1:4, 1:4] = kernel
    np.testing.assert_array_equal(convolve2d(impulse, kernel), expected)

    np.testing.assert_array_equal(
        convolve2d([[1, 2], [3, 4]], [[1, 2], [3, 4]]), [[1, 4], [6, 20]]
    )
    np.testing.assert_array_equal(convolve2d([[2]], np.ones((3, 5))), [[2]])
    result = convolve2d(np.full((3, 3), 255, dtype=np.uint8), np.ones((3, 3)))
    assert result.dtype == np.float64 and result[1, 1] == 2295
    np.testing.assert_array_equal(convolve2d([[2.5]], [[-2]]), [[-5]])

    for invalid in ([], [1, 2], [[np.nan]]):
        try:
            convolve2d(invalid, [[1]])
        except ValueError:
            pass
        else:
            raise AssertionError("Invalid input was accepted")
    print("PASS: identity, input preservation, kernel flip, even/large kernels,")
    print("      uint8 overflow prevention, signed floats and invalid inputs.")
