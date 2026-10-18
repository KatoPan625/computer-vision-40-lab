"""AI-assisted reference implementation; not a claim of independently written coursework."""
import numpy as np
from .integral_image import local_mean_std


def adaptive_threshold(img, radius=15, method='bradley', t=0.15, k=0.34):
    """Dark foreground=0, background=255; clipped windows; Sauvola R=128.

    Input must be a nonempty 2D uint8 image. Equality belongs to background.
    """
    if not isinstance(img, np.ndarray):
        raise TypeError('img must be a numpy array')
    if img.ndim != 2 or img.size == 0 or img.dtype != np.uint8:
        raise ValueError('img must be a nonempty 2D uint8 image')
    if isinstance(radius, (bool, np.bool_)) or not isinstance(radius, (int, np.integer)) or radius < 0:
        raise ValueError('radius must be a nonnegative integer')
    if method not in ('bradley', 'sauvola'):
        raise ValueError('method must be bradley or sauvola')
    if not np.isfinite(t) or not 0 <= t < 1 or not np.isfinite(k) or not 0 <= k <= 1:
        raise ValueError('require 0 <= t < 1 and 0 <= k <= 1')
    mean, std = local_mean_std(img, radius)
    threshold = mean * (1-t) if method == 'bradley' else mean * (1+k*(std/128.0-1))
    return np.where(img.astype(np.float64) < threshold, 0, 255).astype(np.uint8)
