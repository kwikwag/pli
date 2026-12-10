"""Full-resolution BT.601 luma SSIM with a fixed reference and valid windows."""

import numpy as np
from scipy.ndimage import gaussian_filter


def window(plane):
    return gaussian_filter(plane, sigma=1.5, radius=5)[5:-5, 5:-5]


class LumaSSIM:
    def __init__(self, rgb):
        if min(rgb.shape[:2]) < 11:
            raise ValueError("valid SSIM windows require at least 11 pixels per axis")
        self.reference = np.asarray(rgb, dtype=np.float64) @ [0.299, 0.587, 0.114]
        self.mean = window(self.reference)
        self.variance = window(self.reference**2) - self.mean**2

    def __call__(self, rgb):
        plane = np.asarray(rgb, dtype=np.float64) @ [0.299, 0.587, 0.114]
        mean = window(plane)
        variance = window(plane**2) - mean**2
        covariance = window(self.reference * plane) - self.mean * mean
        c1, c2 = (0.01 * 255) ** 2, (0.03 * 255) ** 2
        return (
            (2 * self.mean * mean + c1)
            * (2 * covariance + c2)
            / ((self.mean**2 + mean**2 + c1) * (self.variance + variance + c2))
        ).mean()
