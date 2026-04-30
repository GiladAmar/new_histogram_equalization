from __future__ import annotations

from typing import Optional

import numpy as np
from numpy.typing import NDArray

__all__ = ["equalize_image"]


def equalize_image(
    bw_image: NDArray[np.uint8],
    considered_region: Optional[NDArray[np.bool_]] = None,
) -> NDArray[np.uint8]:
    if not isinstance(bw_image, np.ndarray) or bw_image.ndim != 2:
        raise ValueError("bw_image must be a 2-D numpy array")

    # np.bincount is O(n) vs np.unique's O(n log n) sort; safe for uint8 inputs
    pixels = bw_image[considered_region] if considered_region is not None else bw_image
    all_counts = np.bincount(pixels.ravel(), minlength=256)
    mask = all_counts > 0
    intensities = np.where(mask)[0].astype(np.uint8)
    counts = all_counts[mask]

    # Derive mean and std from the histogram to avoid a second full-array scan
    n_pixels = counts.sum()
    g_a = float((intensities.astype(np.float64) * counts).sum() / n_pixels)
    g_d = float(
        np.sqrt((((intensities.astype(np.float64) - g_a) ** 2) * counts).sum() / n_pixels)
    )

    L = len(intensities)

    # The algorithm needs at least 4 distinct intensity levels to form
    # four non-empty sub-histogram regions.
    if g_a == 0 or L < 4:
        return bw_image.copy()

    T_float = L * g_d / g_a
    # Clamp T to [2, L-2] so each side has room for a further split
    T = int(np.clip(round(T_float), 2, L - 2))

    N_left = counts[0:T].sum()
    N_right = counts[T:L].sum()

    T_l_cumsum = np.cumsum(counts[0:T])
    valid = np.where(T_l_cumsum <= N_left / 2.0)[0]
    T_l = int(valid[-1]) + 1 if len(valid) else 1
    T_l = int(np.clip(T_l, 1, T - 1))  # keep both [0:T_l] and [T_l:T] non-empty

    T_u_cumsum = np.cumsum(counts[T:L])
    valid = np.where(T_u_cumsum <= N_right / 2.0)[0]
    T_u = T + int(valid[-1]) + 1 if len(valid) else T + 1
    T_u = int(np.clip(T_u, T + 1, L - 1))  # keep both [T:T_u] and [T_u:L] non-empty

    Tm_L1 = np.median(counts[0:T_l])
    Tm_L2 = np.median(counts[T_l:T])
    Tm_U1 = np.median(counts[T:T_u])
    Tm_U2 = np.median(counts[T_u:L])

    Ta_L1 = counts[0:T_l].sum() / float(T_l)
    Ta_L2 = counts[T_l:T].sum() / float(T_float - T_l)
    Ta_U1 = counts[T:T_u].sum() / float(T_u - T_float)
    Ta_U2 = counts[T_u:L].sum() / float(L - T_u)

    # Condition is verbatim from the paper; median of positive counts is always
    # >= 0 so the mean fallback never fires in practice.
    T_L1 = Tm_L1 if Tm_L1 >= 0 else Ta_L1
    T_L2 = Tm_L2 if Tm_L2 >= 0 else Ta_L2
    T_U1 = Tm_U1 if Tm_U1 >= 0 else Ta_U1
    T_U2 = Tm_U2 if Tm_U2 >= 0 else Ta_U2

    hN_L1 = np.clip(counts[0:T_l], 0, T_L1)
    hN_L2 = np.clip(counts[T_l:T], 0, T_L2)
    hN_U1 = np.clip(counts[T:T_u], 0, T_U1)
    hN_U2 = np.clip(counts[T_u:L], 0, T_U2)

    P_L1 = hN_L1 / hN_L1.sum()
    P_L2 = hN_L2 / hN_L2.sum()
    P_U1 = hN_U1 / hN_U1.sum()
    P_U2 = hN_U2 / hN_U2.sum()

    C_L1 = np.cumsum(P_L1)
    C_L2 = np.cumsum(P_L2)
    C_U1 = np.cumsum(P_U1)
    C_U2 = np.cumsum(P_U2)

    f_1 = T_l * (C_L1 - 0.5 * P_L1)
    f_2 = (T_float - T_l) * (C_L2 - 0.5 * P_L2) + T_l
    f_3 = (T_u - T_float) * (C_U1 - 0.5 * P_U1) + T_float
    f_4 = (L - T_u) * (C_U2 - 0.5 * P_U2) + T_u

    mapped_idx = np.clip(
        np.concatenate((f_1, f_2, f_3, f_4)).round().astype(np.intp),
        0,
        L - 1,
    )
    new_intensities = intensities[mapped_idx]

    span = int(new_intensities.max()) - int(new_intensities.min())
    if span == 0:
        return bw_image.copy()
    new_intensities = np.uint8(
        (new_intensities - new_intensities.min()) * 255.0 / span
    )

    # Build a 256-entry lookup table and apply it in one vectorised step
    lut = np.arange(256, dtype=np.uint8)
    lut[intensities] = new_intensities
    return lut[bw_image]
