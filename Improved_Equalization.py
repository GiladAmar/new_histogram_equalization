import numpy as np


def equalize_image(bw_image, considered_region=None):
    if not isinstance(bw_image, np.ndarray) or bw_image.ndim != 2:
        raise ValueError("bw_image must be a 2-D numpy array")

    if considered_region is not None:
        region_pixels = bw_image[considered_region]
        intensities, counts = np.unique(region_pixels, return_counts=True)
        g_a = np.mean(region_pixels)
        g_d = np.std(region_pixels)
    else:
        intensities, counts = np.unique(bw_image, return_counts=True)
        g_a = np.mean(bw_image)
        g_d = np.std(bw_image)

    L = len(intensities)

    # Degenerate: all pixels identical — nothing to equalize
    if g_a == 0 or L < 2:
        return bw_image.copy()

    T_float = L * g_d / g_a
    # Clamp T so that both left [0:T] and right [T:L] sub-histograms are non-empty
    T = int(np.clip(round(T_float), 1, L - 1))

    N_left = counts[0:T].sum()
    N_right = counts[T:L].sum()

    T_l_cumsum = np.cumsum(counts[0:T])
    valid = np.where(T_l_cumsum <= N_left / 2.0)[0]
    T_l = int(valid[-1]) + 1 if len(valid) else 1
    T_l = min(T_l, T - 1)  # keep [T_l:T] non-empty

    T_u_cumsum = np.cumsum(counts[T:L])
    valid = np.where(T_u_cumsum <= N_right / 2.0)[0]
    T_u = T + int(valid[-1]) + 1 if len(valid) else T + 1
    T_u = min(T_u, L - 1)  # keep [T_u:L] non-empty

    Tm_L1 = np.median(counts[0:T_l])
    Tm_L2 = np.median(counts[T_l:T])
    Tm_U1 = np.median(counts[T:T_u])
    Tm_U2 = np.median(counts[T_u:L])

    Ta_L1 = counts[0:T_l].sum() / float(T_l)
    Ta_L2 = counts[T_l:T].sum() / float(T_float - T_l)
    Ta_U1 = counts[T:T_u].sum() / float(T_u - T_float)
    Ta_U2 = counts[T_u:L].sum() / float(L - T_u)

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
