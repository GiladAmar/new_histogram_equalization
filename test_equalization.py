import numpy as np
import pytest
from Improved_Equalization import equalize_image


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _make_image(h: int, w: int, seed: int = 0) -> np.ndarray:
    return np.random.default_rng(seed).integers(0, 256, (h, w), dtype=np.uint8)


# ---------------------------------------------------------------------------
# Basic output contract
# ---------------------------------------------------------------------------

def test_output_shape_and_dtype():
    img = _make_image(64, 64)
    out = equalize_image(img)
    assert out.shape == img.shape
    assert out.dtype == np.uint8


def test_output_range():
    img = _make_image(128, 128)
    out = equalize_image(img)
    assert out.min() >= 0
    assert out.max() <= 255


def test_does_not_mutate_input():
    img = _make_image(64, 64)
    original = img.copy()
    equalize_image(img)
    np.testing.assert_array_equal(img, original)


# ---------------------------------------------------------------------------
# Degenerate / edge inputs
# ---------------------------------------------------------------------------

def test_uniform_image_returns_copy():
    img = np.full((64, 64), 128, dtype=np.uint8)
    out = equalize_image(img)
    np.testing.assert_array_equal(out, img)


def test_two_value_image():
    img = np.zeros((64, 64), dtype=np.uint8)
    img[32:, :] = 255
    out = equalize_image(img)
    assert out.shape == img.shape
    assert out.dtype == np.uint8


def test_single_pixel_image():
    img = np.array([[42]], dtype=np.uint8)
    out = equalize_image(img)
    assert out.shape == (1, 1)
    assert out.dtype == np.uint8


def test_very_low_contrast_image():
    # std ≈ 0 relative to mean → T rounds to 0; must not crash
    img = np.full((64, 64), 200, dtype=np.uint8)
    img[0, 0] = 201
    out = equalize_image(img)
    assert out.shape == img.shape


def test_high_contrast_image():
    img = np.tile(np.arange(256, dtype=np.uint8), (4, 1))
    out = equalize_image(img)
    assert out.shape == img.shape
    assert out.dtype == np.uint8


# ---------------------------------------------------------------------------
# considered_region
# ---------------------------------------------------------------------------

def test_considered_region_full_image_output():
    img = _make_image(64, 64, seed=7)
    mask = np.ones_like(img, dtype=bool)
    out_region = equalize_image(img, considered_region=mask)
    out_full = equalize_image(img)
    # With a mask covering the whole image the stats are identical
    np.testing.assert_array_equal(out_region, out_full)


def test_considered_region_partial():
    img = _make_image(64, 64, seed=3)
    mask = img > 128
    if mask.sum() < 2:
        pytest.skip("mask too sparse for this seed")
    out = equalize_image(img, considered_region=mask)
    assert out.shape == img.shape
    assert out.dtype == np.uint8


# ---------------------------------------------------------------------------
# Input validation
# ---------------------------------------------------------------------------

def test_rejects_1d_array():
    with pytest.raises(ValueError):
        equalize_image(np.zeros(64, dtype=np.uint8))


def test_rejects_3d_array():
    with pytest.raises(ValueError):
        equalize_image(np.zeros((64, 64, 3), dtype=np.uint8))


def test_rejects_non_array():
    with pytest.raises((ValueError, AttributeError)):
        equalize_image([[1, 2], [3, 4]])


# ---------------------------------------------------------------------------
# Determinism
# ---------------------------------------------------------------------------

def test_deterministic():
    img = _make_image(128, 128, seed=99)
    assert np.array_equal(equalize_image(img), equalize_image(img))


# ---------------------------------------------------------------------------
# Various sizes
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("h,w", [(1, 256), (256, 1), (100, 200), (300, 400)])
def test_various_sizes(h, w):
    img = _make_image(h, w)
    out = equalize_image(img)
    assert out.shape == (h, w)
    assert out.dtype == np.uint8
