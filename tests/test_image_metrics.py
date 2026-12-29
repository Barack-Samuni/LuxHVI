import math

import pytest
import torch

from metrics.image_metrics import ImageMetrics


# Test configuration
IMAGE_SHAPE = (3, 64, 64)
DATA_RANGE = 1.0

# Default SSIM luminance stabilization coefficient
SSIM_K1 = 0.01

# Red channel coefficient according to ITU-R BT.601
RED_LUMA_WEIGHT = 0.299


@pytest.fixture(scope="module")
def evaluator():
    """Initialize the evaluator once to avoid reloading LPIPS weights."""
    return ImageMetrics()


@pytest.fixture
def black_image():
    """Create an RGB image with zero intensity in every channel."""
    return torch.zeros(IMAGE_SHAPE)


@pytest.fixture
def white_image():
    """Create an RGB image with maximum intensity in every channel."""
    return torch.ones(IMAGE_SHAPE)


@pytest.fixture
def red_image():
    """Create a pure red RGB image."""
    image = torch.zeros(IMAGE_SHAPE)
    image[0] = 1.0
    return image


def test_identical_images(evaluator):
    """Identical images should produce perfect reconstruction scores."""

    image = torch.rand(IMAGE_SHAPE)

    scores = evaluator(image, image.clone())

    # Zero reconstruction error results in infinite PSNR.
    expected_psnr = math.inf

    # Identical images have perfect structural similarity.
    expected_ssim = 1.0

    # Identical images have no perceptual or color differences.
    expected_lpips = 0.0
    expected_delta_e76 = 0.0

    assert scores["psnr_l"] == expected_psnr
    assert scores["ssim"] == pytest.approx(expected_ssim)
    assert scores["lpips"] == pytest.approx(expected_lpips, abs=1e-6)
    assert scores["delta_e76"] == pytest.approx(expected_delta_e76)


def test_black_vs_white(evaluator, black_image, white_image):
    """Verify metric values for two constant, opposite-intensity images."""

    scores = evaluator(black_image, white_image)

    # Every pixel differs by the full dynamic range.
    # MSE = 1, therefore PSNR = 10 * log10(1 / 1) = 0 dB.
    expected_psnr = 0.0

    # Both images are constant, so their variances and covariance are zero.
    # Only the luminance component of SSIM remains.
    mean_black = 0.0
    mean_white = 1.0

    c1 = (SSIM_K1 * DATA_RANGE) ** 2

    expected_ssim = (
        2 * mean_black * mean_white + c1
    ) / (
        mean_black**2 + mean_white**2 + c1
    )

    # In CIELAB, black and white have approximately zero chromaticity.
    # Their color distance is therefore their lightness difference.
    black_lightness = 0.0
    white_lightness = 100.0

    expected_delta_e76 = white_lightness - black_lightness

    assert scores["psnr_l"] == pytest.approx(expected_psnr, abs=1e-5)
    assert scores["ssim"] == pytest.approx(expected_ssim, abs=1e-6)
    assert scores["delta_e76"] == pytest.approx(expected_delta_e76, abs=0.01)

    # LPIPS is a learned metric, so its exact value is not derived here.
    # Opposite-intensity images should have a positive, finite distance.
    assert scores["lpips"] > 0
    assert math.isfinite(scores["lpips"])


def test_psnr_grayscale_conversion(evaluator, red_image, black_image):
    """Verify that PSNR-L uses the expected BT.601 grayscale conversion."""

    scores = evaluator(red_image, black_image)

    # Pure red RGB (1, 0, 0) becomes 0.299 after grayscale conversion.
    red_luma = RED_LUMA_WEIGHT
    black_luma = 0.0

    # Both images are constant, so every pixel has the same error.
    expected_mse = (red_luma - black_luma) ** 2

    expected_psnr = 10 * math.log10(
        DATA_RANGE**2 / expected_mse
    )

    assert scores["psnr_l"] == pytest.approx(expected_psnr, rel=1e-5)


def test_ssim_channel_averaging(evaluator, red_image, black_image):
    """Verify that RGB SSIM averages the individual channel scores."""

    scores = evaluator(red_image, black_image)

    c1 = (SSIM_K1 * DATA_RANGE) ** 2

    # The red channel compares a constant 1 against a constant 0.
    red_channel_ssim = c1 / (DATA_RANGE**2 + c1)

    # The green and blue channels are identical in both images.
    green_channel_ssim = 1.0
    blue_channel_ssim = 1.0

    channel_scores = [
        red_channel_ssim,
        green_channel_ssim,
        blue_channel_ssim,
    ]

    expected_ssim = sum(channel_scores) / len(channel_scores)

    assert scores["ssim"] == pytest.approx(expected_ssim, abs=1e-6)


def test_lpips_normalization(evaluator, red_image, black_image):
    """Verify that LPIPS performs the required input normalization."""

    scores = evaluator(red_image, black_image)

    # Manually convert the pixel range from [0, 1] to [-1, 1].
    normalized_red = 2 * red_image - 1
    normalized_black = 2 * black_image - 1

    # LPIPS expects a batch dimension and matching device.
    normalized_red = normalized_red.unsqueeze(0).to(evaluator.device)
    normalized_black = normalized_black.unsqueeze(0).to(evaluator.device)

    # Calculate the reference distance with normalization disabled,
    # since we already performed it manually.
    with torch.inference_mode():
        expected_lpips = evaluator.lpips(
            normalized_red,
            normalized_black,
            normalize=False,
        ).item()

    assert scores["lpips"] == pytest.approx(expected_lpips)


@pytest.mark.parametrize(
    "invalid_value",
    [-0.1, 1.1, math.nan, math.inf],
    ids=[
        "negative_pixel",
        "pixel_above_maximum",
        "nan_pixel",
        "infinite_pixel",
    ],
)
def test_invalid_pixel_values(evaluator, black_image, invalid_value):
    """Reject pixel values outside the supported image representation."""

    invalid_image = torch.full(IMAGE_SHAPE, invalid_value)

    with pytest.raises(ValueError, match="finite"):
        evaluator(invalid_image, black_image)


def test_mismatched_image_shapes(evaluator, black_image):
    """Reject image pairs with different spatial dimensions."""

    different_size_image = torch.zeros(3, 128, 128)

    with pytest.raises(ValueError, match="same shape"):
        evaluator(black_image, different_size_image)


def test_invalid_number_of_channels(evaluator):
    """Reject single-channel images because the evaluator expects RGB."""

    grayscale_image = torch.zeros(1, 64, 64)

    with pytest.raises(ValueError, match="RGB"):
        evaluator(grayscale_image, grayscale_image)


def test_unexpected_batch_dimension(evaluator, black_image):
    """Reject batched inputs because the evaluator handles one pair at a time."""

    batched_image = black_image.unsqueeze(0)

    with pytest.raises(ValueError, match="RGB"):
        evaluator(batched_image, batched_image)


def test_image_too_small(evaluator):
    """Reject images below the evaluator's minimum supported resolution."""

    small_image = torch.zeros(3, 16, 16)

    with pytest.raises(ValueError, match="32 x 32"):
        evaluator(small_image, small_image)


def test_invalid_image_dtype(evaluator):
    """Reject integer images because normalized floating-point inputs are expected."""

    integer_image = torch.zeros(IMAGE_SHAPE, dtype=torch.uint8)

    with pytest.raises(TypeError, match="floating-point"):
        evaluator(integer_image, integer_image)