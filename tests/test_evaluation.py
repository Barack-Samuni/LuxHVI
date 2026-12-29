"""Test MILL-s evaluation, statistical aggregation and CSV export."""

import math
from pathlib import Path

import pandas as pd
import pytest

from evaluation.evaluate import run_evaluation, summarize_results


METRICS = ("psnr_l", "ssim", "lpips", "delta_e76")

CAMERAS = ("DSLR", "smartphone")

EXPECTED_CAMERA_COUNTS = {
    "DSLR": 79,
    "smartphone": 80,
}

EXPECTED_LEVELS = list(range(1, 11))

IMAGES_PER_LEVEL = 8


@pytest.fixture(scope="module")
def evaluation_results(
    tmp_path_factory: pytest.TempPathFactory,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, Path]:
    """Run the complete evaluation once for all integration tests.

    Use a temporary directory to avoid overwriting experimental results.
    Evaluate the original low-light images against their ground truth.
    """

    results_root = tmp_path_factory.mktemp("evaluation")

    images, levels, summary = run_evaluation(
        model_name="unprocessed",
        split="test",
        results_root=results_root,
    )

    output_dir = results_root / "unprocessed" / "test"

    return images, levels, summary, output_dir


def test_evaluation_image_count(evaluation_results):
    """Verify that every available MILL-s test image was evaluated once."""

    images, _, _, _ = evaluation_results

    actual_camera_counts = images.groupby("camera").size().to_dict()

    assert actual_camera_counts == EXPECTED_CAMERA_COUNTS

    # Each camera and filename combination must be unique.
    duplicate_images = images.duplicated(["camera", "filename"])

    assert not duplicate_images.any()


def test_evaluation_metrics(evaluation_results):
    """Verify that all four metrics produce finite numerical values."""

    images, _, _, _ = evaluation_results

    for metric in METRICS:
        assert images[metric].map(math.isfinite).all(), (
            f"Invalid values detected in {metric}"
        )


def test_illumination_levels(evaluation_results):
    """Verify that both cameras contain all ten illumination levels."""

    _, levels, summary, _ = evaluation_results

    # Each camera should appear exactly once in the summary.
    assert sorted(summary["camera"]) == sorted(CAMERAS)

    for camera in CAMERAS:
        camera_levels = levels.loc[
            levels["camera"] == camera,
            "illumination_level",
        ]

        # Each illumination level should appear exactly once per camera.
        assert sorted(camera_levels) == EXPECTED_LEVELS


def test_images_per_level(evaluation_results):
    """Verify image counts, including the missing DSLR level 9 image."""

    _, levels, _, _ = evaluation_results

    for row in levels.itertuples():
        expected_count = IMAGES_PER_LEVEL

        # The authors removed one corrupted DSLR image at level 9.
        if row.camera == "DSLR" and row.illumination_level == 9:
            expected_count -= 1

        assert row.image_count == expected_count, (
            f"Unexpected image count for {row.camera}, "
            f"illumination level {row.illumination_level}. "
            f"Expected {expected_count}, got {row.image_count}."
        )


def test_summary_statistics():
    """Verify aggregation using predefined, analytically known values.

    Unequal sample counts ensure that each illumination level receives
    equal importance regardless of its number of images.
    """

    # Levels 1 and 2 contain two images each.
    # Level 3 contains only one image.
    images = pd.DataFrame(
        {
            "camera": ["DSLR"] * 5,
            "illumination_level": [1, 1, 2, 2, 3],
            "psnr_l": [10, 20, 20, 30, 35],
            "ssim": [0.2, 0.4, 0.4, 0.6, 0.7],
            "lpips": [0.9, 0.7, 0.6, 0.4, 0.2],
            "delta_e76": [35, 25, 25, 15, 10],
        }
    )

    levels, summary = summarize_results(images)

    # Expected means calculated independently for each illumination level.
    expected_level_means = {
        "psnr_l": [15.0, 25.0, 35.0],
        "ssim": [0.3, 0.5, 0.7],
        "lpips": [0.8, 0.5, 0.2],
        "delta_e76": [30.0, 20.0, 10.0],
    }

    for metric, values in expected_level_means.items():
        # Verify the mean of each individual illumination level.
        assert levels[metric].tolist() == pytest.approx(values)

        number_of_levels = len(values)

        # Calculate the expected mean across illumination levels.
        expected_mean = sum(values) / number_of_levels

        # Calculate the population variance across illumination levels.
        squared_deviations = [
            (value - expected_mean) ** 2
            for value in values
        ]

        expected_variance = sum(squared_deviations) / number_of_levels

        # Standard deviation is the square root of the variance.
        expected_std = math.sqrt(expected_variance)

        # Range is the difference between the maximum and minimum scores.
        expected_range = max(values) - min(values)

        assert summary.loc[0, f"{metric}_mean"] == pytest.approx(
            expected_mean
        )

        assert summary.loc[0, f"{metric}_std"] == pytest.approx(
            expected_std
        )

        assert summary.loc[0, f"{metric}_range"] == pytest.approx(
            expected_range
        )


def test_csv_export(evaluation_results):
    """Verify that exported CSV files preserve the calculated results."""

    images, levels, summary, output_dir = evaluation_results

    expected_files = {
        "per_image.csv": images,
        "per_level.csv": levels,
        "summary.csv": summary,
    }

    for filename, expected_dataframe in expected_files.items():
        file_path = output_dir / filename

        # Verify that the CSV file was created.
        assert file_path.is_file(), f"Missing CSV file: {filename}"

        # Read the exported results back into a DataFrame.
        exported_dataframe = pd.read_csv(file_path)

        # Allow small floating-point differences caused by CSV serialization.
        pd.testing.assert_frame_equal(
            exported_dataframe,
            expected_dataframe,
            check_exact=False,
            rtol=1e-6,
            atol=1e-8,
        )