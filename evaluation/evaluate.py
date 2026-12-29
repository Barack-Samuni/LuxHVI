"""Evaluate MILL-s image pairs and summarize performance across illumination levels."""

from pathlib import Path
from typing import Callable

import pandas as pd
import torch
from tqdm import tqdm

from loaders.mill_dataset import MILLDataset
from metrics.image_metrics import ImageMetrics


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATASET_ROOT = PROJECT_ROOT / "datasets"
RESULTS_ROOT = PROJECT_ROOT / "results"

CAMERAS = ("DSLR", "smartphone")
METRICS = ["psnr_l", "ssim", "lpips", "delta_e76"]


@torch.inference_mode()
def evaluate_dataset(
    dataset: MILLDataset,
    evaluator: ImageMetrics,
    enhance: Callable | None = None,
) -> pd.DataFrame:
    """Evaluate individual images and collect reconstruction metrics.

    Args:
        dataset: MILL dataset for a specific camera and split.
        evaluator: Initialized image quality evaluator.
        enhance: Optional inference function receiving a single RGB
            image and returning an enhanced image of the same shape.
            If None, evaluate the original low-light images.

    Returns:
        DataFrame containing per-image evaluation results.
    """

    results = []

    for index in tqdm(range(len(dataset)), desc=f"Evaluating {dataset.camera}: "):
        sample = dataset[index]
        input_image = sample["input"]
        target_image = sample["target"]

        # Apply the enhancement model if provided.
        if enhance is None:
            enhanced_image = input_image
        else:
            enhanced_image = enhance(input_image)

        # Compare the reconstructed image against its ground truth.
        scores = evaluator(enhanced_image, target_image)

        results.append(
            {
                "camera": sample["camera"],
                "scene_id": sample["scene_id"],
                "filename": sample["filename"],
                "illumination_level": sample["illumination_level"],
                **scores,
            }
        )

    return pd.DataFrame(results)


def summarize_results(
    images: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Calculate reconstruction quality and illumination robustness.

    Args:
        images: DataFrame containing individual image metrics.

    Returns:
        A DataFrame containing mean metrics per illumination level
        and a DataFrame containing overall performance and robustness
        statistics for each camera.
    """

    # Group individual images by camera and illumination level.
    groups = images.groupby(["camera", "illumination_level"])

    # Calculate the mean of each metric within each illumination level.
    levels = groups[METRICS].mean()

    # Record the number of images contributing to each level.
    levels.insert(0, "image_count", groups.size())

    # Group illumination-level means by camera.
    by_camera = levels.groupby(level="camera")[METRICS]

    # Calculate population statistics across illumination levels.
    summary = pd.concat(
        {
            "mean": by_camera.mean(),
            "std": by_camera.std(ddof=0),
            "range": by_camera.max() - by_camera.min(),
        },
        axis=1,
    )

    # Flatten column names for convenient CSV export.
    summary.columns = [
        f"{metric}_{statistic}"
        for statistic, metric in summary.columns
    ]

    return levels.reset_index(), summary.reset_index()


def save_results(
    images: pd.DataFrame,
    levels: pd.DataFrame,
    summary: pd.DataFrame,
    output_dir: Path,
) -> None:
    """Export evaluation results to CSV files.

    Args:
        images: Individual image metrics.
        levels: Mean metrics per illumination level.
        summary: Overall performance and robustness statistics.
        output_dir: Destination directory for the CSV files.
    """

    output_dir.mkdir(parents=True, exist_ok=True)

    images.to_csv(
        output_dir / "per_image.csv",
        index=False,
    )

    levels.to_csv(
        output_dir / "per_level.csv",
        index=False,
    )

    summary.to_csv(
        output_dir / "summary.csv",
        index=False,
    )


def run_evaluation(
    model_name: str,
    enhance: Callable | None = None,
    split: str = "test",
    results_root: Path = RESULTS_ROOT,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Run the complete MILL-s evaluation for both cameras.

    Args:
        model_name: Name used to organize evaluation results.
        enhance: Optional image enhancement inference function.
        split: Dataset split to evaluate.
        results_root: Root directory for evaluation results.

    Returns:
        Three DataFrames containing individual image metrics,
        per-level metrics and overall summary statistics.
    """

    evaluator = ImageMetrics()

    print(f"Model: {model_name}")
    print(f"Device: {evaluator.device}")
    print(f"Split: {split}")

    camera_results = []

    for camera in CAMERAS:
        dataset = MILLDataset(
            root=DATASET_ROOT,
            camera=camera,
            split=split,
        )

        results = evaluate_dataset(
            dataset=dataset,
            evaluator=evaluator,
            enhance=enhance,
        )

        camera_results.append(results)

    # Combine individual results from both cameras.
    images = pd.concat(camera_results, ignore_index=True)

    # Calculate per-level and overall statistics.
    levels, summary = summarize_results(images)

    # Save results separately for each model and dataset split.
    output_dir = results_root / model_name / split

    save_results(
        images=images,
        levels=levels,
        summary=summary,
        output_dir=output_dir,
    )

    print("\nEvaluation summary:")
    print(summary.set_index("camera").T.round(4).to_string())

    print(f"\nResults saved to: {output_dir}")

    return images, levels, summary