from pathlib import Path

import pytest
import torch

from loaders.mill_dataset import MILLDataset


DATASET_ROOT = Path(__file__).resolve().parents[1] / "datasets"


@pytest.mark.parametrize(
    "camera, split, expected_count",
    [
        ("DSLR", "train", 300),
        ("DSLR", "validation", 120),
        ("DSLR", "test", 79),
        ("smartphone", "train", 300),
        ("smartphone", "validation", 120),
        ("smartphone", "test", 80),
    ],
)
def test_mill_dataset(camera, split, expected_count):
    dataset = MILLDataset(DATASET_ROOT, camera, split)

    assert len(dataset) == expected_count

    for sample in dataset:
        assert sample["camera"] == camera
        assert 1 <= sample["illumination_level"] <= 10

        for key in ("input", "target"):
            image = sample[key]

            assert image.shape == (3, 400, 600)
            assert image.dtype == torch.float32
            assert image.min() >= 0
            assert image.max() <= 1


def test_invalid_camera():
    with pytest.raises(ValueError, match="Invalid camera"):
        MILLDataset(DATASET_ROOT, "invalid", "train")


def test_invalid_split():
    with pytest.raises(ValueError, match="Invalid split"):
        MILLDataset(DATASET_ROOT, "DSLR", "invalid")