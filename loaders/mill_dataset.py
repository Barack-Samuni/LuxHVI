from pathlib import Path

from PIL import Image
from torch.utils.data import Dataset
from torchvision.transforms import ToTensor


class MILLDataset(Dataset):
    def __init__(self, root, camera, split):
        """Initialize a MILL dataset for one camera and split.

        Args:
            root: Root directory containing the ``MILLs-<camera>/<split>`` folders.
            camera: Camera dataset to load; must be ``"DSLR"`` or ``"smartphone"``.
            split: Dataset split to load; must be ``"train"``, ``"validation"``,
                or ``"test"``.

        Raises:
            ValueError: If ``camera`` or ``split`` is not supported.
            FileNotFoundError: If the input directory has no PNG samples, or a
                sample is missing its ground-truth image.
        """
        if camera not in ("DSLR", "smartphone"):
            raise ValueError(f"Invalid camera: {camera}")

        if split not in ("train", "validation", "test"):
            raise ValueError(f"Invalid split: {split}")

        self.camera = camera
        self.split = split
        self.transform = ToTensor()

        dataset_dir = Path(root) / f"MILLs-{camera}" / split

        self.input_dir = dataset_dir / "input"
        self.gt_dir = dataset_dir / "gt"

        self.samples = self._build_samples()

    def _build_samples(self):
        """Discover input/ground-truth pairs and their scene metadata.

        Input PNGs are processed in sorted path order. Each input filename stem
        must end in ``-<level>``; the preceding text is the scene ID and the
        level must be an integer from 1 through 10. Its target is
        ``gt/<scene_id>.png``.

        Returns:
            A list of ``(input_path, target_path, scene_id, level)`` tuples.

        Raises:
            ValueError: If an input stem cannot be split into a scene ID and
                level, the level is not an integer, or it is outside 1–10.
            FileNotFoundError: If a matching target is missing or no input PNGs
                are found.
        """
        samples = []

        for input_path in sorted(self.input_dir.glob("*.png")):
            scene_id, level = input_path.stem.rsplit("-", 1)
            level = int(level)

            if not 1 <= level <= 10:
                raise ValueError(f"Invalid illumination level: {input_path}")

            target_path = self.gt_dir / f"{scene_id}.png"

            if not target_path.is_file():
                raise FileNotFoundError(target_path)

            samples.append((input_path, target_path, scene_id, level))

        if not samples:
            raise FileNotFoundError(f"No images found in {self.input_dir}")

        return samples

    def __len__(self):
        """Return the number of input/ground-truth samples in the dataset."""
        return len(self.samples)

    def __getitem__(self, index):
        """Load one sample by index.

        Both images are converted to RGB and transformed into tensors. The
        returned mapping contains ``input`` and ``target`` image tensors,
        integer ``illumination_level``, ``scene_id``, the dataset ``camera``,
        and the input image's ``filename``.

        Args:
            index: Index of the sample to load.

        Returns:
            A dictionary containing the input and target tensors and their
            sample metadata.

        Raises:
            IndexError: If ``index`` is outside the available sample range.
            OSError: If an image cannot be opened or decoded.
        """
        input_path, target_path, scene_id, level = self.samples[index]

        with Image.open(input_path) as image:
            input_image = self.transform(image.convert("RGB"))

        with Image.open(target_path) as image:
            target_image = self.transform(image.convert("RGB"))

        return {
            "input": input_image,
            "target": target_image,
            "illumination_level": level,
            "scene_id": scene_id,
            "camera": self.camera,
            "filename": input_path.name,
        }