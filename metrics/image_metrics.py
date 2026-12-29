import lpips
import torch
from kornia.color import rgb_to_grayscale, rgb_to_lab
from torchmetrics.functional.image import (
    peak_signal_noise_ratio,
    structural_similarity_index_measure,
)


class ImageMetrics:
    """Full-reference image quality evaluation for RGB images."""

    def __init__(self, device=None):
        if device is None:
            device = "cuda" if torch.cuda.is_available() else "cpu"

        self.device = torch.device(device)

        self.lpips = lpips.LPIPS(
            net="alex",
            verbose=False,
        ).eval().to(self.device)

    @staticmethod
    def _validate_inputs(
            enhanced: torch.Tensor,
            target: torch.Tensor,
    ) -> None:
        """Validate image dimensions, data types and pixel values."""

        if enhanced.shape != target.shape:
            raise ValueError("Images must have the same shape")

        if enhanced.ndim != 3 or enhanced.shape[0] != 3:
            raise ValueError("Expected RGB images with shape (3, H, W)")

        if min(enhanced.shape[1:]) < 32:
            raise ValueError("Minimum image size is 32 x 32")

        for image in (enhanced, target):
            if not image.is_floating_point():
                raise TypeError("Expected floating-point images")

            valid_pixels = torch.logical_and(image >= 0, image <= 1)

            if not torch.all(valid_pixels).item():
                raise ValueError("Expected finite pixel values in [0, 1]")

    @torch.inference_mode()
    def __call__(self, enhanced, target):
        """Calculate PSNR-L, SSIM, LPIPS and Delta E76."""

        self._validate_inputs(enhanced, target)

        enhanced = enhanced.to(self.device, dtype=torch.float32).unsqueeze(0)
        target = target.to(self.device, dtype=torch.float32).unsqueeze(0)

        # PSNR-L
        enhanced_gray = rgb_to_grayscale(enhanced)
        target_gray = rgb_to_grayscale(target)

        psnr_l = peak_signal_noise_ratio(
            enhanced_gray,
            target_gray,
            data_range=1.0,
        )

        # SSIM
        ssim = structural_similarity_index_measure(
            enhanced,
            target,
            data_range=1.0,
        )

        if not isinstance(ssim, torch.Tensor):
            raise TypeError("Expected SSIM to return a single tensor")

        # LPIPS
        lpips_score = self.lpips(
            enhanced,
            target,
            normalize=True,
        )

        # Delta E76
        enhanced_lab = rgb_to_lab(enhanced)
        target_lab = rgb_to_lab(target)

        color_difference = enhanced_lab - target_lab

        delta_e76 = torch.linalg.vector_norm(
            color_difference,
            dim=1,
        ).mean()

        return {
            "psnr_l": psnr_l.item(),
            "ssim": ssim.item(),
            "lpips": lpips_score.item(),
            "delta_e76": delta_e76.item(),
        }