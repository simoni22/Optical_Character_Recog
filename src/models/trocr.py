"""Pretrained TrOCR wrapper — the recognition half of the hybrid pipeline.

TrOCR pairs a ViT image encoder with a transformer text decoder, pretrained by
Microsoft on (adult) English handwriting. We run it inference-only: no training
in phase 1. This class is the clean seam where a fine-tuned checkpoint drops in
later without touching preprocessing.
"""
from typing import Any

import numpy as np
import torch
from PIL import Image
from transformers import TrOCRProcessor, VisionEncoderDecoderModel


def resolve_device(requested: str = "auto") -> torch.device:
    """Pick MPS on Apple Silicon when available, else CPU. float32 everywhere —
    fp16 on MPS is unreliable for generation."""
    if requested != "auto":
        return torch.device(requested)
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


class TrOCRRecognizer:
    def __init__(
        self,
        checkpoint: str,
        device: str = "auto",
        num_beams: int = 4,
        max_new_tokens: int = 64,
        batch_size: int = 4,
    ) -> None:
        self.checkpoint = checkpoint
        self.device = resolve_device(device)
        self.num_beams = num_beams
        self.max_new_tokens = max_new_tokens
        self.batch_size = batch_size
        self.processor = TrOCRProcessor.from_pretrained(checkpoint)
        self.model = VisionEncoderDecoderModel.from_pretrained(checkpoint)
        self.model.to(self.device)
        self.model.eval()

    @classmethod
    def from_config(cls, config: dict[str, Any], checkpoint: str) -> "TrOCRRecognizer":
        model_cfg = config["model"]
        return cls(
            checkpoint=checkpoint,
            device=model_cfg["device"],
            num_beams=model_cfg["num_beams"],
            max_new_tokens=model_cfg["max_new_tokens"],
            batch_size=model_cfg["batch_size"],
        )

    @staticmethod
    def _to_rgb_pil(image: np.ndarray | Image.Image) -> Image.Image:
        """The processor expects RGB; our pipeline hands over grayscale numpy crops."""
        if isinstance(image, Image.Image):
            return image.convert("RGB")
        if image.ndim == 2:
            return Image.fromarray(image).convert("RGB")
        return Image.fromarray(image[..., ::-1])  # BGR (OpenCV) -> RGB

    @torch.inference_mode()
    def recognize(self, images: list[np.ndarray | Image.Image]) -> list[str]:
        """Transcribe a list of single-line images to strings (order preserved)."""
        texts: list[str] = []
        for start in range(0, len(images), self.batch_size):
            batch = [self._to_rgb_pil(img) for img in images[start:start + self.batch_size]]
            pixel_values = self.processor(images=batch, return_tensors="pt").pixel_values
            generated = self.model.generate(
                pixel_values.to(self.device),
                num_beams=self.num_beams,
                max_new_tokens=self.max_new_tokens,
            )
            texts.extend(self.processor.batch_decode(generated, skip_special_tokens=True))
        return [t.strip() for t in texts]
