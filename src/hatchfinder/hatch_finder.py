
from collections.abc import Hashable
from typing import Any, Literal

import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from pathlib import Path

from .hatch_encoder import HatchEncoder
from .drawing_encoder import DrawingEncoder
from .output_comparison import OutputComparison
from .heatmap_decoder import HeatmapDecoder
from .pixel_correlation import PixelCorrelation
from .cross_attention import CrossAttention
from .config import Config, model_config_from_pt_data
from . import checkpoint
from . import inference, losses

class HatchFinder(nn.Module):
    def __init__(
        self,
        config: Config | None = None,
        *,
        device: Literal["auto", "cpu", "cuda"] | None = None,
        load_model_path: Path | None = None,
        **model_overrides: Any,
    ) -> None:
        super().__init__()

        pt_data = None
        saved_model_config = None
        if load_model_path is not None:
            pt_data = torch.load(
                load_model_path,
                map_location="cpu",
                weights_only=True,
            )
            saved_model_config = model_config_from_pt_data(pt_data)

        if config is None:
            config = Config()
        else:
            config = config.model_copy(deep=True)

        if saved_model_config is not None:
            config.model = saved_model_config

        if model_overrides:
            config.model = config.model.with_overrides(model_overrides)
        if device is not None:
            config.runtime = type(config.runtime).model_validate({
                **config.runtime.model_dump(),
                "device": device,
            })

        self.config = config
        model_config = config.model

        self.hatch_encoder = HatchEncoder(model_config)
        self.drawing_encoder = DrawingEncoder(model_config)
        self.output_comparison = OutputComparison(model_config)
        self.heatmap_decoder = HeatmapDecoder(model_config)

        matching_levels = [(index, stage, match) for index, stage in enumerate(model_config.levels)
                           if (match := stage.enabled_matching) is not None]
        self.hatch_projections = nn.ModuleDict({
            str(index): nn.Linear(stage.hatch.channels * stage.hatch.pool_size ** 2, match.dim)
            for index, stage, match in matching_levels
        })
        self.drawing_projections = nn.ModuleDict({
            str(index): nn.Conv2d(stage.drawing.channels, model_config.drawing_match_dim(index), kernel_size=1)
            for index, stage, _ in matching_levels
        })
        self.cross_attention = nn.ModuleDict({
            str(index): CrossAttention(
                hatch_channels=stage.hatch.channels,
                match_dim=match.dim,
                output_dim=match.feature_dim,
                settings=match.cross_attention,
                multiscale=len(model_config.cross_attention.hatch_scales) > 1,
            )
            for index, stage, match in matching_levels if match.cross_attention is not None
        })
        self.last_local_level = max(map(int, self.cross_attention), default=None)

        self.pixel_correlation = (
            PixelCorrelation(model_config.pixel_correlation)
            if model_config.pixel_correlation.enabled else None
        )
        # A model constructed on the meta device has shapes only. The tuner
        # can count its parameters without allocating weights or selecting a GPU.
        if pt_data is not None or self.device.type != "meta":
            self.to(config.runtime.resolve_device())

        if pt_data is not None:
            self.load_state_dict(self._get_model_state_dict(pt_data))

    def get_model_size(self):
        return sum(
            parameter.numel()
            for parameter in self.parameters()
        )

    @property
    def device(self) -> torch.device:
        return next(self.parameters()).device

    def clear_inference_cache(self) -> None:
        """Release cached encoder outputs, including any tensors on the GPU."""
        self._drawing_cache = inference.FeatureCache(capacity=1)
        self._hatch_cache = inference.FeatureCache(capacity=16)

    def train(self, mode: bool = True):
        if mode:
            self.clear_inference_cache()
        return super().train(mode)

    def _apply(self, fn, *args, **kwargs):
        # Module.to(), dtype changes and device moves also discard old features.
        self.clear_inference_cache()
        return super()._apply(fn, *args, **kwargs)

    def _load_from_state_dict(self, *args, **kwargs):
        self.clear_inference_cache()
        return super()._load_from_state_dict(*args, **kwargs)

    def _validate_inputs(
        self,
        drawing: torch.Tensor,
        mask: torch.Tensor,
        hatch: torch.Tensor,
    ) -> None:
        expected_channels = {"drawing": 3, "mask": 1, "hatch": 3}

        for name, tensor in (("drawing", drawing), ("mask", mask), ("hatch", hatch)):
            if tensor.ndim != 4:
                raise ValueError(
                    f"{name} must have shape [batch, channels, height, width], "
                    f"got {tuple(tensor.shape)}"
                )
            if tensor.shape[1] != expected_channels[name]:
                raise ValueError(
                    f"{name} must have {expected_channels[name]} channels, "
                    f"got {tensor.shape[1]}"
                )

        if drawing.shape[0] != mask.shape[0] or drawing.shape[0] != hatch.shape[0]:
            raise ValueError(
                "drawing, mask and hatch must have the same batch size, got "
                f"{drawing.shape[0]}, {mask.shape[0]} and {hatch.shape[0]}"
            )

        if drawing.shape[-2:] != mask.shape[-2:]:
            raise ValueError(
                "drawing and mask must have the same spatial size, got "
                f"{tuple(drawing.shape[-2:])} and {tuple(mask.shape[-2:])}"
            )

    def _image_to_tensor(self, image: Image.Image, mode: str) -> torch.Tensor:
        return inference.image_to_tensor(self, image, mode)

    def _encode_hatch(self, hatch: torch.Tensor):
        native_size = tuple(hatch.shape[-2:])
        sizes = {
            tuple(max(1, round(side * scale)) for side in native_size)
            for scale in self.config.model.cross_attention.hatch_scales
        } if self.cross_attention else set()
        vectors = [None] * len(self.config.model.levels)
        tokens = {key: [] for key in self.cross_attention}
        # Native features serve FiLM and global matching, even when 1x is omitted.
        for size in [native_size, *sorted(sizes - {native_size})]:
            scaled = hatch
            if size != native_size:
                # Antialiased resize also supports callers passing half-precision inputs.
                source = hatch.float() if hatch.dtype in (torch.float16, torch.bfloat16) else hatch
                scaled = F.interpolate(source, size=size, mode="bilinear", align_corners=False,
                                       antialias=True).to(hatch.dtype)
            last_level = None if size == native_size else self.last_local_level
            for level, feature in enumerate(self.hatch_encoder(scaled, last_level=last_level)):
                key = str(level)
                if size == native_size and key in self.hatch_projections:
                    pooled = F.adaptive_avg_pool2d(feature, self.config.model.levels[level].hatch.pool_size)
                    vectors[level] = self.hatch_projections[key](pooled.flatten(1))
                if size in sizes and key in self.cross_attention:
                    tokens[key].append(self.cross_attention[key].encode_hatch(feature))
        return vectors, tokens

    def _encode_drawing(self, drawing: torch.Tensor, mask: torch.Tensor):
        drawing_features = self.drawing_encoder(drawing, mask)
        drawing_vectors = [None] * len(drawing_features)
        for level, features in enumerate(drawing_features):
            key = str(level)
            if key not in self.drawing_projections:
                continue

            drawing_vectors[level] = self.drawing_projections[key](features)

        return drawing_features, drawing_vectors

    def convert_images_to_tensors(self, drawing: Image.Image, mask: Image.Image, hatch: Image.Image):
        return inference.convert_images_to_tensors(self, drawing, mask, hatch)

    def forward(
        self, drawing: torch.Tensor, mask: torch.Tensor, hatch: torch.Tensor, *,
        compute_pixel_correlation: bool | None = None, _feature_keys=None,
    ):
        self._validate_inputs(drawing, mask, hatch)

        if compute_pixel_correlation is None:
            compute_pixel_correlation = self.config.model.pixel_correlation.compute_maps
        elif not isinstance(compute_pixel_correlation, bool):
            raise ValueError("compute_pixel_correlation must be a bool or None")
        if self.pixel_correlation is not None and compute_pixel_correlation and drawing.shape[0] != 1:
            raise ValueError("Pixel correlation requires batch_size=1; use gradient accumulation")

        device = self.device
        self.config.runtime.apply_cudnn_sdp(device)
        drawing = drawing.to(device, non_blocking=True)
        mask = mask.to(device, non_blocking=True)
        hatch = hatch.to(device, non_blocking=True)

        if _feature_keys is None:
            drawing_features, drawing_vectors = self._encode_drawing(drawing, mask)
            hatch_vectors, hatch_tokens = self._encode_hatch(hatch)
        else:
            if self.training or not torch.is_inference_mode_enabled():
                raise RuntimeError("Feature keys require inference mode and model.eval()")
            drawing_key, hatch_key = _feature_keys
            drawing_features, drawing_vectors = self._drawing_cache.get_or_compute(
                drawing_key, self._encode_drawing, drawing, mask)
            hatch_vectors, hatch_tokens = self._hatch_cache.get_or_compute(
                hatch_key, self._encode_hatch, hatch)

        matching_map = self.output_comparison(
            drawing_vectors,
            hatch_vectors,
        )
        for key, branch in self.cross_attention.items():
            level = int(key)
            matching_map[level] = matching_map[level] + branch(drawing_vectors[level], hatch_tokens[key])

        logits = self.heatmap_decoder(
            matching_map,
            drawing_features,
            hatch_vectors
        )

        if self.pixel_correlation is not None:
            logits = logits + self.pixel_correlation(drawing, hatch, logits, compute_maps=compute_pixel_correlation)
        return logits

    def infer(
        self,
        drawing: Image.Image | Path,
        mask: Image.Image | Path,
        hatch: Image.Image | Path,
        debug_path: Path | None = None,
        confidence: float | None = None,
        *,
        imgsz: int | tuple[int, int] | None = None,
        rect: bool = True,
        precision: inference.InferencePrecision | None = None,
        drawing_key: Hashable | None = None,
        hatch_key: Hashable | None = None,
        compute_pixel_correlation: bool | None = None,
    ) -> torch.Tensor:
        """Fit the inputs to imgsz and return probabilities at the original drawing size.

        A pair specifies (height, width). With rect=False the drawing and search
        mask are centered on that canvas. With imgsz=None all inputs keep their size.
        precision selects fp32, fp16 or bf16 for the forward pass. Omitting it
        preserves the caller's autocast settings. Explicit modes return FP32 probabilities.
        drawing_key identifies the drawing and search mask together. hatch_key identifies
        the legend. Each optional key enables feature reuse for its branch.
        compute_pixel_correlation overrides compute_maps for this call. False keeps
        the trained correction head active with zero maps. A disabled head stays disabled.
        """
        return inference.infer(self, drawing, mask, hatch, debug_path, confidence,
                               imgsz=imgsz, rect=rect, precision=precision,
                               drawing_key=drawing_key, hatch_key=hatch_key,
                               compute_pixel_correlation=compute_pixel_correlation)

    @staticmethod
    def _save_inference_debug(
        drawing: torch.Tensor,
        mask: torch.Tensor,
        heatmap: torch.Tensor,
        debug_path: Path,
        drawing_name: str,
        confidence: float,
    ) -> None:
        inference.save_inference_debug(
            drawing, mask, heatmap, debug_path, drawing_name, confidence
        )

    def get_target_image_tensor(self, target: Image.Image):
        target_tensor = self._image_to_tensor(target, "L")
        target_tensor = (target_tensor > 0.5).float()
        return target_tensor

    def get_example_loss(self, drawing: torch.Tensor, mask: torch.Tensor, hatch: torch.Tensor, target_tensor: torch.Tensor):
        logits = self(drawing, mask, hatch)
        return self._get_loss(logits, target_tensor, mask)

    def _get_loss(
        self,
        logits: torch.Tensor,
        target_tensor: torch.Tensor,
        mask: torch.Tensor,
    ):
        return losses.get_loss(logits, target_tensor, mask, self._get_dice)

    def _get_dice(self, logits: torch.Tensor, target_tensor: torch.Tensor, mask: torch.Tensor):
        return losses.get_dice(logits, target_tensor, mask)

    def save_checkpoint(
        self,
        optimizer,
        scheduler,
        epoch: int,
        best_metric: float | None,
        patience_counter: int,
        path: Path = Path("runs/checkpoint.pt"),
        *,
        consecutive_skipped_updates: int = 0,
        epoch_progress: dict | None = None,
    ):
        checkpoint.save_checkpoint(
            self, optimizer, scheduler, epoch, best_metric, patience_counter, path,
            consecutive_skipped_updates=consecutive_skipped_updates, epoch_progress=epoch_progress,
        )

    def load_checkpoint(self, optimizer, scheduler, path: Path) -> tuple[int, float | None, int]:
        return checkpoint.load_checkpoint(self, optimizer, scheduler, path)

    def save_weights(self, path: Path):
        checkpoint.save_weights(self, path)

    def load_model(self, path: Path):
        checkpoint.load_model(self, path)

    @staticmethod
    def _get_model_state_dict(pt_data: object) -> dict[str, torch.Tensor]:
        return checkpoint.model_state_dict(pt_data)

    def clip_grad_norm(self):
        gradient_norm = torch.nn.utils.clip_grad_norm_(
            self.parameters(),
            max_norm=self.config.training.max_grad_norm
        )

        return gradient_norm
