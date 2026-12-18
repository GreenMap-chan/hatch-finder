"""Pixel template correlation used as a residual correction to decoder logits."""
import torch
from torch import nn
from torch.nn import functional as F

from .config import PixelCorrelationSettings


def _rectangular_max_pool2d(value: torch.Tensor, kernel_size: tuple[int, int]):
    """Exact rectangular max filter using two cheaper one-dimensional passes."""
    height, width = kernel_size
    horizontal = F.max_pool2d(value, (1, width), stride=1)
    return F.max_pool2d(horizontal, (height, 1), stride=1)


def _summed_area_table(values: torch.Tensor, dtype: torch.dtype) -> torch.Tensor:
    sums = values.cumsum(dim=-1, dtype=dtype).cumsum(dim=-2, dtype=dtype)
    return F.pad(sums, (1, 0, 1, 0))


def _drawing_moment_table(gray: torch.Tensor) -> torch.Tensor:
    # White padding contributes zero to both sums. FP64 preserves small variations
    # when subtracting large cumulative sums on a nearly uniform drawing.
    relative_to_white = gray.double() - 1.0
    moments = torch.cat((relative_to_white, relative_to_white.square()), dim=1)
    return _summed_area_table(moments, torch.float64)


def _window_mean_and_energy(table: torch.Tensor, kernel_size: tuple[int, int],
                            padding: tuple[int, int, int, int]) -> tuple[torch.Tensor, torch.Tensor]:
    """Return mean relative to white and sum of squared deviations for each window."""
    height, width = kernel_size
    # Replicating the integral image clamps each corner lookup to the real drawing.
    corners = F.pad(table, padding, mode="replicate")
    bottom = corners[..., height:, width:] - corners[..., height:, :-width]
    top = corners[..., :-height, width:] - corners[..., :-height, :-width]
    total, squares = (bottom - top).chunk(2, dim=1)
    mean = total / (height * width)
    return mean, squares - total * mean


def _drawing_change_table(gray: torch.Tensor) -> torch.Tensor:
    """Integral image counting 2x2 cells that contain a change in grayscale."""
    # Repeat the edge pixels so the artificial white NCC padding cannot add texture.
    pixels = F.pad(gray, (1, 1, 1, 1), mode="replicate")
    corner = pixels[..., :-1, :-1]
    changed = (
        (corner != pixels[..., :-1, 1:])
        | (corner != pixels[..., 1:, :-1])
        | (corner != pixels[..., 1:, 1:])
    )
    return _summed_area_table(changed, torch.int32)


def _flat_drawing_windows(table: torch.Tensor, kernel_size: tuple[int, int],
                          padding: tuple[int, int, int, int]) -> torch.Tensor:
    """A window at least 2x2 is flat exactly when all its internal cells are flat."""
    # Clamp the lookup to the drawing edges and offset past the one-pixel border.
    counts = F.pad(table, padding, mode="replicate")[..., 1:-1, 1:-1]
    cell_rows, cell_cols = kernel_size[0] - 1, kernel_size[1] - 1
    bottom = counts[..., cell_rows:, cell_cols:] - counts[..., cell_rows:, :-cell_cols]
    top = counts[..., :-cell_rows, cell_cols:] - counts[..., :-cell_rows, :-cell_cols]
    return bottom == top


class PixelCorrelation(nn.Module):
    def __init__(self, settings: PixelCorrelationSettings):
        super().__init__()
        self.downsample = settings.downsample
        self.settings = settings
        self.head = nn.Sequential(
            nn.Conv2d(3, settings.hidden_channels, 3, padding=1),
            nn.GELU(),
            nn.Conv2d(settings.hidden_channels, 1, 1),
        )
        nn.init.zeros_(self.head[-1].weight)
        nn.init.zeros_(self.head[-1].bias)

    def correlation_maps(self, drawing, hatch):
        if drawing.shape[0] != 1 or hatch.shape[0] != 1:
            raise ValueError("Pixel correlation requires batch_size=1; use gradient accumulation")
        if min(drawing.shape[-2:]) < self.downsample:
            raise ValueError("Drawing dimensions must be at least pixel_correlation.downsample")
        # Use FP32 for the convolution and FP64 for the drawing's window statistics.
        with torch.autocast(device_type=drawing.device.type, enabled=False):
            gray = F.avg_pool2d(drawing.float().mean(1, keepdim=True), self.downsample)
            change_table = _drawing_change_table(gray)
            moment_table = _drawing_moment_table(gray)
            hatch_rgb = hatch.float()
            # Subtract each channel's reference before averaging so a spatially
            # constant color gives exact zeros even in differently sized pooling bins.
            anchor = hatch_rgb[..., :1, :1]
            hatch_gray = (hatch_rgb - anchor).mean(1, keepdim=True)
            template = F.adaptive_avg_pool2d(
                hatch_gray,
                tuple(max(2, size // self.downsample) for size in hatch.shape[-2:]),
            )
            template_variance, template_mean = torch.var_mean(template, unbiased=False)
            # Center the drawing near matching pixels before accumulating the FP32 dot product.
            reference = anchor.mean() + template_mean
            # A flat template (including one flattened by pooling) has no NCC signal.
            template = torch.where(template_variance == 0, 0.0, template - template_mean)
            template_energy = template_variance * template.numel()
            kernel_sum = template.sum(dtype=torch.float64)
            scores, regions = [], []
            window_stats = {}
            for rotation in range(4):
                kernel = torch.rot90(template, rotation, (-2, -1))
                height, width = kernel.shape[-2:]
                # Rotations with the same window size share the drawing's local statistics.
                window_size = (height, width)
                if window_size not in window_stats:
                    padding = ((width-1)//2, width//2, (height-1)//2, height//2)
                    padded = F.pad(gray, padding, value=1.0) - reference
                    mean, energy = _window_mean_and_energy(moment_table, window_size, padding)
                    energy = energy.clamp_min(1e-7 * height * width)
                    denominator = (energy * template_energy).clamp_min(1e-10).sqrt().to(gray.dtype)
                    # The FP32 centered kernel can have a small residual sum. Remove
                    # its response to the window's mean to keep the numerator centered.
                    mean_response = ((mean + (1.0 - reference.double())) * kernel_sum).to(gray.dtype)
                    flat = _flat_drawing_windows(change_table, window_size, padding)
                    window_stats[window_size] = padded, denominator, mean_response, flat
                padded, denominator, mean_response, flat = window_stats[window_size]
                numerator = F.conv2d(padded, kernel) - mean_response
                score = (numerator / denominator).clamp(-1, 1).masked_fill(flat, 0)
                scores.append(score)
                # Inverse asymmetric padding preserves the crop extent for even sizes.
                padded_score = F.pad(score, (width//2, (width-1)//2, height//2, (height-1)//2), value=-1.0)
                regions.append(_rectangular_max_pool2d(padded_score, (height, width)))
            return torch.stack(scores).amax(0), torch.stack(regions).amax(0)

    def forward(self, drawing, hatch, logits, *, compute_maps: bool | None = None):
        if compute_maps is None:
            compute_maps = self.settings.compute_maps
        if compute_maps:
            centers, regions = self.correlation_maps(drawing, hatch)
        else:
            # Keep the trained three-channel head and the same grid as avg_pool2d.
            height, width = (max(1, n // self.downsample) for n in drawing.shape[-2:])
            centers = regions = logits.new_zeros((logits.shape[0], 1, height, width))
        base = F.interpolate(logits, size=centers.shape[-2:], mode="bilinear", align_corners=False)
        inputs = torch.cat((centers.to(logits.dtype), regions.to(logits.dtype), base), dim=1)
        correction = self.head(inputs)
        return F.interpolate(correction, size=logits.shape[-2:], mode="bilinear", align_corners=False)
