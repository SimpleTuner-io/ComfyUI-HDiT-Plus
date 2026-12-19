"""Shifted-window local attention in [batch, heads, pixels, channels] layout."""

from functools import lru_cache

import torch
from cute_attention.neighborhood import na2d
from torch.nn.attention.flex_attention import create_block_mask, flex_attention


def neighborhood(q, k, v, grid, window):
    dtype = v.dtype if v.dtype in (torch.float16, torch.bfloat16) else torch.bfloat16
    if q.device.type == "cuda" and torch.version.cuda:
        spatial = (x.transpose(1, 2).unflatten(1, grid).to(dtype) for x in (q, k, v))
        return na2d(*spatial, kernel_size=window).flatten(1, 2).transpose(1, 2).to(v.dtype)
    return flex_neighborhood(q.to(dtype), k.to(dtype), v.to(dtype), grid, window).to(v.dtype)


@lru_cache(maxsize=16)
def _strip_mask(rows, key_rows, offset, width, window, device):
    def inside(b, h, q, k):
        # Shift the entire window inward at edges, including the corners.
        top = (q // width + offset - window // 2).clamp(0, key_rows - window)
        left = (q % width - window // 2).clamp(0, width - window)
        y, x = k // width, k % width
        return (y >= top) & (y < top + window) & (x >= left) & (x < left + window)

    return create_block_mask(inside, None, None, rows * width, key_rows * width, device=device)


@lru_cache(maxsize=1)
def _compiled_flex():
    return torch.compile(flex_attention, dynamic=False)


def flex_neighborhood(q, k, v, grid, window):
    height, width = grid
    # Eager FlexAttention materializes scores. Bound the working set on CPU and
    # Metal by giving each strip just the key rows its windows can touch.
    attend = _compiled_flex() if q.device.type == "cuda" else flex_attention
    rows = max(1, 1024 // width)
    parts = []
    for start in range(0, height, rows):
        end = min(height, start + rows)
        first = max(0, min(start - window // 2, height - window))
        last = min(height, max(window, end - 1 - window // 2 + window))
        mask = _strip_mask(end - start, last - first, start - first, width, window, q.device)
        keys = slice(first * width, last * width)
        parts.append(
            attend(q[:, :, start * width : end * width], k[:, :, keys], v[:, :, keys], block_mask=mask)
        )
    return torch.cat(parts, dim=2)
