"""Inference port of SimpleTuner's HDiT+ RGB hourglass and whole-model router."""

import math
from dataclasses import dataclass, fields, replace

import comfy_kitchen
import torch
import torch.nn.functional as F
from comfy.ldm.modules.diffusionmodules.util import timestep_embedding
from torch import nn

from .attention import neighborhood

HEAD_DIM = 64
SIGLIP_WIDTH = 1152
UMT5_WIDTH = 768


def _patchify(image, patch):
    batch, channels, height, width = image.shape
    return (
        image.reshape(batch, channels, height // patch, patch, width // patch, patch)
        .permute(0, 2, 4, 3, 5, 1)
        .reshape(batch, (height // patch) * (width // patch), patch * patch * channels)
    )


def _unpatchify(tokens, height, width, patch):
    batch, _, features = tokens.shape
    return (
        tokens.reshape(batch, height, width, patch, patch, features // (patch * patch))
        .permute(0, 5, 1, 3, 2, 4)
        .reshape(batch, features // (patch * patch), height * patch, width * patch)
    )


def _rotary(height, width, device):
    row, col = torch.meshgrid(
        torch.arange(height, device=device), torch.arange(width, device=device), indexing="ij"
    )
    positions = torch.stack((row.flatten(), col.flatten()), dim=-1)
    frequencies = 10000 ** (
        -torch.arange(0, HEAD_DIM // 2, 2, device=device, dtype=torch.float32) / (HEAD_DIM // 2)
    )
    phase = (positions[..., None] * frequencies).flatten(-2)
    cos, sin = phase.cos(), phase.sin()
    return torch.stack((cos, -sin, sin, cos), dim=-1).reshape(1, 1, height * width, -1, 2, 2)


class HDiTPlusAttention(nn.Module):
    def __init__(self, width, context_width=None):
        super().__init__()
        self.to_q = nn.Linear(width, width, bias=False)
        self.to_k = nn.Linear(context_width or width, width, bias=False)
        self.to_v = nn.Linear(context_width or width, width, bias=False)
        self.to_out = nn.Linear(width, width, bias=False)
        self.q_norm = nn.RMSNorm(HEAD_DIM)
        self.k_norm = nn.RMSNorm(HEAD_DIM)

    def _heads(self, value):
        return value.unflatten(-1, (-1, HEAD_DIM)).transpose(1, 2)

    def forward(
        self,
        hidden,
        context,
        *,
        value_context=None,
        rotary=None,
        mask=None,
        grid=None,
        window=None,
        exclusive=False,
    ):
        v = self._heads(self.to_v(context if value_context is None else value_context))
        q = self.q_norm(self._heads(self.to_q(hidden))).to(v.dtype)
        k = self.k_norm(self._heads(self.to_k(context))).to(v.dtype)
        if rotary is not None:
            q, k = comfy_kitchen.apply_rope(q, k, rotary)
        if window is not None:
            output = neighborhood(q, k, v, grid, window)
        else:
            output = F.scaled_dot_product_attention(q, k, v, attn_mask=mask, scale=HEAD_DIM**-0.5)
        if exclusive:
            direction = F.normalize(v.float(), dim=-1, eps=1e-6)
            projected = output.float() - (output.float() * direction).sum(dim=-1, keepdim=True) * direction
            output = projected.to(output.dtype)
        return self.to_out(output.transpose(1, 2).flatten(2))


class DepthResidualMixer(nn.Module):
    """GRN-v3 corrections to the unit-weight residual sum for image Q, K and V."""

    def __init__(self, width, history_size):
        super().__init__()
        self.feature_offsets = nn.Parameter(torch.zeros(history_size, 3, width))
        self.token_weights = nn.Parameter(torch.zeros(3, width))

    def forward(self, history):
        corrections = 0
        for index, residual in enumerate(history):
            scores = F.linear(residual, self.token_weights.to(residual))
            gates = scores.relu()
            weights = self.feature_offsets[index].to(residual) + gates.unsqueeze(-1)
            corrections = corrections + residual.unsqueeze(-2) * weights
        return corrections.unbind(-2)


class HDiTPlusBlock(nn.Module):
    def __init__(self, width, time_width, *, window=None, text_width=None, history_size=0):
        super().__init__()
        self.depth_mixer = DepthResidualMixer(width, history_size) if history_size else None
        self.window = window
        self.attention_norm = nn.RMSNorm(width)
        self.attention_modulation = nn.Linear(time_width, width, bias=False)
        self.attention = HDiTPlusAttention(width)
        self.text_norm = nn.RMSNorm(width) if text_width is not None else None
        self.text_attention = HDiTPlusAttention(width, text_width) if text_width is not None else None
        self.mlp_norm = nn.RMSNorm(width)
        self.mlp_modulation = nn.Linear(time_width, width, bias=False)
        self.mlp_in = nn.Linear(width, 6 * width, bias=False)
        self.mlp_out = nn.Linear(3 * width, width, bias=False)

    def forward(self, hidden, time, rotary, grid, context=None, mask=None, history=(), exclusive=False):
        scale = 1 + self.attention_modulation(time)[:, None]
        if self.depth_mixer is None:
            query = key = value = self.attention_norm(hidden) * scale
            query_offset = 0
        else:
            query_offset, key_offset, value_offset = self.depth_mixer(history)
            query = self.attention_norm(hidden + query_offset) * scale
            key = self.attention_norm(hidden + key_offset) * scale
            value = self.attention_norm(hidden + value_offset) * scale
        hidden = hidden + self.attention(
            query, key, value_context=value, rotary=rotary, grid=grid, window=self.window, exclusive=exclusive
        )
        if self.text_attention is not None:
            hidden = hidden + self.text_attention(self.text_norm(hidden + query_offset), context, mask=mask)
        normalized = self.mlp_norm(hidden + query_offset) * (1 + self.mlp_modulation(time)[:, None])
        signal, gate = self.mlp_in(normalized).chunk(2, dim=-1)
        return hidden + self.mlp_out(signal * F.gelu(gate, approximate="tanh"))


class HDiTPlusRouter(nn.Module):
    def __init__(self, boundaries, text_widths):
        super().__init__()
        if not boundaries or not all(
            0 < a < b <= 1 for a, b in zip(boundaries, [*boundaries[1:], 1], strict=True)
        ):
            raise ValueError("Expert sigma boundaries must be strictly increasing inside (0, 1).")
        self.boundaries = tuple(boundaries)
        self.edge_logits = nn.Parameter(torch.tensor([math.log(x / (1 - x)) for x in boundaries]))
        self.features = nn.Linear(1 + sum(text_widths), 64)
        self.scores = nn.Linear(64, len(boundaries) + 1, bias=False)
        nn.init.zeros_(self.scores.weight)
        self.text_widths = text_widths

    def fixed_ids(self, sigma):
        sigma = sigma.reshape(-1).float().contiguous()
        return torch.bucketize(sigma, sigma.new_tensor(self.boundaries))

    def forward(self, sigma, siglip, siglip_mask, umt5, umt5_mask):
        sigma = sigma.reshape(-1).float()
        log_odds = torch.logit(sigma, eps=1e-6)[:, None]
        features = [log_odds]
        for values, mask, width in zip(
            (siglip, umt5), (siglip_mask, umt5_mask), self.text_widths, strict=True
        ):
            if values is None:
                features.append(sigma.new_zeros(len(sigma), width))
            else:
                valid = mask.bool().unsqueeze(-1)
                pooled = values.float().masked_fill(~valid, 0).sum(1) / valid.sum(1).clamp_min(1)
                features.append(F.normalize(pooled, dim=-1) * math.sqrt(width))
        # Each adjacent pair of lines crosses exactly at its initial handoff.
        prior = F.pad((log_odds - self.edge_logits.float()).cumsum(-1), (1, 0))
        residual = self.scores(F.silu(self.features(torch.cat(features, dim=-1).to(self.features.weight))))
        logits = prior + residual.float()
        band = self.fixed_ids(sigma)
        distance = torch.arange(logits.shape[-1], device=sigma.device) - band[:, None]
        return logits.masked_fill(distance.abs() > 1, -torch.inf)


@dataclass(frozen=True)
class Config:
    width_multiplier: int = 2
    patch_size: int = 4
    local_depth: int = 2
    coarse_depth: int = 8
    text_attention_interval: int | None = None
    window_size: int = 5
    base_widths: tuple[int, int, int] = (64, 256, 192)
    reference_conditioning: bool = False
    deep_cross_attention: bool = False
    coarse_loops: int = 1
    expert_sigma_boundaries: tuple[float, ...] | None = None
    expert_routing: str = "learned"

    @classmethod
    def from_dict(cls, data):
        if data.get("_class_name", "HDiTPlusTransformer2DModel") != "HDiTPlusTransformer2DModel":
            raise ValueError("Expected an HDiTPlusTransformer2DModel config.")
        return cls(**{f.name: data[f.name] for f in fields(cls) if f.name in data})

    def __post_init__(self):
        if (
            min(
                self.width_multiplier,
                self.patch_size,
                self.local_depth,
                self.coarse_depth,
                self.window_size,
                self.coarse_loops,
                *self.base_widths,
            )
            < 1
        ):
            raise ValueError("HDiT+ sizes and loop counts must be positive.")
        if (
            self.text_attention_interval is not None
            and not 1 <= self.text_attention_interval <= self.coarse_depth
        ):
            raise ValueError("Invalid HDiT+ text attention interval.")
        if any(x * self.width_multiplier % HEAD_DIM for x in self.base_widths[:2]):
            raise ValueError("Attention widths must be multiples of 64.")
        if self.expert_routing not in ("fixed", "learned") or (
            self.expert_routing == "fixed" and not self.expert_sigma_boundaries
        ):
            raise ValueError("Expected learned routing or fixed routing with sigma boundaries.")


class TimeEmbedding(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.linear_1 = nn.Linear(192, width)
        self.linear_2 = nn.Linear(width, width)

    def forward(self, sigma):
        value = timestep_embedding(sigma.reshape(-1).float() * 1000, 192)
        return self.linear_2(F.silu(self.linear_1(value.to(self.linear_1.weight))))


class HDiTPlus(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = config
        boundaries = config.expert_sigma_boundaries
        if boundaries is not None:
            self.router = HDiTPlusRouter(boundaries, (SIGLIP_WIDTH, UMT5_WIDTH))
            single = replace(config, expert_sigma_boundaries=None, expert_routing="learned")
            self.experts = nn.ModuleList(HDiTPlus(single) for _ in range(len(boundaries) + 1))
            return

        local_width, width, time_width = (n * config.width_multiplier for n in config.base_widths)
        self.local_width = local_width
        rgb_width = 3 * config.patch_size**2
        self.patch_in = nn.Linear(rgb_width, local_width, bias=False)
        self.time_embed = TimeEmbedding(time_width)
        interval = config.text_attention_interval

        def stage(depth, local):
            blocks = nn.ModuleList()
            for index in range(depth):
                text = interval is None or (not local and (index + 1) % interval == 0)
                blocks.append(
                    HDiTPlusBlock(
                        local_width if local else width,
                        time_width,
                        window=config.window_size if local else None,
                        text_width=width if text else None,
                        history_size=min(index + 1, 4) if config.deep_cross_attention else 0,
                    )
                )
            return blocks

        self.encoder = stage(config.local_depth, True)
        self.merge = nn.Linear(4 * local_width, width, bias=False)
        self.siglip_proj = nn.Linear(SIGLIP_WIDTH, width, bias=False)
        self.umt5_proj = nn.Linear(UMT5_WIDTH, width, bias=False)
        self.null_text = nn.Parameter(torch.zeros(width))
        self.coarse = stage(config.coarse_depth, False)
        self.split = nn.Linear(width, 4 * local_width, bias=False)
        self.skip = nn.Parameter(torch.zeros(()))
        self.decoder = stage(config.local_depth, True)
        self.norm_out = nn.RMSNorm(local_width)
        self.rgb_out = nn.Linear(local_width, rgb_width, bias=False)
        self.reference_patch_in = (
            nn.Linear(rgb_width, local_width, bias=False) if config.reference_conditioning else None
        )

    def route(self, sigma, conditioning):
        if self.config.expert_sigma_boundaries is None:
            return None
        if self.config.expert_routing == "fixed":
            return self.router.fixed_ids(sigma)
        return self.router(sigma, *conditioning).argmax(-1)

    def _routed(self, image, sigma, conditioning, reference, loops, intermediate, ids):
        if ids is None:
            ids = self.route(sigma, conditioning)
        indices = ids.unique().tolist()
        if len(indices) == 1:
            return self.experts[indices[0]](
                image,
                sigma,
                *conditioning,
                reference=reference,
                coarse_loops=loops,
                return_loop_predictions=intermediate,
            )
        outputs = []
        groups = []
        for index in indices:
            rows = torch.where(ids == index)[0]
            groups.append(rows)
            result = self.experts[index](
                image[rows],
                sigma[rows],
                *(x[rows] if x is not None else None for x in conditioning),
                reference=reference[rows] if reference is not None else None,
                coarse_loops=loops,
                return_loop_predictions=intermediate,
            )
            outputs.append(result if intermediate else (result,))
        order = torch.cat(groups).argsort()
        exits = tuple(torch.cat(parts)[order] for parts in zip(*outputs, strict=True))
        return exits if intermediate else exits[-1]

    def _context(self, hidden, siglip, siglip_mask, umt5, umt5_mask):
        streams, masks = [], []
        for embeddings, mask, projection in (
            (siglip, siglip_mask, self.siglip_proj),
            (umt5, umt5_mask, self.umt5_proj),
        ):
            if (embeddings is None) != (mask is None):
                raise ValueError("Each HDiT+ text stream requires both embeddings and an attention mask.")
            if embeddings is not None:
                projected = projection(embeddings.to(hidden))
                masks.append(mask.to(device=hidden.device, dtype=torch.bool))
                streams.append(projected.masked_fill(~masks[-1][..., None], 0))
        if not streams:
            return self.null_text.to(hidden).expand(hidden.shape[0], 1, -1), None
        context = torch.cat(streams, dim=1)
        mask = torch.cat(masks, dim=1)
        empty = ~mask.any(dim=1, keepdim=True)
        first = torch.where(empty[..., None], self.null_text.to(hidden), context[:, :1])
        context = torch.cat((first, context[:, 1:]), dim=1)
        mask = torch.cat((mask[:, :1] | empty, mask[:, 1:]), dim=1)
        return context, mask[:, None, None, :]

    def _stage(self, blocks, hidden, time, rotary, grid, context, mask, exclusive=False):
        history = (hidden,) if self.config.deep_cross_attention else ()
        for index, block in enumerate(blocks):
            previous = hidden
            hidden = block(hidden, time, rotary, grid, context, mask, history, exclusive)
            if history and index + 1 < len(blocks):
                # Keep the stage input, the sum of older updates, and the last two updates.
                if len(history) == 4:
                    history = (history[0], history[1] + history[2], history[3])
                history = (*history, hidden - previous)
        return hidden

    def forward(
        self,
        image,
        sigma,
        siglip=None,
        siglip_mask=None,
        umt5=None,
        umt5_mask=None,
        *,
        reference=None,
        coarse_loops=None,
        return_loop_predictions=False,
        expert_ids=None,
    ):
        loops = self.config.coarse_loops if coarse_loops is None else coarse_loops
        if type(loops) is not int or loops < 1:
            raise ValueError("HDiT+ coarse_loops must be a positive integer.")
        if self.config.expert_sigma_boundaries is not None:
            return self._routed(
                image,
                sigma,
                (siglip, siglip_mask, umt5, umt5_mask),
                reference,
                loops,
                return_loop_predictions,
                expert_ids,
            )
        patch = self.config.patch_size
        height, width = image.shape[-2:]
        if height % (2 * patch) or width % (2 * patch):
            raise ValueError(f"HDiT+ image dimensions must be divisible by {2 * patch}.")
        height, width = height // patch, width // patch
        if min(height, width) < self.config.window_size:
            raise ValueError("HDiT+ image is too small for its local attention window.")
        hidden = self.patch_in(_patchify(image, patch))
        if reference is not None:
            if self.reference_patch_in is None:
                raise ValueError("This HDiT+ checkpoint has no reference-image projection.")
            if reference.shape != image.shape:
                raise ValueError("HDiT+ requires one aligned RGB reference per target.")
            hidden = hidden + self.reference_patch_in(_patchify(reference.to(image), patch))
        time = self.time_embed(sigma)
        fine_grid = (height, width)
        fine_rotary = _rotary(*fine_grid, image.device)
        context, mask = self._context(hidden, siglip, siglip_mask, umt5, umt5_mask)
        hidden = self._stage(self.encoder, hidden, time, fine_rotary, fine_grid, context, mask)
        skip = hidden

        hidden = self.merge(
            _patchify(hidden.transpose(1, 2).reshape(image.shape[0], self.local_width, height, width), 2)
        )
        coarse_grid = (height // 2, width // 2)
        coarse_rotary = _rotary(*coarse_grid, image.device)
        predictions = []
        exclusive = self.config.coarse_loops > 1 or loops > 1
        for iteration in range(loops):
            final = iteration == loops - 1
            hidden = self._stage(
                self.coarse,
                hidden,
                time,
                coarse_rotary,
                coarse_grid,
                context,
                mask,
                exclusive=exclusive,
            )
            if final or return_loop_predictions:
                fine = _unpatchify(self.split(hidden), *coarse_grid, 2).flatten(2).transpose(1, 2)
                fine = torch.lerp(fine, skip, self.skip.sigmoid().to(fine.dtype))
                fine = self._stage(self.decoder, fine, time, fine_rotary, fine_grid, context, mask)
                # MuReadout divides its input by the width multiplier before the linear layer.
                rgb = self.rgb_out(self.norm_out(fine) / self.config.width_multiplier)
                predictions.append(_unpatchify(rgb, height, width, patch))
        return tuple(predictions) if return_loop_predictions else predictions[-1]
