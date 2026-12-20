"""Shifted FlowMatch Euler sampling with RGB clean-image predictions."""

import itertools

import numpy as np
import torch
from comfy import model_management as mm
from comfy.cli_args import LatentPreviewMethod, args
from comfy.utils import ProgressBar, common_upscale
from PIL import Image


def schedule(steps, shift):
    # FlowMatchEulerDiscreteScheduler interpolates to the shifted training minimum,
    # applies the shift to the inference grid, then appends a clean endpoint.
    minimum = np.float32(shift) * np.float32(0.001) / (1 + np.float32(shift - 1) * np.float32(0.001))
    grid = np.linspace(1.0, float(minimum), steps)
    sigmas = shift * grid / (1 + (shift - 1) * grid)
    return [*sigmas.astype(np.float32).tolist(), 0.0]


def prepare_reference(reference, batch, height, width):
    if reference is None:
        return None
    if reference.ndim != 4 or reference.shape[-1] < 3 or len(reference) not in (1, batch):
        raise ValueError("Supply one RGB reference or one per output image.")
    rgb = reference[..., :3].movedim(-1, 1)
    if rgb.shape[-2:] != (height, width):
        rgb = common_upscale(rgb, width, height, "lanczos", "disabled")
    return (rgb * 2 - 1).expand(batch, -1, -1, -1)


def conditioning(streams, batch, device):
    if streams is None:
        return (None,) * 4
    return tuple(t.to(device).expand(batch, -1, *t.shape[2:]) if t is not None else None for t in streams)


def preview_image(clean):
    # First image of the batch: [-1, 1] CHW -> uint8 HWC PIL.
    rgb = ((clean[0].float().clamp(-1, 1) + 1) * 127.5).round().byte()
    return Image.fromarray(rgb.movedim(0, -1).cpu().numpy())


def euler(model, image, sigmas, positive, negative, cfg, reference, loops, progress, previews=False):
    for step, (current, following) in enumerate(itertools.pairwise(sigmas)):
        mm.throw_exception_if_processing_interrupted()
        sigma = torch.full((len(image),), current, device=image.device, dtype=torch.float32)
        # Both CFG branches must use the positive prompt's expert, including learned routers.
        ids = model.route(sigma, positive)
        kwargs = {"reference": reference, "coarse_loops": loops, "expert_ids": ids}
        clean = model(image, sigma, *positive, **kwargs)
        if cfg > 1:
            uncond = model(image, sigma, *negative, **kwargs)
            clean = torch.lerp(uncond.float(), clean.float(), cfg)
        ratio = following / current
        image = (image.float() * ratio + clean.float() * (1 - ratio)).to(image.dtype)
        preview = ("JPEG", preview_image(clean), 512) if previews else None
        progress.update_absolute(step + 1, len(sigmas) - 1, preview)
    return image


@torch.inference_mode()
def sample(
    patcher,
    positive,
    width,
    height,
    seed,
    steps,
    cfg,
    shift,
    batch_size,
    coarse_loops,
    negative=None,
    reference=None,
):
    model = patcher.model
    if reference is not None and not model.config.reference_conditioning:
        raise ValueError("Use an HDiT+ edit checkpoint for a reference image.")
    rgb = prepare_reference(reference, batch_size, height, width)
    mm.load_models_gpu([patcher], force_full_load=True)
    device = patcher.load_device
    dtype = next(model.parameters()).dtype
    generator = torch.Generator(device="cpu").manual_seed(seed)
    image = torch.randn((batch_size, 3, height, width), generator=generator, dtype=dtype).to(device)
    result = euler(
        model,
        image,
        schedule(steps, shift),
        conditioning(positive, batch_size, device),
        conditioning(negative, batch_size, device),
        cfg,
        rgb.to(image) if rgb is not None else None,
        coarse_loops or None,
        ProgressBar(steps),
        args.preview_method != LatentPreviewMethod.NoPreviews,
    )
    if not torch.isfinite(result).all():
        raise FloatingPointError("HDiT+ produced non-finite RGB values. Check the checkpoint and precision.")
    return ((result.float().clamp(-1, 1) + 1) / 2).movedim(1, -1).contiguous().cpu()
