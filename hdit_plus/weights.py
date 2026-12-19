"""Resolve only the inference files we use. Never load training state."""

import json
from pathlib import Path

import folder_paths
import torch
from comfy import model_management as mm
from comfy.model_patcher import ModelPatcher
from huggingface_hub import hf_hub_download, try_to_load_from_cache
from safetensors.torch import load_file

from .model import Config, HDiTPlus

MODELS = ("SimpleTuner/hdit-plus-512px-moe-10e", "SimpleTuner/hdit-plus-512px-edit-moe-10e")
SIGLIP = "fancyfeast/so400m-long"
UMT5 = "google/umt5-base"
HF = "Hugging Face / "


def choices(folder, *repos):
    suffixes = (".safetensors", ".bin") if repos == (UMT5,) else (".safetensors",)
    files = [name for name in folder_paths.get_filename_list(folder) if name.endswith(suffixes)]
    return files + [HF + repo for repo in repos]


def hub_file(repo, filename, revision="main"):
    cached = try_to_load_from_cache(repo, filename, revision=revision)
    if isinstance(cached, str):
        return Path(cached)
    return Path(hf_hub_download(repo, filename, revision=revision))


def checkpoint(name):
    if name in (HF + repo for repo in MODELS):
        repo = name.removeprefix(HF)
        config = hub_file(repo, "transformer_ema/config.json")
        # These training repositories update frequently. Keep each pair on one commit.
        weights = hub_file(
            repo, "transformer_ema/diffusion_pytorch_model.safetensors", config.parents[1].name
        )
    else:
        weights = Path(folder_paths.get_full_path_or_raise("diffusion_models", name))
        config = weights.with_suffix(".json")
        if not config.is_file():
            config = weights.with_name("config.json")
        if not config.is_file():
            raise FileNotFoundError("HDiT+ requires config.json or a same-stem .json beside the weights.")
    return weights, Config.from_dict(json.loads(config.read_text(encoding="utf-8")))


def precision(device):
    return torch.bfloat16 if mm.should_use_bf16(device) else torch.float32


def load_model(name, dtype):
    path, config = checkpoint(name)
    with torch.device("meta"):
        model = HDiTPlus(config)
    model.load_state_dict(load_file(path), strict=True, assign=True)
    device = mm.get_torch_device()
    offload = mm.unet_offload_device()
    dtype = precision(device) if dtype == "auto" else getattr(torch, dtype)
    model.eval().requires_grad_(False).to(device=offload, dtype=dtype)
    return ModelPatcher(model, load_device=device, offload_device=offload)
