"""SigLIP 2 So400m Long and ComfyUI's UMT5 Base encoder."""

import json
from pathlib import Path

import folder_paths
import torch
from comfy import model_management as mm
from comfy.model_patcher import ModelPatcher
from comfy.text_encoders.ace import UMT5BaseModel
from comfy.text_encoders.spiece_tokenizer import SPieceTokenizer
from safetensors.torch import load_file
from transformers import GemmaTokenizer, SiglipTextConfig, SiglipTextModel, T5Tokenizer

from .weights import HF, SIGLIP, UMT5, hub_file, precision


def siglip_prompt(prompt):
    if prompt.lstrip().startswith("{"):
        try:
            description = json.loads(prompt).get("high_level_description")
        except json.JSONDecodeError:
            return prompt
        if isinstance(description, str):
            return description
    return prompt


def _tokenizer(repo, directory):
    cls, vocab = (GemmaTokenizer, "tokenizer.model") if repo == SIGLIP else (T5Tokenizer, "spiece.model")
    if not (
        (directory / "tokenizer_config.json").is_file()
        and ((directory / vocab).is_file() or (directory / "tokenizer.json").is_file())
    ):
        for filename in ("tokenizer_config.json", "special_tokens_map.json", "tokenizer.json", vocab):
            directory = hub_file(repo, filename).parent
    return cls.from_pretrained(directory, local_files_only=True)


def _siglip(state):
    # Build just the text tower. Transformers 4 wraps it in text_model, 5 does not.
    config = SiglipTextConfig(
        hidden_size=1152,
        intermediate_size=4304,
        num_attention_heads=16,
        num_hidden_layers=27,
        vocab_size=256000,
        max_position_embeddings=256,
        projection_size=1152,
        hidden_act="gelu_pytorch_tanh",
        layer_norm_eps=1e-6,
    )
    with torch.device("meta"):
        model = SiglipTextModel(config)
    tower = getattr(model, "text_model", model)
    text = {
        k.removeprefix("text_model."): v
        for k, v in state.items()
        if k.startswith(("text_model.", "embeddings.", "encoder.", "final_layer_norm.", "head."))
    }
    tower.load_state_dict(text, strict=True, assign=True)
    # Non-persistent buffers are absent from the checkpoint.
    tower.embeddings.position_ids = torch.arange(256).unsqueeze(0)
    return model


def _umt5(state, dtype):
    model = UMT5BaseModel(device="meta", dtype=dtype).transformer
    state = {k.removeprefix("umt5base.transformer."): v for k, v in state.items()}
    if "shared.weight" not in state and "encoder.embed_tokens.weight" in state:
        state["shared.weight"] = state["encoder.embed_tokens.weight"]
    encoder = {
        k: v
        for k, v in state.items()
        if k.startswith("encoder.block.") or k in ("encoder.final_layer_norm.weight", "shared.weight")
    }
    model.load_state_dict(encoder, strict=True, assign=True)
    return model


class TextTower(torch.nn.Module):
    # ModelPatcher sets .device on its root module. HF models expose a read-only property.
    def __init__(self, model, repo):
        super().__init__()
        self.model = model
        self.repo = repo

    def forward(self, ids, mask, penultimate):
        if self.repo == SIGLIP:
            output = self.model(input_ids=ids, attention_mask=mask, output_hidden_states=penultimate)
            return output.hidden_states[-2] if penultimate else output.last_hidden_state
        final, middle = self.model(
            ids,
            mask,
            intermediate_output=-2 if penultimate else None,
            final_layer_norm_intermediate=False,
            dtype=self.model.dtype,
        )
        return middle if penultimate else final


def load_encoder(name, repo):
    if name == HF + repo:
        path = hub_file(repo, "model.safetensors" if repo == SIGLIP else "pytorch_model.bin")
    else:
        path = Path(folder_paths.get_full_path_or_raise("text_encoders", name))
    if path.suffix == ".bin" and repo == UMT5:
        state = torch.load(path, map_location="cpu", weights_only=True)
    else:
        state = load_file(path)
    device = mm.text_encoder_device()
    offload = mm.text_encoder_offload_device()
    dtype = precision(device)
    model = _siglip(state) if repo == SIGLIP else _umt5(state, dtype)
    if repo == UMT5 and "spiece_model" in state:
        tokenizer = SPieceTokenizer(state["spiece_model"])
    else:
        tokenizer = _tokenizer(repo, path.parent)
    model = TextTower(model, repo)
    model.eval().requires_grad_(False).to(device=offload, dtype=dtype)
    return ModelPatcher(model, load_device=device, offload_device=offload), tokenizer


def encode_stream(encoder, prompt, limit, penultimate):
    if encoder is None or not prompt.strip():
        return None, None
    patcher, tokenizer = encoder
    mm.load_models_gpu([patcher], force_full_load=True)
    device = patcher.load_device
    if isinstance(tokenizer, SPieceTokenizer):
        ids = tokenizer(prompt)["input_ids"]
        ids = torch.tensor([ids[:-1][: limit - 1] + [ids[-1]]], device=device)
        mask = torch.ones_like(ids)
    else:
        batch = tokenizer(
            [prompt], truncation=True, max_length=limit, return_attention_mask=True, return_tensors="pt"
        ).to(device)
        ids, mask = batch.input_ids, batch.attention_mask
    states = patcher.model(ids, mask, penultimate)
    # No batch padding is needed for a single prompt. HDiT+ masks padded positions out.
    return states.cpu(), mask.bool().cpu()


@torch.inference_mode()
def encode(encoders, prompt, penultimate):
    siglip, umt5 = encoders
    return (
        *encode_stream(siglip, siglip_prompt(prompt), 256, penultimate),
        *encode_stream(umt5, prompt, 512, penultimate),
    )
