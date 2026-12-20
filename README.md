# HDiT+ for ComfyUI

Generate or edit RGB images with SimpleTuner's [512px ten-expert checkpoint](https://huggingface.co/SimpleTuner/hdit-plus-512px-moe-10e) and [512px edit checkpoint](https://huggingface.co/SimpleTuner/hdit-plus-512px-edit-moe-10e). The sampler returns a ComfyUI `IMAGE` directly. No VAE or SimpleTuner installation is needed.

## Install

Place this repository in `ComfyUI/custom_nodes/ComfyUI-HDiT-Plus`. Run the install command from that folder using ComfyUI's Python environment. Use Python 3.12+ and PyTorch 2.11+.

| Platform | Command |
| --- | --- |
| NVIDIA on Linux with CUDA 13 PyTorch | `python -m pip install -r requirements-cuda.txt` |
| Metal, CPU or ROCm | `python -m pip install -r requirements.txt` |

Restart ComfyUI. Both commands install the Python package from [ComfyUI-CuTe-Attention](https://github.com/SimpleTuner-io/ComfyUI-CuTe-Attention) at a pinned revision. Git is required. If you already have its node folder, keep it installed. HDiT+ imports the package directly, so you do not need to wire a PMRF node into the graph.

NVIDIA uses the KohakuFA-CuTe neighborhood kernel and needs a C++17 compiler for first use. Kernel errors are surfaced directly. Other devices use PyTorch FlexAttention with shifted windows at the image boundaries. The NATTEN package is unnecessary. Comfy Kitchen applies the two-dimensional rotary embeddings.

## Run

Open [Generate and edit](workflows/generate-and-edit.json) in ComfyUI. It generates a photograph, uses that image as the reference for an oil painting, and saves both images. The example selects Hugging Face weights. Allow about 17 GiB of disk space on the first run if none are cached.

| Generated with HDiT+ | Edited with the generated image as reference |
| --- | --- |
| ![A red ceramic teapot on a wooden table](workflows/generate.png) | ![A painted version of the scene with an extra red vessel](workflows/edit.png) |

| Node | How to use it |
| --- | --- |
| Load HDiT+ Model | Select a local checkpoint or a Hugging Face EMA checkpoint. Auto precision uses BF16 when ComfyUI recommends it and FP32 otherwise. |
| Load HDiT+ Text Encoders | Select SigLIP Long and UMT5 Base. Either stream can be disabled. Share the loader across prompts. |
| HDiT+ Text Encode | Connect both loaders. Supply plain text or a JSON caption. SigLIP takes `high_level_description` when present. UMT5 takes the entire caption. |
| HDiT+ Sampler | Connect the same model and its positive conditioning. Add another text encode node for an optional negative prompt. Connect a reference image for edits. |

Start with 512 × 512, 30 steps, shift 3 and CFG 4 for generation or 3 for editing. Leave `coarse_loops` at 0 for the checkpoint default of two passes. Width and height must be multiples of eight for these models. For a batch, supply one reference for all outputs or one per output. The sampler resizes references to the output dimensions.

For live previews, start ComfyUI with `--preview-method auto`. At each step the sampler previews the predicted clean RGB image for the first item in the batch. Use `--preview-method none` to skip preview conversion.

The edit checkpoint is early in training. It can change details or miss precise instructions even when it retains the reference layout. The example uses a caption describing the desired painting. For generation alone, remove the lower edit branch.

## Reuse weights

- Put local denoiser weights in `models/diffusion_models`. Keep each `diffusion_pytorch_model.safetensors` beside its matching `config.json` in a separate directory. Renamed pairs such as `hdit.safetensors` and `hdit.json` also work. Both `transformer` and `transformer_ema` exports use this layout.
- Select existing weights under `models/text_encoders` or a configured ComfyUI text encoder path. [SigLIP So400m Long](https://huggingface.co/fancyfeast/so400m-long) accepts full or text-only safetensors. [UMT5 Base](https://huggingface.co/google/umt5-base) accepts encoder or full safetensors and the original `pytorch_model.bin`. UMT5 uses ComfyUI's Base encoder. SigLIP loads only the text tower.
- Keep tokenizer files beside each encoder in its own directory for offline use. Include `tokenizer_config.json`, `special_tokens_map.json`, `tokenizer.json` and `tokenizer.model` (SigLIP) or `spiece.model` (UMT5). ComfyUI UMT5 weights with embedded `spiece_model` work directly. If a tokenizer is missing, the node checks the Hugging Face cache and retrieves the tokenizer files as needed.
- The Hugging Face options reuse cached files first. Each EMA weight file comes from the same revision as its config. The training repositories change over time. Use a local pair for a particular revision. Set `HF_HUB_OFFLINE=1` to prevent network access.

## Implementation and checks

The inference port follows [SimpleTuner HDiT+](https://github.com/bghira/SimpleTuner/tree/d35a151087e1a3010a63729c7f536903a688ea75/simpletuner/helpers/models/hdit_plus) under [AGPL-3.0-or-later](LICENSE). It supports single denoisers, fixed and learned expert routing, depth residual mixing, reference projection, coarse looping, exclusive attention and µP readout scaling. The dedicated sampler uses the shifted FlowMatch Euler grid and shares positive expert selection with the negative CFG pass. Its model and conditioning sockets are specific to HDiT+.

From this node's directory, with the ComfyUI source root on `PYTHONPATH`, run the unit tests. The CuTe comparison requires NVIDIA hardware.

```sh
PYTHONPATH=../.. python -m unittest discover -s tests -v -f
```

With a local ComfyUI server on port 8188, run `python tests/run_workflow.py` to queue the [API example](workflows/generate-and-edit.api.json). This checks both saved images for RGB dimensions, variation and a changed output. See [verification results](VERIFICATION.md) for the hardware and checkpoint revisions.
