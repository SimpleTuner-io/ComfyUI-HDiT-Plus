# HDiT+ verification

The [example graph](workflows/generate-and-edit.api.json) ran through the ComfyUI prompt server on each device. It generated a 512 × 512 RGB image, connected that image directly to the edit sampler's reference input, then saved both outputs. Each sampler used 30 Euler steps, shift 3, batch size 1 and the two coarse loops from the checkpoint config. CFG was 4 for generation and 3 for editing.

| Device | Neighborhood attention | Unit tests | Generation and reference edit | Generation EMA revision |
| --- | --- | --- | --- | --- |
| RTX 3090 | CuTe | 10 passed | Passed | `935af07b7eb37c195e7a3761050b5d1b034904f4` |
| RTX 4090 | CuTe | 10 passed | Passed | `935af07b7eb37c195e7a3761050b5d1b034904f4` |
| RTX 5090 | CuTe | 10 passed | Passed | `7421a8394da6c48c84e0dc50284e8a5991f67420` |
| Apple Silicon, MPS | FlexAttention | 9 passed, CUDA test skipped | Passed | `c1464059c73aec933f38dbe9c4bfbbf4cf154fc4` |

All four runs used edit EMA revision `bd3febf109a091630015e226ed4aafe7d77d4195`. The generation repository advanced while the GPUs were being provisioned. The loader kept each config and its weights on the same revision. The README shows the RTX 4090 outputs. These runs verify execution and conditioning. Exact reproduction across devices and revisions is not expected.

- ComfyUI revision `35060f0156181ae78a86b10f098f67ce8e83697f` ran with ComfyUI-CuTe-Attention `3c77acd5ffd44b7eaf4d80239b3e5939dbd6b1ab`.
- NVIDIA runs used PyTorch 2.14.1+cu130, Comfy Kitchen 0.2.40, CUTLASS DSL 4.8.1, Triton 3.8.0 and Transformers 5.27.1 on Linux. The 3090 and 4090 repeated the graph after restarting ComfyUI with Hugging Face offline.
- The Metal run used PyTorch 2.15.0, Comfy Kitchen `f1e48f2` and Transformers 5.24.0. CPU tests covered the FlexAttention window mask, including strip boundaries. ROCm was not tested.

## Additional checks

- Compared the small-model forward passes with SimpleTuner for learned routing, fixed routing with reference conditioning and depth mixing, and coarse-only text attention. With shared attention and rotary math, all loop predictions matched exactly. Using Comfy Kitchen rotary math and the same FlexAttention kernel gave a maximum absolute difference of 0.00021 on these fixtures. The 30-step grids matched Diffusers at shifts 1, 3 and 4.5.
- Loaded both encoders from local files with network access disabled. Compared penultimate features against the Transformers encoders on one prompt in FP32. SigLIP matched exactly. UMT5 Base had cosine similarity above 0.99999. Also verified structured prompts and final-layer extraction.
- On the 4090, the same seed and caption produced different compositions with and without the reference. A direct recoloring request failed to change the original red teapot to blue. The example painting retained the layout but introduced an extra vessel.
- Opened the saved ComfyUI workflow in Chromium and verified that the exported node inputs and connections matched the API graph.
