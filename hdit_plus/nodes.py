from .sampling import sample
from .text import encode, load_encoder
from .weights import HF, MODELS, SIGLIP, UMT5, choices, load_model


class HDiTPlusLoader:
    CATEGORY = "HDiT+"
    RETURN_TYPES = ("HDIT_PLUS",)
    RETURN_NAMES = ("model",)
    FUNCTION = "load"

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "checkpoint": (choices("diffusion_models", *MODELS), {"default": HF + MODELS[0]}),
                "dtype": (["auto", "bfloat16", "float32", "float16"],),
            }
        }

    def load(self, checkpoint, dtype):
        return (load_model(checkpoint, dtype),)


class HDiTPlusTextEncoderLoader:
    CATEGORY = "HDiT+"
    RETURN_TYPES = ("HDIT_PLUS_ENCODERS",)
    RETURN_NAMES = ("encoders",)
    FUNCTION = "load"

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                key: (choices("text_encoders", repo) + ["disabled"], {"default": HF + repo})
                for key, repo in (("siglip", SIGLIP), ("umt5", UMT5))
            }
        }

    def load(self, siglip, umt5):
        if siglip == umt5 == "disabled":
            raise ValueError("Enable at least one HDiT+ text encoder.")
        return (
            (
                load_encoder(siglip, SIGLIP) if siglip != "disabled" else None,
                load_encoder(umt5, UMT5) if umt5 != "disabled" else None,
            ),
        )


class HDiTPlusTextEncode:
    CATEGORY = "HDiT+"
    RETURN_TYPES = ("HDIT_PLUS_CONDITIONING",)
    RETURN_NAMES = ("conditioning",)
    FUNCTION = "encode"

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "model": ("HDIT_PLUS",),
                "encoders": ("HDIT_PLUS_ENCODERS",),
                "text": ("STRING", {"multiline": True}),
            }
        }

    def encode(self, model, encoders, text):
        return (encode(encoders, text, model.model.config.text_attention_interval is None),)


class HDiTPlusSampler:
    CATEGORY = "HDiT+"
    RETURN_TYPES = ("IMAGE",)
    FUNCTION = "sample"

    @classmethod
    def INPUT_TYPES(cls):
        size = ("INT", {"default": 512, "min": 32, "max": 4096, "step": 8})
        return {
            "required": {
                "model": ("HDIT_PLUS",),
                "positive": ("HDIT_PLUS_CONDITIONING",),
                "width": size,
                "height": size,
                "seed": (
                    "INT",
                    {"default": 0, "min": 0, "max": 0xFFFFFFFFFFFFFFFF, "control_after_generate": True},
                ),
                "steps": ("INT", {"default": 30, "min": 1, "max": 1000}),
                "cfg": ("FLOAT", {"default": 4.0, "min": 1.0, "max": 30.0, "step": 0.1}),
                "shift": ("FLOAT", {"default": 3.0, "min": 0.01, "max": 100.0, "step": 0.1}),
                "batch_size": ("INT", {"default": 1, "min": 1, "max": 64}),
                "coarse_loops": (
                    "INT",
                    {"default": 0, "min": 0, "max": 64, "tooltip": "Zero uses the checkpoint's loop count."},
                ),
            },
            "optional": {
                "negative": ("HDIT_PLUS_CONDITIONING",),
                "reference": ("IMAGE",),
            },
        }

    def sample(self, model, **kwargs):
        return (sample(model, **kwargs),)


NODE_CLASS_MAPPINGS = {
    cls.__name__: cls
    for cls in (HDiTPlusLoader, HDiTPlusTextEncoderLoader, HDiTPlusTextEncode, HDiTPlusSampler)
}
NODE_DISPLAY_NAME_MAPPINGS = {
    "HDiTPlusLoader": "Load HDiT+ Model",
    "HDiTPlusTextEncoderLoader": "Load HDiT+ Text Encoders",
    "HDiTPlusTextEncode": "HDiT+ Text Encode",
    "HDiTPlusSampler": "HDiT+ Sampler",
}
