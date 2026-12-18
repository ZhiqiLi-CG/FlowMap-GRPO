"""Keep the SDPA backend consistent between MeanFlow rollout and replay."""
from contextlib import nullcontext

import torch
from diffusers.models.attention_processor import FluxAttnProcessor2_0


class MeanFlowAttnProcessor2_0(FluxAttnProcessor2_0):
    def __call__(self, attn, hidden_states, encoder_hidden_states=None,
                 attention_mask=None, image_rotary_emb=None):
        # Torch 2.1 can choose efficient attention under no_grad and Flash
        # Attention under autograd for the same BF16 inputs. Their rounding
        # difference can exceed the 1e-4 PPO clip range. Keep Flash + math
        # fallback in both paths, including checkpoint recomputation.
        context = (torch.backends.cuda.sdp_kernel(
            enable_flash=True, enable_math=True, enable_mem_efficient=False)
            if hidden_states.device.type == "cuda" else nullcontext())
        with context:
            return super().__call__(attn, hidden_states,
                encoder_hidden_states=encoder_hidden_states,
                attention_mask=attention_mask, image_rotary_emb=image_rotary_emb)
