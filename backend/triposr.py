"""Inference for the fixed stabilityai/TripoSR checkpoint, without CUDA plugins."""

import math

import numpy as np
import torch
import torch.nn.functional as F
from transformers import ViTConfig, ViTModel

from .download import TRIPOSR


def image_tokens(weights, photo, device):
    prefix = "image_tokenizer.model."
    state = {k[len(prefix) :]: v for k, v in weights.items() if k.startswith(prefix)}
    # DINO ViT-B/16 is already included in the checkpoint. No Hub access.
    with torch.device("meta"):
        encoder = ViTModel(ViTConfig(layer_norm_eps=1e-12))
    encoder.load_state_dict(state, assign=True)
    encoder.eval().to(device)
    pixels = torch.from_numpy(np.array(photo)).to(device).float() / 255
    pixels = (pixels - pixels.new_tensor([0.485, 0.456, 0.406])) / pixels.new_tensor(
        [0.229, 0.224, 0.225]
    )
    return encoder(
        pixels.permute(2, 0, 1)[None], interpolate_pos_encoding=True
    ).last_hidden_state


def planes(weights, conditioning):
    def linear(x, name):
        return F.linear(x, weights[name + ".weight"], weights.get(name + ".bias"))

    def norm(x, name):
        return F.layer_norm(
            x, (1024,), weights[name + ".weight"], weights[name + ".bias"]
        )

    def attention(x, name, context=None):
        def heads(t, projection):
            return linear(t, name + projection).reshape(1, -1, 16, 64).transpose(1, 2)

        kv = x if context is None else context
        out = F.scaled_dot_product_attention(
            heads(x, ".to_q"), heads(kv, ".to_k"), heads(kv, ".to_v")
        )
        return linear(out.transpose(1, 2).reshape(1, -1, 1024), name + ".to_out.0")

    # One token per 32x32 location on each of XY, XZ and YZ.
    seed = weights["tokenizer.embeddings"].permute(1, 0, 2, 3).reshape(1, 1024, -1)
    x = F.group_norm(
        seed,
        32,
        weights["backbone.norm.weight"],
        weights["backbone.norm.bias"],
        eps=1e-6,
    )
    x = linear(x.transpose(1, 2), "backbone.proj_in")
    for i in range(16):
        block = f"backbone.transformer_blocks.{i}."
        x = x + attention(norm(x, block + "norm1"), block + "attn1")
        x = x + attention(norm(x, block + "norm2"), block + "attn2", conditioning)
        value, gate = linear(norm(x, block + "norm3"), block + "ff.net.0.proj").chunk(
            2, -1
        )
        x = x + linear(value * F.gelu(gate), block + "ff.net.2")
    x = linear(x, "backbone.proj_out") + seed.transpose(1, 2)
    x = x.reshape(3, 32, 32, 1024).permute(0, 3, 1, 2)
    return F.conv_transpose2d(
        x,
        weights["post_processor.upsample.weight"],
        weights["post_processor.upsample.bias"],
        stride=2,
    )


def density(features, decoder, n, progress):
    axis = torch.linspace(-1, 1, n, device=features.device)
    result = np.empty(n**3, dtype="f4")
    chunk = 65536
    # Query in chunks; a dense 256^3 x 120 feature tensor alone would exceed RAM.
    for start in range(0, n**3, chunk):
        i = torch.arange(start, min(start + chunk, n**3), device=features.device)
        x, y, z = axis[i // (n * n)], axis[(i // n) % n], axis[i % n]
        coords = (
            torch.stack([x, y, x, z, y, z], dim=-1).reshape(-1, 3, 2).transpose(0, 1)
        )
        sample = F.grid_sample(features, coords[:, None], align_corners=False)
        h = sample.reshape(120, -1).T
        for layer in range(0, 19, 2):
            key = f"decoder.layers.{layer}"
            h = F.linear(h, decoder[key + ".weight"], decoder[key + ".bias"])
            if layer < 18:
                h = F.silu(h)
        # exp(logit - 1) = 25 at the official isosurface. Avoid overflow.
        result[start : start + chunk] = h[:, 0].cpu().numpy() - 1 - math.log(25)
        if start % (chunk * 8) == 0:
            progress(32 + int(36 * start / n**3), "Расчёт объёмной плотности")
    return result.reshape((n, n, n))


@torch.inference_mode()
def reconstruct(photo, resolution, device, progress):
    if not TRIPOSR.is_file():
        raise ValueError(
            "Нет весов TripoSR. Выполните install.bat с подключением к интернету."
        )
    progress(12, "Загрузка TripoSR")
    state = torch.load(TRIPOSR, map_location="cpu", weights_only=True, mmap=True)
    tokens = image_tokens(state, photo, device)
    progress(23, "Восстановление формы со всех сторон")
    # The 420M model fits in FP32. Use fused SDPA and avoid a second host copy.
    weights = {
        k: v.to(device)
        for k, v in state.items()
        if not k.startswith("image_tokenizer.")
    }
    features = planes(weights, tokens)
    decoder = {k: v for k, v in weights.items() if k.startswith("decoder.")}
    del weights, state, tokens
    if device == "cuda":
        torch.cuda.empty_cache()
    return density(features, decoder, resolution, progress)
