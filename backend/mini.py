"""Single-image shape inference only. No texture, network or multi-view pipeline."""

import gc
import sys

import numpy as np
import torch
import torch.nn.functional as F
from safetensors import safe_open
from transformers import Dinov2Config, Dinov2Model

from .download import digest
from .download_mini import CODE, MODULES, WEIGHTS


def installed():
    return WEIGHTS.is_file() and all(
        (CODE / "mini_shape" / (k + ".py")).is_file() for k in MODULES
    )


def load(module, prefix, device, dtype):
    with safe_open(str(WEIGHTS), framework="pt", device="cpu") as f:
        state = {
            key[len(prefix) :]: f.get_tensor(key).to(device=device, dtype=dtype)
            for key in f.keys()  # noqa: SIM118 - safe_open is not a mapping
            if key.startswith(prefix)
        }
    module.load_state_dict(state, assign=True)
    return module.eval().to(device=device, dtype=dtype)


def release(device):
    gc.collect()
    if device == "cuda":
        torch.cuda.empty_cache()


def decode(vae, latents, n, progress):
    # Decode a coarse lattice first, refine only the band near the zero surface.
    device = latents.device

    def query(coords):
        values = []
        for pts in coords.split(8192):
            logits = vae.geo_decoder(
                queries=pts[None].to(latents.dtype), latents=latents
            )
            values.append(logits.flatten().float())
        return torch.cat(values)

    side = min(64, n)
    axis = torch.linspace(-1.01, 1.01, side, device=device)
    coarse = query(torch.cartesian_prod(axis, axis, axis)).view(1, 1, side, side, side)
    if coarse[0, 0, 0].mean() > 0:
        latents_sign = -1
        coarse.neg_()
    else:
        latents_sign = 1
    if side == n:
        return coarse[0, 0].cpu().numpy()
    near = (F.max_pool3d(coarse, 3, 1, 1) >= 0) & (F.max_pool3d(-coarse, 3, 1, 1) >= 0)
    field = F.interpolate(coarse, (n, n, n), mode="trilinear", align_corners=True)[0, 0]
    band = F.interpolate(near.float(), (n, n, n), mode="trilinear", align_corners=True)[
        0, 0
    ]
    indices = torch.nonzero(band > 0)
    for i, chunk in enumerate(indices.split(65536)):
        if not chunk.numel():
            break
        progress(
            48 + int(20 * i * 65536 / len(indices)), "Mini · детализация поверхности"
        )
        coords = chunk.float() * (2.02 / (n - 1)) - 1.01
        field[tuple(chunk.T)] = latents_sign * query(coords)
    return field.cpu().numpy()


@torch.inference_mode()
def reconstruct(photo, resolution, device, progress, steps=20, seed=42):
    if not installed() or any(
        digest(CODE / "mini_shape" / (k + ".py")) != v for k, v in MODULES.items()
    ):
        raise ValueError(
            "Mini не установлена или повреждена. Запустите install-mini.bat."
        )
    sys.path.insert(0, str(CODE))
    from mini_shape.models.autoencoders.model import ShapeVAE
    from mini_shape.models.denoisers.hunyuan3ddit import Hunyuan3DDiT

    dtype = torch.float16 if device == "cuda" else torch.float32
    progress(12, "Mini · кодирование фотографии")
    with torch.device("meta"):
        encoder = Dinov2Model(
            Dinov2Config(
                hidden_size=1536,
                num_hidden_layers=40,
                num_attention_heads=24,
                image_size=518,
                patch_size=14,
                use_swiglu_ffn=True,
                layer_norm_eps=1e-6,
            )
        )
    encoder = load(encoder, "conditioner.main_image_encoder.model.", device, dtype)
    image = torch.from_numpy(np.array(photo)).to(device).float() / 255
    image = (image - image.new_tensor([0.485, 0.456, 0.406])) / image.new_tensor(
        [0.229, 0.224, 0.225]
    )
    image = F.interpolate(
        image.permute(2, 0, 1)[None],
        (518, 518),
        mode="bilinear",
        align_corners=False,
        antialias=True,
    )
    context = encoder(image.to(dtype)).last_hidden_state
    del encoder
    release(device)
    progress(18, "Mini · генерация формы")
    with torch.device("meta"):
        model = Hunyuan3DDiT(depth=8, depth_single_blocks=16)
    model = load(model, "model.", device, dtype)
    cond = {"main": torch.cat((context, torch.zeros_like(context)))}
    latent = torch.randn(
        (1, 512, 64), generator=torch.Generator().manual_seed(seed)
    ).to(device, dtype)
    for i in range(steps):
        progress(18 + int(26 * i / steps), f"Mini · шаг {i + 1} из {steps}")
        timestep = latent.new_full((2,), i / steps)
        pos, neg = model(latent.expand(2, -1, -1), timestep, cond).chunk(2)
        latent = (latent.float() + (neg + 5 * (pos - neg)).float() / steps).to(dtype)
    del model, cond, context
    release(device)
    progress(45, "Mini · декодирование объёма")
    vae = ShapeVAE(
        num_latents=512,
        embed_dim=64,
        width=1024,
        heads=16,
        num_decoder_layers=16,
        include_pi=False,
        qkv_bias=False,
        qk_norm=True,
        scale_factor=1.0188137142395404,
    )
    del vae.encoder, vae.pre_kl
    vae = load(vae, "vae.", device, dtype)
    return decode(vae, vae(latent / vae.scale_factor), resolution, progress)
