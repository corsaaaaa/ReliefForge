import gc
from collections.abc import Callable

import numpy as np
from PIL import Image

from .config import DEVICE, MODELS

Predictor = Callable[[Image.Image, str], np.ndarray]


def device():
    import torch

    torch.set_num_threads(min(8, torch.get_num_threads()))
    if DEVICE != "cpu":
        try:
            if torch.cuda.is_available():
                torch.ones(1, device="cuda").sum().item()
                return "cuda", torch.cuda.get_device_name()
        except RuntimeError:
            pass
        if DEVICE == "cuda":
            raise ValueError(
                "CUDA недоступна. Проверьте драйвер или выберите RELIEFFORGE_DEVICE=cpu."
            )
    return "cpu", "CPU" if DEVICE == "cpu" else "CPU · CUDA недоступна"


def segment(photo, target):
    from torchvision.transforms import Compose, Normalize, Resize, ToTensor
    from transformers import AutoModelForImageSegmentation

    # Fixed local BiRefNet revision; torchvision deform_conv2d needs matching dtypes.
    model = (
        AutoModelForImageSegmentation.from_pretrained(
            str(MODELS / "mask"), trust_remote_code=True, local_files_only=True
        )
        .eval()
        .to(target)
    )
    transform = Compose(
        [
            Resize((1024, 1024)),
            ToTensor(),
            Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
        ]
    )
    tensor = transform(photo)[None].to(target)
    if target == "cuda":
        model.half()
        tensor = tensor.half()
    result = model(tensor)[-1].float().sigmoid()[0, 0].cpu().numpy()
    return np.asarray(
        Image.fromarray(result).resize(photo.size, Image.Resampling.BILINEAR)
    )


def estimate(photo, target):
    import torch
    from transformers import AutoImageProcessor, AutoModelForDepthEstimation

    folder = MODELS / "depth"
    model = (
        AutoModelForDepthEstimation.from_pretrained(folder, local_files_only=True)
        .eval()
        .to(target)
    )
    processor = AutoImageProcessor.from_pretrained(
        folder, local_files_only=True, use_fast=False
    )
    # Bound both dimensions even for panoramic images.
    image = Image.new("RGB", (max(photo.size),) * 2, "white")
    offset = tuple((image.width - d) // 2 for d in photo.size)
    image.paste(photo, offset)
    tensor = processor(images=image, return_tensors="pt").pixel_values.to(target)
    with torch.autocast("cuda", enabled=target == "cuda"):
        depth = model(pixel_values=tensor).predicted_depth[0].float().cpu().numpy()
    x, y = offset
    return np.asarray(
        Image.fromarray(depth)
        .resize(image.size)
        .crop((x, y, x + photo.width, y + photo.height))
    )


def predict(fn: Predictor, photo, target):
    import torch

    with torch.inference_mode():
        result = fn(photo, target)
    gc.collect()
    if target == "cuda":
        torch.cuda.empty_cache()
    if not np.isfinite(result).all():
        raise ValueError("Ошибка вычисления карты. Повторите в режиме CPU.")
    return result


def analyze(folder, progress):
    from .imaging import prepare

    photo, alpha = prepare(folder)
    progress(12, "Проверка устройства")
    target, name = device()
    progress(25, "Выделение объекта", name)
    mask = predict(segment, photo, target)
    Image.fromarray(np.rint(mask * alpha).astype("u1")).save(folder / "mask.png")
    progress(65, "Оценка глубины", name)
    depth = predict(estimate, photo, target)
    np.save(folder / "depth.npy", depth)
    normalized = (depth - depth.min()) / max(np.ptp(depth), 1e-6)
    Image.fromarray((normalized * 255).astype("u1")).save(folder / "depth.png")
    return {"shape": photo.size, "device": name}
