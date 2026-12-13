"""Optional, resumable download of the licensed Tencent Mini checkpoint."""

import hashlib
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor

from .config import MODELS
from .download import digest

ROOT = MODELS / "hunyuan-mini"
WEIGHTS = ROOT / "model.fp16.safetensors"
BASE = "https://huggingface.co/tencent/Hunyuan3D-2mini/resolve/f90a0f7df7d5e6f71109cf333f6a95a0ae3194a6/"
SHA = "3cc66f3bea33e4062b7dbc875ffe1d70c4888914aec3e91b60f94e9bd01b522b"
SIZE = 3819958234
CHUNK = 48 * 1024**2
CODE = ROOT / "code"
REV = "f8db63096c8282cb27354314d896feba5ba6ff8a"
MODULES = {
    "models/denoisers/hunyuan3ddit": "0288db52767927a03bbbd687eba253f4567493d3d6c24c97b289ea7a1acd13c3",
    "models/autoencoders/attention_blocks": "86590fe6b7dae1e3250d08df8291bc2825f754663a2335f31887c5f8065b6ed0",
    "models/autoencoders/attention_processors": "9a461ddde9a2bf5ca0cd3961c3c1b86f9c81772066fe5b815bc497e0b5a8f053",
    "models/autoencoders/volume_decoders": "95ffab6bd0a11034bc2b7415fef1379e27c4d2238638f831a0456019d90484eb",
    "models/autoencoders/surface_extractors": "4b53ab319955b22957963e7d9872de46e2c47b2aa5d5d897d62ede64aecc13cd",
    "models/autoencoders/model": "22ea23cb832017e628f139b06743de5ef54c4fcb298f532f94c99a4a25996893",
    "utils": "434987747ec07c734b64cc933f7829bf6d10800a7c5e97f649547aa5979c1fbd",
}


def modules():
    for name, sha in MODULES.items():
        path = CODE / "mini_shape" / (name + ".py")
        if path.exists() and digest(path) == sha:
            continue
        path.parent.mkdir(parents=True, exist_ok=True)
        url = f"https://raw.githubusercontent.com/Tencent-Hunyuan/Hunyuan3D-2/{REV}/hy3dgen/shapegen/{name}.py"
        tmp = path.with_suffix(".tmp")
        urllib.request.urlretrieve(url, tmp)
        if digest(tmp) != sha:
            raise ValueError(f"Invalid module {name}")
        tmp.replace(path)


def part(start):
    end = min(start + CHUNK, SIZE)
    target = ROOT / f"{SHA[:12]}-{start}.part"
    if target.exists() and target.stat().st_size == end - start:
        return target
    req = urllib.request.Request(
        BASE + "hunyuan3d-dit-v2-mini/model.fp16.safetensors",
        headers={"Range": f"bytes={start}-{end - 1}"},
    )
    for attempt in range(5):
        try:
            with urllib.request.urlopen(req, timeout=120) as response:
                if (
                    response.headers.get("Content-Range")
                    != f"bytes {start}-{end - 1}/{SIZE}"
                ):
                    raise OSError("Unexpected range")
                with target.open("wb") as out:
                    while buf := response.read(1024**2):
                        out.write(buf)
            if target.stat().st_size == end - start:
                return target
        except OSError:
            if attempt == 4:
                raise
        time.sleep(2**attempt)
    raise OSError("Incomplete checkpoint")


def download():
    modules()
    ROOT.mkdir(parents=True, exist_ok=True)
    if WEIGHTS.exists() and digest(WEIGHTS) == SHA:
        return
    for name in ("LICENSE", "hunyuan3d-dit-v2-mini/config.yaml"):
        urllib.request.urlretrieve(BASE + name, ROOT / name.split("/")[-1])
    tmp = ROOT / "assembled.tmp"
    checksum = hashlib.sha256()
    with ThreadPoolExecutor(max_workers=8) as pool, tmp.open("wb") as out:
        for path in pool.map(part, range(0, SIZE, CHUNK)):
            with path.open("rb") as f:
                while buf := f.read(1024**2):
                    checksum.update(buf)
                    out.write(buf)
            print(f"Mini: {out.tell() / SIZE:.1%}", flush=True)
    if checksum.hexdigest() != SHA:
        raise ValueError("SHA256 mismatch")
    tmp.replace(WEIGHTS)
    for start in range(0, SIZE, CHUNK):
        (ROOT / f"{SHA[:12]}-{start}.part").unlink(missing_ok=True)


if __name__ == "__main__":
    download()
