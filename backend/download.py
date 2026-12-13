import hashlib
import shutil
import urllib.request

from .config import MODELS

TRIPOSR = MODELS / "triposr" / "model.ckpt"
TRIPO_SHA = "429e2c6b22a0923967459de24d67f05962b235f79cde6b032aa7ed2ffcd970ee"
TRIPO_URL = "https://huggingface.co/stabilityai/TripoSR/resolve/5b521936b01fbe1890f6f9baed0254ab6351c04a/model.ckpt"

FILES = {
    "mask": (
        "ZhengPeng7/BiRefNet_lite",
        "aa62cd87eafb9cc43056d08ef3615a14628b831d",
        "4417d89795250e698c3cb0ae8df15743810065f646f48a694fdfa7ca052d0815",
        ["BiRefNet_config.py", "birefnet.py"],
    ),
    "depth": (
        "depth-anything/Depth-Anything-V2-Small-hf",
        "5426e4f0f36572d16453bbda7a8389317b1bef99",
        "3152477ce0d8d6978d76b995120de97cb5b928701fd0f817769f59e249a16b70",
        ["preprocessor_config.json"],
    ),
}


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def download_triposr():
    if TRIPOSR.exists() and digest(TRIPOSR) == TRIPO_SHA:
        return
    TRIPOSR.parent.mkdir(parents=True, exist_ok=True)
    tmp = TRIPOSR.with_suffix(".part")
    total = 1677246742
    pos = tmp.stat().st_size if tmp.exists() else 0
    if pos >= total and digest(tmp) != TRIPO_SHA:
        pos = 0
    if pos < total:
        request = urllib.request.Request(TRIPO_URL, headers={"Range": f"bytes={pos}-"})
        with urllib.request.urlopen(request, timeout=180) as response:
            if response.status == 200:
                pos = 0
            with tmp.open("ab" if pos else "wb") as out:
                while chunk := response.read(4 * 1024**2):
                    out.write(chunk)
                    print(
                        f"\rTripoSR: {100 * out.tell() / total:.1f}%",
                        end="",
                        flush=True,
                    )
        print()
    if digest(tmp) != TRIPO_SHA:
        raise ValueError("TripoSR SHA256 mismatch. Run install.bat again.")
    tmp.replace(TRIPOSR)


def download():
    for folder, (repo, revision, sha, extras) in FILES.items():
        root = MODELS / folder
        root.mkdir(parents=True, exist_ok=True)
        for name in ["config.json", *extras, "model.safetensors"]:
            dest = root / name
            weights = name.endswith(".safetensors")
            if dest.exists() and (not weights or digest(dest) == sha):
                continue
            print(repo, name, flush=True)
            tmp = dest.with_suffix(".part")
            url = f"https://huggingface.co/{repo}/resolve/{revision}/{name}"
            with (
                urllib.request.urlopen(url, timeout=120) as response,
                tmp.open("wb") as f,
            ):
                shutil.copyfileobj(response, f)
            if weights and digest(tmp) != sha:
                raise ValueError(f"SHA256 mismatch: {name}")
            tmp.replace(dest)
    download_triposr()


if __name__ == "__main__":
    download()
