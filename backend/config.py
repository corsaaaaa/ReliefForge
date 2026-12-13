import os
from pathlib import Path

HOME = Path(os.getenv("RELIEFFORGE_HOME", r"C:\ReliefForge"))
MODELS = Path(os.getenv("RELIEFFORGE_MODELS", HOME / "models"))
TEMP = Path(os.getenv("RELIEFFORGE_TEMP", HOME / "temp"))
DEVICE = os.getenv("RELIEFFORGE_DEVICE", "auto")
os.environ["HF_HOME"] = str(HOME / "cache")
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"
