import json
from importlib.metadata import distributions
from pathlib import Path


def report():
    root = Path(__file__).resolve().parents[1]
    rows = ["# Зависимости проверенной установки", "", "## Python", ""]
    for package in sorted(distributions(), key=lambda p: p.name.lower()):
        meta = package.metadata
        license_id = meta.get("License-Expression") or meta.get("License", "")
        if package.name in {"numpy", "scipy", "scikit-image"}:
            license_id = "BSD-3-Clause (см. также лицензии компонентов в wheel)"
        if not license_id:
            license_id = "; ".join(
                c.split(" :: ")[-1]
                for c in meta.get_all("Classifier", [])
                if c.startswith("License ::")
            )
        rows.append(
            f"- {package.name} {package.version}: {(license_id or 'см. LICENSE').splitlines()[0][:100]}"
        )
    packages = json.loads((root / "frontend/package-lock.json").read_text("utf8"))[
        "packages"
    ]
    rows.extend(["", "## npm (включая инструменты сборки и опциональные пакеты)", ""])
    for path, info in packages.items():
        if path:
            name = path.split("node_modules/")[-1]
            license_id = (
                "MIT"
                if name == "webgl-constants"
                else info.get("license", "см. LICENSE")
            )
            rows.append(f"- {name} {info['version']}: {license_id}")
    (root / "LICENSES.md").write_text("\n".join(rows) + "\n", encoding="utf8")


if __name__ == "__main__":
    report()
