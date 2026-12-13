import time
import traceback

import psutil


def run(pipe, folder, source, options):
    def progress(percent, message, device=None):
        pipe.send(
            {
                "state": "running",
                "percent": percent,
                "message": message,
                "device": device,
            }
        )

    start = time.monotonic()
    try:
        if psutil.virtual_memory().available < 1.8 * 1024**3:
            raise MemoryError
        if source is None:
            from .inference import analyze

            progress(5, "Подготовка фотографии")
            result = analyze(folder, progress)
        elif options["mode"] == "object":
            from .objects import build_object

            result = build_object(source, folder, options, progress)
            memory = psutil.Process().memory_info()
            result["peakWorkingSetMiB"] = round(
                getattr(memory, "peak_wset", memory.rss) / 1024**2
            )
        else:
            from PIL import Image

            from .checks import report
            from .export import export
            from .geometry import build

            progress(30, "Обработка карты высот")
            mesh, z, active = build(source, options)
            progress(55, "Проверка размеров и доступности")
            warnings = report(mesh, z, active, options, folder)
            if options["mode"] == "relief":
                Image.fromarray((z[::-1] * 65535).round().astype("uint16")).save(
                    folder / "height.png"
                )
            progress(80, "Проверка бинарного STL")
            result = export(
                mesh,
                folder,
                [options["x"], options["y"], options["height"] + options["base"]],
                options["origin"],
            )
            result.update(
                warnings=warnings,
                mode=options["mode"],
                narrow=(folder / "narrow.bin").exists(),
            )
        pipe.send(
            dict(state="done", percent=100, elapsed=time.monotonic() - start, **result)
        )
    except Exception as exc:  # noqa: BLE001 - report any model failure across the process boundary
        traceback.print_exc()
        message = "Ошибка обработки. Проверьте окно запуска и установку моделей."
        if isinstance(exc, MemoryError):
            message = "Недостаточно оперативной памяти. Закройте другие приложения."
        elif "out of memory" in str(exc).lower():
            message = (
                "Недостаточно видеопамяти. Закройте другие приложения или выберите CPU."
            )
        elif isinstance(exc, ValueError):
            message = str(exc)
        elif isinstance(exc, OSError):
            message = (
                "Проверьте свободное место и наличие моделей. Повторите install.bat."
            )
        pipe.send({"state": "error", "message": message})
    finally:
        pipe.close()
