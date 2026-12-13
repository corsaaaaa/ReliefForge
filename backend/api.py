import multiprocessing as mp
import shutil
import tempfile
import uuid
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Literal

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse, Response, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, ConfigDict, Field, model_validator
from starlette.middleware.trustedhost import TrustedHostMiddleware

from .config import TEMP
from .worker import run

LIMIT = 20 * 1024**2
DIST = Path(__file__).resolve().parents[1] / "frontend" / "dist"


class Stroke(BaseModel):
    add: bool
    radius: float = Field(gt=0, le=0.5)
    points: list[tuple[float, float]] = Field(min_length=1, max_length=5000)


class SurfaceAnchor(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)
    point: tuple[float, float, float]
    normal: tuple[float, float, float]
    scale: float = Field(1, ge=0.1, le=2)

    @model_validator(mode="after")
    def validate_anchor(self):
        if (
            not all(0 <= v <= 1 for v in self.point)
            or not 0.99 <= sum(v * v for v in self.normal) <= 1.01
        ):
            raise ValueError("Некорректная точка поверхности.")
        return self


class Settings(BaseModel):
    letterAnchor: SurfaceAnchor | None = None
    letterBox: tuple[float, float, float, float] | None = None
    letterThreshold: float = Field(0.65, ge=0.01, le=0.99)
    lightText: bool = True
    letterHeight: float = Field(0.8, ge=0.05, le=10)
    letterX: float = Field(0, ge=-50, le=50)
    letterZ: float = Field(0, ge=-50, le=50)
    engrave: bool = False
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)
    x: float = Field(100, ge=1, le=2000)
    y: float = Field(100, ge=1, le=2000)
    height: float = Field(6, ge=0.1, le=500)
    base: float = Field(3, ge=0.1, le=500)
    step: float = Field(0.25, ge=0.05, le=5)
    smooth: float = Field(1, ge=0, le=1)
    radius: float = Field(0.25, ge=0, le=10)
    gamma: float = Field(1, ge=0.1, le=4)
    contrast: float = Field(1, ge=0.1, le=4)
    invert: bool = False
    mode: Literal["relief", "rounded", "object"] = "relief"
    resolution: Literal[96, 128, 192, 256] = 192
    engine: Literal["triposr", "mini"] = "triposr"
    steps: int = Field(20, ge=8, le=50)
    seed: int = Field(42, ge=0, le=2147483647)
    objectSize: float = Field(100, ge=5, le=2000)
    faceLimit: int = Field(80000, ge=2000, le=400000)
    cut: float = Field(0, ge=0, le=45)
    up: Literal["auto", "Z", "-Z", "Y", "-Y", "X", "-X"] = "auto"
    rotateX: float = Field(0, ge=-180, le=180)
    rotateY: float = Field(0, ge=-180, le=180)
    rotateZ: float = Field(0, ge=-180, le=180)
    polish: int = Field(0, ge=0, le=20)
    edgeAngle: float = Field(55, ge=10, le=180)
    stand: Literal["none", "round", "rect"] = "none"
    standHeight: float = Field(4, ge=0.5, le=100)
    standMargin: float = Field(3, ge=0, le=100)
    shape: Literal["rectangle", "oval", "contour"] = "rectangle"
    signal: Literal["depth", "light", "combined"] = "depth"
    detail: float = Field(0.35, ge=0, le=2)
    origin: Literal["center", "corner"] = "center"
    diameter: float = Field(3, ge=0.01, le=100)
    limitX: float | None = Field(None, gt=0)
    limitY: float | None = Field(None, gt=0)
    limitZ: float | None = Field(None, gt=0)
    maxDepth: float | None = Field(None, gt=0)
    strokes: list[Stroke] = Field(default_factory=list, max_length=150)
    remove: bool = True
    threshold: float = Field(0.5, ge=0.01, le=0.99)

    @model_validator(mode="after")
    def validate_mask(self):
        if sum(len(line.points) for line in self.strokes) > 30000 or any(
            not (0 <= x <= 1 and 0 <= y <= 1)
            for line in self.strokes
            for x, y in line.points
        ):
            raise ValueError("Некорректная маска")
        return self


class Queue:
    """One active process. Retain only the current photo and two latest builds."""

    def __init__(self, root):
        self.root = root
        self.jobs = {}
        self.active = None

    def poll(self, cancel=False):
        if not self.active:
            return
        key, process, pipe = self.active
        try:
            while self.jobs[key]["state"] == "running" and pipe.poll():
                self.jobs[key] = pipe.recv()
        except (EOFError, BrokenPipeError):
            pass
        if cancel or self.jobs[key]["state"] != "running" or not process.is_alive():
            if process.is_alive():
                process.terminate()
            process.join()
            pipe.close()
            process.close()
            self.active = None
            if cancel:
                self.jobs[key] = {"state": "cancelled", "message": "Задача отменена"}
            elif self.jobs[key]["state"] == "running":
                self.jobs[key] = {
                    "state": "error",
                    "message": "Процесс остановлен. Проверьте доступную память.",
                }

    def start(self, source=None, settings=None, data=None, edit=None):
        self.poll()
        if self.active:
            raise HTTPException(
                409, "Идёт обработка. Дождитесь результата или отмените задачу."
            )
        for old in list(self.jobs) if not source else list(self.jobs)[:-1]:
            if old != source and old != edit:
                shutil.rmtree(self.root / old, ignore_errors=True)
                del self.jobs[old]
        key = uuid.uuid4().hex
        folder = self.root / key
        folder.mkdir()
        if data:
            (folder / "upload").write_bytes(data)
        if edit:
            shutil.copyfile(self.root / edit / "preview.bin", folder / "original.bin")
        ctx = mp.get_context("spawn")
        reader, writer = ctx.Pipe(duplex=False)
        process = ctx.Process(
            target=run,
            args=(writer, folder, self.root / source if source else None, settings),
        )
        process.start()
        writer.close()
        self.jobs[key] = {
            "state": "running",
            "percent": 2,
            "message": "Запуск обработки",
        }
        self.active = key, process, reader
        return {"id": key}

    def get(self, key):
        self.poll()
        if key not in self.jobs:
            raise HTTPException(404, "Сеанс устарел. Загрузите фотографию заново.")
        return self.jobs[key]


@asynccontextmanager
async def lifespan(app):
    TEMP.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=TEMP, ignore_cleanup_errors=True) as root:
        app.state.queue = Queue(Path(root))
        try:
            yield
        finally:
            app.state.queue.poll(cancel=True)


app = FastAPI(lifespan=lifespan)
app.add_middleware(
    TrustedHostMiddleware, allowed_hosts=["localhost", "127.0.0.1", "testserver"]
)


@app.middleware("http")
async def local(request, call_next):
    if request.headers.get("sec-fetch-site") == "cross-site":
        return Response(status_code=403)
    return await call_next(request)


@app.get("/api/example")
async def example(object3d: bool = False):
    return FileResponse(
        DIST.parents[1] / "tests" / ("teapot.png" if object3d else "portrait.png")
    )


async def read_upload(request: Request):
    data = bytearray()
    async for chunk in request.stream():
        if len(data) + len(chunk) > LIMIT:
            raise HTTPException(413, "Максимальный размер файла — 20 МБ.")
        data.extend(chunk)
    if not data:
        raise HTTPException(400, "Пустой файл")
    return data


@app.post("/api/analyze")
async def analyze(request: Request):
    return app.state.queue.start(data=await read_upload(request))


@app.get("/api/engines")
async def engines():
    from .download_mini import CODE, WEIGHTS

    return {"mini": WEIGHTS.is_file() and CODE.is_dir()}


@app.post("/api/sculpt/{source}/{model}")
async def sculpt(source: str, model: str, request: Request):
    data = await read_upload(request)
    q = app.state.queue
    if "shape" not in q.get(source) or q.get(model).get("mode") != "object":
        raise HTTPException(409, "Нужна готовая объёмная модель.")
    settings = q.get(model)["settings"]
    return q.start(source, settings, data, edit=model)


@app.post("/api/reconstruct/{source}")
async def reconstruct(source: str, settings: Settings):
    if settings.mode != "object":
        raise HTTPException(422, "Выберите объёмный объект.")
    return await relief(source, settings)


@app.post("/api/relief/{source}")
async def relief(source: str, settings: Settings):
    if "shape" not in app.state.queue.get(source):
        raise HTTPException(409, "Сначала завершите анализ фото.")
    return app.state.queue.start(source, settings.model_dump())


@app.post("/api/preset")
async def preset(settings: Settings):
    return settings.model_dump(exclude={"strokes"})


@app.get("/api/jobs/{key}")
async def status(key: str):
    return app.state.queue.get(key)


@app.delete("/api/jobs/{key}")
async def cancel(key: str):
    q = app.state.queue
    if q.get(key)["state"] == "running":
        q.poll(cancel=True)
    return q.get(key)


@app.get("/api/files/{key}/{name}")
async def file(key: str, name: str):
    q = app.state.queue
    if q.get(key)["state"] != "done" or name not in {
        "photo.png",
        "mask.png",
        "depth.png",
        "preview.bin",
        "blank.bin",
        "letters.png",
        "narrow.bin",
        "model.stl",
        "height.png",
        "ascii.stl",
        "model.obj",
    }:
        raise HTTPException(404)
    path = q.root / key / name
    if name in {"ascii.stl", "model.obj"} and (path.parent / "model.stl").is_file():
        from .stream import text_mesh

        return StreamingResponse(
            text_mesh(path.parent, name),
            media_type="application/octet-stream",
            headers={
                "Content-Disposition": f'attachment; filename="ReliefForge-mm-{name}"'
            },
        )
    if not path.is_file():
        raise HTTPException(404)
    return FileResponse(
        path,
        filename={
            "model.stl": "ReliefForge-mm.stl",
            "height.png": "ReliefForge-height16.png",
        }.get(name),
        headers={"Cache-Control": "no-store"},
    )


if DIST.exists():
    app.mount("/", StaticFiles(directory=DIST, html=True))
