"""Loopback only. No directory mounts over a workspace, no arbitrary file paths."""

import json
import re
from pathlib import Path

from starlette.applications import Starlette
from starlette.concurrency import run_in_threadpool
from starlette.responses import FileResponse, JSONResponse
from starlette.routing import Route

from .. import WORKFLOW, __version__
from ..engine.pipeline import SOURCE
from ..engine.rigging.material_motion import MATERIALS
from . import store as db
from .inspection import ARTIFACTS, geometry, inspect, layer_file
from .production import submit
from .requirements import capabilities
from .store import Problem, check

STATIC = Path(__file__).resolve().parents[1] / "web"
MAX = 24 * 1024 * 1024


def model_revision(request):
    model = db.get(request.path_params["pid"])
    rev = db.revision(model, request.path_params["rid"])
    return model, rev


def static(request):
    name = request.path_params.get("name", "index.html")
    check(
        re.fullmatch(r"[\w-]+\.(?:html|css|js|svg|woff2)", name) and (STATIC / name).is_file(),
        "not_found",
        404,
    )
    return FileResponse(STATIC / name)


def index(request):
    def latest_native(model):
        for r in reversed(model["revisions"]):
            if (
                r["state"] in ("ready", "needs_review")
                and (db.job(r["id"]) / "qa/native-view/cubism-view.json").is_file()
            ):
                return {k: r.get(k) for k in ("id", "number", "workflow")}
        return None

    keys = ("id", "name", "head", "approved", "updated", "mode", "profile")
    return JSONResponse(
        dict(
            workflow=WORKFLOW,
            version=__version__,
            capabilities=capabilities(),
            materials=list(MATERIALS),
            models=[dict({k: m[k] for k in keys}, native=latest_native(m)) for m in db.projects()],
        )
    )


def model(request):
    return JSONResponse(db.get(request.path_params["pid"]))


def detail(request):
    m, r = model_revision(request)
    return JSONResponse(inspect(m, r["id"]))


def media(request):
    _, rev = model_revision(request)
    check(rev["state"] not in ("working", "failed"), "unfinished", 409)
    root = db.job(rev["id"])
    kind = request.path_params["kind"]
    key = request.query_params.get("id")
    filename = None
    if kind == "preview":
        path = root / "preview.png"
    elif kind == "geometry":
        path = geometry(rev)
    elif kind in ("layer", "plate"):
        check((root / SOURCE).is_dir() and key, "not_found", 404)
        _, path = layer_file(root, key)
        if kind == "plate":
            filename = key + ".png"
    elif kind in ARTIFACTS:
        path = root / ARTIFACTS[kind]
        filename = f"v{rev['number']}-{path.name}"
    else:
        raise Problem("not_found", 404)
    check(path.is_file() and path.resolve().is_relative_to(root.resolve()), "not_found", 404)
    return FileResponse(path, filename=filename)


def native(request):
    _, rev = model_revision(request)
    name = request.path_params["file"]
    check(rev["state"] in ("ready", "needs_review"), "not_found", 404)
    check(
        name
        in {
            "index.html",
            "viewer.js",
            "viewer.css",
            "structure.js",
            "cubism-view.json",
            "sdk/core.js",
            "sdk/framework.js",
        }
        or re.fullmatch(r"model/[a-zA-Z0-9_.-]+\.(?:json|moc3|png)", name),
        "not_found",
        404,
    )
    folder = db.job(rev["id"]) / "qa/native-view"
    path = folder / name
    check(path.resolve().is_relative_to(folder.resolve()) and path.is_file(), "not_found", 404)
    return FileResponse(path)


def mutate(params, body, file):
    check(isinstance(body, dict))
    if "rid" in params:
        return db.review(
            params["pid"],
            params["rid"],
            body.get("action"),
            body.get("author"),
            layer=body.get("layer"),
            body=body.get("body", ""),
            thread=body.get("thread"),
            expected=body.get("expected"),
        )
    kind = body.get("kind")
    check(kind in {"upload", "draw", "cut", "auto", "build", "restore", "material", "replace"})
    if kind in ("replace", "upload"):
        check(file is not None, "bad_image")
    if not params:
        check(kind in ("upload", "draw"))
        if kind == "draw":
            check(body.get("consent") is True, "consent")
            check(capabilities()["images"], "no_images")
            db.text(body.get("prompt"), 8000)
        else:
            import io

            from .production import normalize

            normalize(file, io.BytesIO())
            file.seek(0)
        pid = db.new(
            body.get("name"), body.get("mode", "half_body"), body.get("profile", "dancer")
        )["id"]
    else:
        pid = params["pid"]
    rev = submit(
        pid,
        body.get("expected"),
        kind,
        base=body.get("base"),
        author=body.get("author", "Studio"),
        note=body.get("note", ""),
        file=file,
        layer=body.get("layer"),
        material=body.get("material"),
        prompt=body.get("prompt", ""),
        consent=body.get("consent") is True,
        background=True,
    )
    return dict(id=pid, revision=rev["id"])


async def command(request):
    if request.headers.get("content-type", "").startswith("multipart/form-data"):
        async with request.form(max_files=1, max_fields=1, max_part_size=64 * 1024) as form:
            upload = form.get("art")
            check(upload and hasattr(upload, "file") and upload.size <= MAX, "bad_image")
            return JSONResponse(
                await run_in_threadpool(
                    mutate, request.path_params, json.loads(form["data"]), upload.file
                )
            )
    return JSONResponse(
        await run_in_threadpool(mutate, request.path_params, await request.json(), None)
    )


async def error(_, exc):
    return JSONResponse(
        {"error": getattr(exc, "code", "invalid")}, status_code=getattr(exc, "status", 400)
    )


BASE = "/api/models/{pid}/revisions/{rid}"
app = Starlette(
    routes=[
        Route("/", static),
        Route("/ui/{name}", static),
        Route("/api", index),
        Route("/api/models", command, methods=["POST"]),
        Route("/api/models/{pid}", model),
        Route("/api/models/{pid}/revisions", command, methods=["POST"]),
        Route(BASE, detail),
        Route(BASE + "/review", command, methods=["POST"]),
        Route(BASE + "/native/{file:path}", native),
        Route(BASE + "/{kind}", media),
    ],
    exception_handlers={cls: error for cls in (Problem, TypeError, ValueError, KeyError, OSError)},
)


class LocalOnly:
    """Block DNS rebinding, foreign frames and cross-site writes even without CORS."""

    def __init__(self, app):
        self.app = app

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http":
            return await self.app(scope, receive, send)
        h = dict(scope["headers"])
        host = h.get(b"host", b"")
        origin = h.get(b"origin")
        forbidden = (
            not re.fullmatch(rb"(?:127\.0\.0\.1|localhost)(?::[0-9]{1,5})?", host)
            or (origin is not None and origin != b"http://" + host)
            or h.get(b"sec-fetch-site", b"none") not in (b"none", b"same-origin")
        )
        if scope["method"] == "POST":
            size = h.get(b"content-length", b"")
            forbidden |= (
                h.get(b"x-kinurig") != b"1"
                or not size.isdigit()
                or len(size) > 9
                or int(size) > MAX
            )
        if forbidden:
            return await JSONResponse({"error": "forbidden"}, 403)(scope, receive, send)

        async def secure(message):
            if message["type"] == "http.response.start":
                native = "/native/" in scope["path"]
                policy = "default-src 'self'; base-uri 'none'; object-src 'none'; frame-ancestors 'self'; style-src 'self' 'unsafe-inline'; img-src 'self' blob: data:; script-src 'self'"
                if native:
                    policy += " 'wasm-unsafe-eval'"
                message["headers"].extend(
                    [
                        (b"content-security-policy", policy.encode()),
                        (b"x-content-type-options", b"nosniff"),
                        (b"referrer-policy", b"no-referrer"),
                        (b"cross-origin-resource-policy", b"same-origin"),
                        (b"cache-control", b"no-store"),
                    ]
                )
            await send(message)

        return await self.app(scope, receive, secure)


app.add_middleware(LocalOnly)
