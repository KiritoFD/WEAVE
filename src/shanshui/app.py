"""Interactive 512x512 Shan-shui style-transfer web studio backed by ShanshuiEngine (FastAPI)."""
from __future__ import annotations

import argparse
import base64
import io
from pathlib import Path

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import HTMLResponse, JSONResponse, Response
from PIL import Image
import uvicorn

from src.shanshui import REPO
from src.shanshui.infer import ShanshuiEngine, compute_pcore_params

_STUDIO_HTML_PATH = Path(__file__).resolve().with_name("studio.html")
_BG_CANDIDATES = (
    "Shanshui/Chinese_art_dataset/style_images/shuimo6.jpeg",
    "Shanshui/Chinese_art_dataset/style_images/fuchun3_3.jpg",
    "Shanshui/Chinese_art_dataset/style_images/shuimo7.jpg",
)


def _render_bg_painting_jpeg() -> bytes | None:
    """Load and resize a panoramic Shan-shui painting for subtle UI backdrop caching."""
    src_path = next((REPO / rel for rel in _BG_CANDIDATES if (REPO / rel).is_file()), None)
    if src_path is None:
        return None
    with Image.open(src_path) as im:
        rgb = im.convert("RGB")
        w, h = rgb.size
        if w > 1920:
            nh = max(1, int(round(h * (1920 / w))))
            rgb = rgb.resize((1920, nh), Image.Resampling.LANCZOS)
        buf = io.BytesIO()
        rgb.save(buf, format="JPEG", quality=85, optimize=True)
        return buf.getvalue()


def create_app(engine: ShanshuiEngine) -> FastAPI:
    """Create FastAPI inference server exposing dynamic preset samples, status, and batch=1 stylization."""
    app = FastAPI(title="WEAVE Shan-shui Studio")
    bg_cache: dict[str, bytes | None] = {"jpeg": _render_bg_painting_jpeg()}

    def _current_preset_map() -> dict[str, Path]:
        return {p["id"]: Path(p["path"]) for p in engine.available_presets()}

    @app.get("/", response_class=HTMLResponse)
    def index() -> Response:
        html = _STUDIO_HTML_PATH.read_text(encoding="utf-8")
        return Response(content=html, media_type="text/html", headers={"Cache-Control": "no-store"})

    @app.get("/api/bg-painting")
    def bg_painting() -> Response:
        raw = bg_cache.get("jpeg")
        if raw is None:
            raw = _render_bg_painting_jpeg()
            bg_cache["jpeg"] = raw
        if raw is None:
            raise HTTPException(status_code=404, detail="Background painting asset unavailable")
        return Response(content=raw, media_type="image/jpeg", headers={"Cache-Control": "public, max-age=3600"})

    @app.get("/api/status")
    def status() -> JSONResponse:
        return JSONResponse(
            {
                "device": engine.device,
                "pcore_name": engine.pcore_name,
                "has_ecore": engine._try_load_ecore(),
                "supports_multistyle": getattr(engine, "supports_multistyle", False),
                "styles": getattr(engine, "styles", ["ink_wash", "light_crimson", "blue_green"]),
                "preset_cache_count": len(getattr(engine, "_preset_cache", {})),
                "cpu_threads": getattr(engine, "cpu_threads", None),
                "tid_slot": engine.tid_slot,
                "resolution": "512x512",
                "default_schedule": compute_pcore_params(0.70),
            },
            headers={"Cache-Control": "no-store"},
        )

    @app.get("/api/presets")
    def presets() -> JSONResponse:
        return JSONResponse(
            [
                {"id": p["id"], "title": p["title"], "note": p["note"], "mtime": p["mtime"]}
                for p in engine.available_presets()
            ],
            headers={"Cache-Control": "no-store"},
        )

    @app.get("/api/preset/{preset_id:path}")
    def get_preset(preset_id: str) -> Response:
        p = _current_preset_map().get(preset_id)
        if p is None or not p.is_file():
            raise HTTPException(status_code=404, detail="Unknown preset")
        with Image.open(p) as im:
            rgb512 = im.convert("RGB").resize((512, 512), Image.Resampling.BICUBIC)
            buf = io.BytesIO()
            rgb512.save(buf, format="PNG")
        return Response(content=buf.getvalue(), media_type="image/png", headers={"Cache-Control": "no-store"})

    @app.post("/api/stylize")
    async def stylize(
        strength: float = Form(0.70),
        mode: str = Form("ep"),
        style: str = Form("ink_wash"),
        ink_gray: bool = Form(False),
        lambda_val: float | None = Form(None),
        steps: int = Form(6),
        seed: int = Form(42),
        preset_id: str | None = Form(None),
        image: UploadFile | None = File(None),
    ) -> JSONResponse:
        preset_map = _current_preset_map()
        if image is not None:
            raw = await image.read()
            with Image.open(io.BytesIO(raw)) as pil_in:
                out_img, meta = engine.stylize(
                    pil_in,
                    strength=strength,
                    mode=mode,
                    style=style,
                    ink_gray=ink_gray,
                    lambda_val=lambda_val,
                    steps=steps,
                    seed=seed,
                )
        elif preset_id and engine.has_cached_preset(preset_id):
            out_img, meta = engine.stylize(
                None,
                strength=strength,
                mode=mode,
                style=style,
                ink_gray=ink_gray,
                lambda_val=lambda_val,
                steps=steps,
                seed=seed,
                preset_id=preset_id,
            )
        elif preset_id and preset_id in preset_map:
            with Image.open(preset_map[preset_id]) as pil_in:
                out_img, meta = engine.stylize(
                    pil_in,
                    strength=strength,
                    mode=mode,
                    style=style,
                    ink_gray=ink_gray,
                    lambda_val=lambda_val,
                    steps=steps,
                    seed=seed,
                    preset_id=preset_id,
                )
        else:
            raise HTTPException(status_code=400, detail="Provide either image upload or valid preset_id")
        buf = io.BytesIO()
        out_img.save(buf, format="PNG")
        b64 = base64.b64encode(buf.getvalue()).decode("ascii")
        return JSONResponse({"image_b64": b64, "meta": meta})

    return app


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", default="configs/training/shanshui_p0_3styles_v3.json")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=7865)
    ap.add_argument("--device", default="auto", choices=["auto", "cuda", "cpu"])
    ap.add_argument("--cpu-threads", type=int, default=None)
    ap.add_argument("--build-preset-cache", action="store_true", help="Pre-encode preset scenic images and exit")
    args = ap.parse_args()

    engine = ShanshuiEngine(args.config, device=args.device, cpu_threads=args.cpu_threads)
    if args.build_preset_cache:
        cache_p = engine.build_preset_cache()
        print(f"[Studio] Built preset cache ({len(engine._preset_cache)} presets) -> {cache_p}", flush=True)
        return
    app = create_app(engine)
    print(f"[Studio] Serving Shan-shui Studio at http://{args.host}:{args.port} (device={engine.device}, cache={len(engine._preset_cache)}, config={args.config})", flush=True)
    uvicorn.run(app, host=args.host, port=args.port, log_level="warning")


if __name__ == "__main__":
    main()
