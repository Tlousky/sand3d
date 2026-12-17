from __future__ import annotations

import os
from pathlib import Path
import subprocess
import sys
from typing import Iterator

import gradio as gr

import app
from dust_app.domain import GenerationReceipt, GenerationRequest, PrecisionMode
from dust_app.engine import DEFAULT_HF_CACHE, DustEngine, resolve_model_source


def test_build_app_smoke_does_not_load_model() -> None:
    engine = DustEngine()
    assert not engine.is_loaded

    demo = app.build_app(engine=engine, default_precision="int8")
    assert isinstance(demo, gr.Blocks)
    assert not engine.is_loaded

    config = demo.get_config_file()
    components = config.get("components", [])
    comp_types = {c.get("type") for c in components}
    assert "model3d" in comp_types
    assert "code" in comp_types
    assert "image" in comp_types

    serialized = str(components)
    for expected_label in (
        "Text to 3D",
        "Single Image to 3D",
        "Multi-Image to 3D (2-4 Views)",
        "Rebuild 3D from Edited Code",
        "Unload Model from VRAM",
        "Reference sheet mode",
    ):
        assert expected_label in serialized

    status = engine.unload()
    assert "unloaded" in status.lower()
    assert not engine.is_loaded


def test_resolve_model_source_respects_env(monkeypatch) -> None:
    monkeypatch.setenv("DUST_MODEL_PATH", "E:/custom/dust-9b")
    assert resolve_model_source() == "E:/custom/dust-9b"
    assert resolve_model_source("E:/explicit/path") == "E:/explicit/path"


def test_hf_home_binds_to_project_cache_before_hub_import() -> None:
    clean_env = {k: v for k, v in os.environ.items() if not k.startswith("HF_")}
    probe = (
        "import dust_app.engine, huggingface_hub.constants as c; "
        "print(c.HF_HUB_CACHE)"
    )
    proc = subprocess.run(
        [sys.executable, "-c", probe],
        cwd=str(Path(app.__file__).resolve().parent),
        env=clean_env,
        capture_output=True,
        text=True,
        check=True,
    )
    actual = Path(proc.stdout.strip()).resolve()
    assert actual == (DEFAULT_HF_CACHE / "hub").resolve()


class _StubEngine(DustEngine):
    def stream_generate(
        self,
        req: GenerationRequest,
        precision: PrecisionMode | None = None,
    ) -> Iterator[tuple[str, GenerationReceipt | None]]:
        code = (
            "import sand3d as s3d\n"
            "class Helper:\n"
            "    def __init__(self, r: float) -> None:\n"
            "        self.r = r\n"
            "def part_fn():\n"
            "    h = Helper(15.0)\n"
            "    return s3d.sphere('ball', h.r)\n"
        )
        rec = GenerationReceipt(
            model_id="stub",
            precision=precision or "nf4",
            header_json=req.header.to_json(),
            mode=req.mode,
            num_views=0,
            prompt_tokens=12,
            completion_tokens=24,
            elapsed_s=0.1,
            temperature=req.temperature,
            seed=req.seed,
        )
        yield code[:20], None
        yield code, rec


def test_app_handlers_execute_text_and_rebuild_end_to_end() -> None:
    demo = app.build_app(engine=_StubEngine(), default_precision="nf4")
    fn_by_name = {fn.fn.__name__: fn.fn for fn in demo.fns.values() if fn.fn is not None}

    gen_events = list(
        fn_by_name["on_generate_text"](
            "A small sphere",
            "nf4",
            "parts",
            False,
            0.0,
            0,
            1024,
            "auto",
            100,
            -10,
            -10,
            0,
            10,
            10,
            20,
            True,
            120.0,
        )
    )
    final_glb, final_code, dl_glb, dl_py, summary = gen_events[-1]
    assert final_glb is not None and Path(final_glb).exists()
    assert dl_glb == final_glb
    assert dl_py is not None and Path(dl_py).exists()
    assert "Build OK" in summary

    rebuild_events = list(
        fn_by_name["on_rebuild_code"](final_code, True, 120.0)
    )
    rebuilt_glb, _, _, _, rebuild_summary = rebuild_events[-1]
    assert rebuilt_glb is not None and Path(rebuilt_glb).exists()
    assert "Build OK" in rebuild_summary
