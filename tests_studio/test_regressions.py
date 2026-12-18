from __future__ import annotations

import asyncio
import os
from pathlib import Path
import subprocess
import sys
import threading
import time
from typing import Any, Iterator

from PIL import Image
import pytest
import torch
import torchvision

import app
from dust_app import policy
from dust_app.domain import (
    ExecutionRequest,
    GenerationReceipt,
    GenerationRequest,
    HeaderSpec,
)
from dust_app.engine import (
    DEFAULT_HF_CACHE,
    REQUIRED_KERNEL_CACHES,
    DustEngine,
)
from dust_app.executor import execute_program


def test_reg01_cuda_torchvision_triton_and_blender_pins() -> None:
    boxes = torch.tensor([[0.0, 0.0, 10.0, 10.0], [1.0, 1.0, 9.0, 9.0]])
    scores = torch.tensor([0.9, 0.8])
    kept = torchvision.ops.nms(boxes, scores, 0.5)
    assert kept.tolist() == [0]
    if sys.platform == "win32" or torch.cuda.is_available():
        import triton

        assert triton.__version__.startswith("3.")


def test_reg02_early_hf_home_and_all_four_kernel_caches() -> None:
    assert set(REQUIRED_KERNEL_CACHES) == {
        "kernels--kernels-community--fla",
        "kernels--kernels-community--mamba-ssm",
        "kernels--kernels-community--activation",
        "kernels--kernels-community--einops",
    }
    clean_env = {k: v for k, v in os.environ.items() if not k.startswith("HF_")}
    proc = subprocess.run(
        [
            sys.executable,
            "-c",
            "import app, huggingface_hub.constants as c; print(c.HF_HUB_CACHE)",
        ],
        cwd=str(Path(app.__file__).resolve().parent),
        env=clean_env,
        capture_output=True,
        text=True,
        check=True,
    )
    assert Path(proc.stdout.strip()).resolve() == (DEFAULT_HF_CACHE / "hub").resolve()


def test_reg03_and_reg04_numpy_submodules_and_helper_classes(tmp_path: Path) -> None:
    code = """
import numpy.random
import numpy.linalg
from numpy.linalg import norm
import sand3d as s3d

class FrameDims:
    def __init__(self, r: float, h: float) -> None:
        self.r = r
        self.h = h

    def __repr__(self) -> str:
        return f"FrameDims({self.r}, {self.h})"

def make_cap():
    rng = numpy.random.default_rng(3)
    d = FrameDims(float(norm([6.0, 8.0])) + float(rng.uniform(0.1, 0.2)), 14.0)
    part = s3d.cylinder("cap", d.r, d.h)
    s3d.material(part, "ceramic")
    return part
"""
    assert policy.detect_form(code) == "parts"
    res = execute_program(ExecutionRequest(code=code, form="auto"), output_dir=tmp_path)
    assert res.ok, f"worker failed: {res.error}\n{res.stderr}"
    assert res.glb_path is not None and res.glb_path.exists()


def test_reg05_gradio_port_zero_normalizes_to_none() -> None:
    assert app.normalize_server_port(0) is None
    assert app.normalize_server_port(7860) == 7860


class _DummyTokenizer:
    def decode(self, token_ids: Any, **kwargs: Any) -> str:
        return "import sand3d as s3d\n"

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        return [1, 2, 3]


class _DummyProcessor:
    def __init__(self) -> None:
        self.tokenizer = _DummyTokenizer()

    def __call__(self, **kwargs: Any) -> dict[str, torch.Tensor]:
        return {"input_ids": torch.tensor([[10, 11, 12]], dtype=torch.long)}


class _DummyGenConfig:
    eos_token_id = [248046, 248044]


def test_reg06_no_stream_hang_when_model_generate_raises(monkeypatch) -> None:
    class CrashingModel:
        generation_config = _DummyGenConfig()

        def parameters(self):
            yield torch.zeros(1)

        def generate(self, **kwargs: Any) -> Any:
            raise RuntimeError("simulated CUDA kernel failure before streamer.end")

    engine = DustEngine()
    monkeypatch.setattr(
        engine,
        "_ensure_loaded_unlocked",
        lambda prec: (CrashingModel(), _DummyProcessor(), "dummy"),
    )
    req = GenerationRequest(mode="text", header=HeaderSpec(), text="A cube")

    result_box: list[BaseException] = []

    def _consume() -> None:
        try:
            for _ in engine.stream_generate(req, precision="nf4"):
                pass
        except BaseException as exc:
            result_box.append(exc)

    consumer = threading.Thread(target=_consume, daemon=True)
    consumer.start()
    consumer.join(timeout=2.0)
    assert not consumer.is_alive(), "stream_generate deadlocked when model.generate raised!"
    assert len(result_box) == 1
    assert "simulated CUDA kernel failure" in str(result_box[0])
    assert not engine._lock.locked()


def test_reg07_no_orphan_gpu_worker_on_stream_cancel(monkeypatch) -> None:
    worker_started = threading.Event()
    worker_still_running = threading.Event()

    class SlowSteppingModel:
        generation_config = _DummyGenConfig()

        def parameters(self):
            yield torch.zeros(1)

        def generate(self, **kwargs: Any) -> Any:
            streamer = kwargs["streamer"]
            stopping = kwargs.get("stopping_criteria")
            input_ids = kwargs["input_ids"]
            streamer.put(input_ids)
            worker_started.set()
            worker_still_running.set()
            try:
                for step in range(80):
                    time.sleep(0.03)
                    next_tok = torch.tensor([[100 + step]], dtype=torch.long)
                    streamer.put(next_tok)
                    input_ids = torch.cat([input_ids, next_tok], dim=-1)
                    if stopping is not None and bool(stopping(input_ids, None)):
                        break
            finally:
                streamer.end()
                worker_still_running.clear()
            return input_ids

    engine = DustEngine()
    monkeypatch.setattr(
        engine,
        "_ensure_loaded_unlocked",
        lambda prec: (SlowSteppingModel(), _DummyProcessor(), "dummy"),
    )
    req = GenerationRequest(mode="text", header=HeaderSpec(), text="A tower")
    gen = engine.stream_generate(req, precision="nf4")
    first_chunk, first_rec = next(gen)
    assert first_rec is None
    assert worker_started.is_set()

    gen.close()
    assert not worker_still_running.is_set(), "GPU worker remained active after gen.close()!"
    assert not engine._lock.locked(), "Engine lock remained held after gen.close()!"


def test_reg08_dynamic_auto_precision_no_cpu_disk_offload_and_failed_load_cleanup(
    monkeypatch,
) -> None:
    import dust_app.engine as eng_mod

    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(
        torch.cuda,
        "mem_get_info",
        lambda: (int(13.0 * 1024**3), int(24.0 * 1024**3)),
    )
    assert eng_mod.resolve_precision("auto") == "nf4"

    engine = DustEngine()
    with pytest.raises(RuntimeError, match="bf16"):
        engine._ensure_loaded_unlocked("bf16")

    unload_calls: list[int] = []
    orig_unload = engine._unload_unlocked

    def _tracked_unload() -> str:
        unload_calls.append(1)
        return orig_unload()

    monkeypatch.setattr(engine, "_unload_unlocked", _tracked_unload)

    import transformers

    seen_kwargs: dict[str, Any] = {}

    def _failing_from_pretrained(source: str, **kwargs: Any) -> Any:
        seen_kwargs.update(kwargs)
        raise RuntimeError("simulated mid-load OOM")

    monkeypatch.setattr(
        transformers.AutoProcessor,
        "from_pretrained",
        lambda *a, **kw: _DummyProcessor(),
    )
    monkeypatch.setattr(
        transformers.Qwen3_5ForConditionalGeneration,
        "from_pretrained",
        _failing_from_pretrained,
    )

    with pytest.raises(RuntimeError, match="simulated mid-load OOM"):
        engine._ensure_loaded_unlocked("nf4")

    assert seen_kwargs.get("device_map") == {"": 0}, (
        f"Expected explicit GPU device_map={{'': 0}} instead of {seen_kwargs.get('device_map')!r}"
    )
    assert len(unload_calls) >= 1, "Failed model load did not run _unload_unlocked cleanup!"


def _run_stub_text_generation(code: str) -> tuple[Any, str, Any, Any, str]:
    class FixedCodeEngine(DustEngine):
        def stream_generate(
            self,
            req: GenerationRequest,
            precision: Any = None,
        ) -> Iterator[tuple[str, GenerationReceipt | None]]:
            rec = GenerationReceipt(
                model_id="stub",
                precision="nf4",
                header_json=req.header.to_json(),
                mode=req.mode,
                num_views=0,
                prompt_tokens=10,
                completion_tokens=30,
                elapsed_s=0.1,
                temperature=0.0,
                seed=0,
            )
            yield code, rec

    demo = app.build_app(engine=FixedCodeEngine())
    fn_by_name = {fn.fn.__name__: fn.fn for fn in demo.fns.values() if fn.fn is not None}
    events = list(
        fn_by_name["on_generate_text"](
            "Broken",
            "auto",
            "parts",
            False,
            0.0,
            0,
            1024,
            "auto",
            150,
            -50,
            -50,
            0,
            50,
            50,
            100,
            True,
            60.0,
        )
    )
    return events[-1]


def test_reg09_missed_boolean_falls_back_to_soft_build_and_keeps_model() -> None:
    bad_boolean_code = (
        "import sand3d as s3d\n"
        "def broken_part():\n"
        "    base = s3d.box('base', 20, 20, 20)\n"
        "    tool = s3d.box('tool', 5, 5, 5)\n"
        "    s3d.at(tool, x=300)\n"
        "    return s3d.cut(base, tool)\n"
    )
    glb_out, code_out, dl_glb, dl_py, summary = _run_stub_text_generation(bad_boolean_code)
    assert glb_out is not None and Path(glb_out).exists(), (
        "A missed boolean must not discard the whole model"
    )
    assert dl_glb == glb_out
    assert "def broken_part():" in code_out
    assert dl_py is not None and Path(dl_py).exists()
    assert "Build OK" in summary
    assert "Warning" in summary and "NothingCut" in summary


def test_reg19_non_boolean_failure_still_preserves_editable_code_and_py_download() -> None:
    crashing_code = (
        "import sand3d as s3d\n"
        "def broken_part():\n"
        "    ratio = 1 / 0\n"
        "    return s3d.box('b', 10, 10, 10)\n"
    )
    glb_out, code_out, dl_glb, dl_py, summary = _run_stub_text_generation(crashing_code)
    assert glb_out is None
    assert dl_glb is None
    assert "def broken_part():" in code_out
    assert dl_py is not None and Path(dl_py).exists(), (
        "Failed build should still save .py file so user can inspect/download generated code"
    )
    assert "Build FAILED" in summary and "ZeroDivisionError" in summary


def test_reg10_all_gradio_endpoints_via_process_api() -> None:
    class GoodEngine(DustEngine):
        def stream_generate(
            self,
            req: GenerationRequest,
            precision: Any = None,
        ) -> Iterator[tuple[str, GenerationReceipt | None]]:
            resolved = "nf4" if precision in (None, "auto") else precision
            code = "import sand3d as s3d\ndef f():\n    return s3d.box('b', 20, 20, 20)\n"
            yield code[:16], None
            yield code, GenerationReceipt(
                model_id="stub",
                precision=resolved,
                header_json=req.header.to_json(),
                mode=req.mode,
                num_views=0 if req.views is None else len(req.views.images),
                prompt_tokens=15,
                completion_tokens=22,
                elapsed_s=0.1,
                temperature=req.temperature,
                seed=req.seed,
            )

    async def _exercise() -> None:
        demo = app.build_app(engine=GoodEngine())
        demo.allowed_paths = [str(app.DEFAULT_OUTPUT_DIR)]
        demo.queue()

        async def _call(idx: int, inputs: list[Any]) -> list[Any]:
            res = await demo.process_api(block_fn=idx, inputs=inputs, state=None)
            last_data = res["data"]
            it = res.get("iterator")
            while it is not None:
                res = await demo.process_api(
                    block_fn=idx, inputs=inputs, state=None, iterator=it
                )
                it = res.get("iterator")
                if it is not None or any(x is not None for x in res["data"]):
                    last_data = res["data"]
            return last_data

        fn_idx = {fn.fn.__name__: i for i, fn in demo.fns.items() if fn.fn is not None}
        for mode in ("auto", "largest_dimension", "bbox"):
            upd = await _call(fn_idx["on_size_mode_change"], [mode])
            assert len(upd) == 2

        img = Image.new("RGBA", (64, 64), (200, 100, 50, 255))
        tmp_img = app.DEFAULT_OUTPUT_DIR / "reg10_input.png"
        app.DEFAULT_OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
        img.save(tmp_img)
        img_payload = {"path": str(tmp_img)}

        shared = ["auto", "parts", False, 0.0, 0, 1024, "auto", 150, -50, -50, 0, 50, 50, 100, True, 60]

        out_text = await _call(fn_idx["on_generate_text"], ["A cube", *shared])
        assert out_text[0] is not None and "Build OK" in out_text[4]

        out_single = await _call(
            fn_idx["on_generate_single_image"], [img_payload, True, "", *shared]
        )
        assert out_single[0] is not None and "Build OK" in out_single[4]

        out_multi = await _call(
            fn_idx["on_generate_multi_image"],
            [img_payload, img_payload, None, None, False, True, "7", "", *shared],
        )
        assert out_multi[0] is not None and "Build OK" in out_multi[4]

        out_rebuild = await _call(
            fn_idx["on_rebuild_code"],
            ["import sand3d as s3d\ns3d.sphere('s', 12)\n", True, 60],
        )
        assert out_rebuild[0] is not None and "Build OK" in out_rebuild[4]

        out_present = await _call(fn_idx["present_model3d"], [out_rebuild[0]])
        assert out_present[0] is not None

        out_unload = await _call(fn_idx["on_unload_model"], [])
        assert "unloaded" in out_unload[0].lower()

    asyncio.run(_exercise())


def test_reg11_single_load_in_place_kernelize_never_reloads_weights(monkeypatch) -> None:
    import transformers

    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(
        torch.cuda,
        "mem_get_info",
        lambda: (int(22.0 * 1024**3), int(24.0 * 1024**3)),
    )

    load_count = 0

    class FakeLoadedModel:
        def set_use_kernels(self, *args: Any, **kwargs: Any) -> None:
            raise ValueError(
                "Version 7 of 'kernels-community/mamba-ssm' is not available in the local cache"
            )

        def eval(self) -> "FakeLoadedModel":
            return self

    def _counted_from_pretrained(source: str, **kwargs: Any) -> FakeLoadedModel:
        nonlocal load_count
        load_count += 1
        assert kwargs.get("use_kernels") is False
        return FakeLoadedModel()

    monkeypatch.setattr(
        transformers.AutoProcessor,
        "from_pretrained",
        lambda *a, **kw: _DummyProcessor(),
    )
    monkeypatch.setattr(
        transformers.Qwen3_5ForConditionalGeneration,
        "from_pretrained",
        _counted_from_pretrained,
    )

    engine = DustEngine()
    model, _, _ = engine._ensure_loaded_unlocked("nf4")
    assert isinstance(model, FakeLoadedModel)
    assert load_count == 1, f"Expected single weight load, got {load_count}"


def test_reg12_usable_vram_counts_pytorch_cached_pool(monkeypatch) -> None:
    from types import SimpleNamespace
    import psutil
    import dust_app.engine as eng_mod

    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(
        psutil,
        "virtual_memory",
        lambda: SimpleNamespace(available=int(24.0 * 1024**3)),
    )
    monkeypatch.setattr(
        torch.cuda,
        "mem_get_info",
        lambda: (int(2.9 * 1024**3), int(24.0 * 1024**3)),
    )
    monkeypatch.setattr(torch.cuda, "memory_reserved", lambda: int(19.5 * 1024**3))
    monkeypatch.setattr(torch.cuda, "memory_allocated", lambda: int(8.1 * 1024**2))

    usable_b, total_b = eng_mod.usable_vram_bytes()
    assert usable_b / (1024**3) > 22.0
    assert total_b == int(24.0 * 1024**3)
    assert eng_mod.resolve_precision("auto") == "bf16"


def test_reg13_model3d_updated_only_by_non_generator_handler() -> None:
    import inspect

    demo = app.build_app(engine=DustEngine())
    config = demo.get_config_file()
    model3d_ids = {
        c["id"] for c in config.get("components", []) if c.get("type") == "model3d"
    }
    assert len(model3d_ids) == 1
    viewer_id = next(iter(model3d_ids))

    targeting_deps = [
        (idx, dep)
        for idx, dep in enumerate(config.get("dependencies", []))
        if viewer_id in dep.get("outputs", [])
    ]
    assert len(targeting_deps) >= 4, (
        f"Expected all 4 generation/rebuild flows to update Model3D, found {len(targeting_deps)}"
    )
    for idx, _dep in targeting_deps:
        block_fn = demo.fns[idx].fn
        assert not inspect.isgeneratorfunction(block_fn), (
            f"Dependency {idx} ({block_fn.__name__}) feeding Model3D must not be a generator "
            "or Gradio 6 process_generating+process_completed cancels lazy Canvas3D import"
        )


def test_reg14_auto_precision_keeps_resident_model_without_reload(monkeypatch) -> None:
    from types import SimpleNamespace
    import psutil
    import transformers

    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(
        psutil,
        "virtual_memory",
        lambda: SimpleNamespace(available=int(24.0 * 1024**3)),
    )
    free_gib = 22.5
    monkeypatch.setattr(
        torch.cuda,
        "mem_get_info",
        lambda: (int(free_gib * 1024**3), int(24.0 * 1024**3)),
    )
    monkeypatch.setattr(torch.cuda, "memory_reserved", lambda: 0)
    monkeypatch.setattr(torch.cuda, "memory_allocated", lambda: 0)

    loads: list[str] = []

    class ResidentFakeModel:
        generation_config = _DummyGenConfig()

        def set_use_kernels(self, *args: Any, **kwargs: Any) -> None:
            return None

        def eval(self) -> "ResidentFakeModel":
            return self

        def parameters(self):
            yield torch.zeros(1)

        def generate(self, **kwargs: Any) -> Any:
            streamer = kwargs.get("streamer")
            input_ids = kwargs["input_ids"]
            tok = torch.tensor([[101, 102]], dtype=torch.long)
            if streamer is not None:
                streamer.put(input_ids)
                streamer.put(tok)
                streamer.end()
            return torch.cat([input_ids, tok], dim=-1)

    def _fake_from_pretrained(source: str, **kwargs: Any) -> ResidentFakeModel:
        nonlocal free_gib
        prec = "nf4" if "quantization_config" in kwargs else "bf16"
        loads.append(prec)
        free_gib = 5.4 if prec == "bf16" else 16.0
        return ResidentFakeModel()

    monkeypatch.setattr(
        transformers.AutoProcessor,
        "from_pretrained",
        lambda *a, **kw: _DummyProcessor(),
    )
    monkeypatch.setattr(
        transformers.Qwen3_5ForConditionalGeneration,
        "from_pretrained",
        _fake_from_pretrained,
    )

    engine = DustEngine()
    req = GenerationRequest(mode="text", header=HeaderSpec(), text="A mug")

    events_1 = list(engine.stream_generate(req, precision="auto"))
    assert events_1[-1][1] is not None
    assert events_1[-1][1].precision == "bf16"
    assert loads == ["bf16"]

    assert engine.resolve_target_precision("auto") == "bf16"
    events_2 = list(engine.stream_generate(req, precision="auto"))
    assert events_2[-1][1] is not None
    assert events_2[-1][1].precision == "bf16"
    assert loads == ["bf16"], f"Expected resident bf16 model to stay loaded, got loads={loads}"


def test_reg15_logger_does_not_propagate_duplicate_records() -> None:
    logger = app._configure_logging()
    assert logger.propagate is False


def test_reg16_setup_and_startup_scripts_and_requirements_contract() -> None:
    root = Path(app.__file__).resolve().parent
    for script_name in (
        "setup.bat",
        "setup.ps1",
        "setup.sh",
        "start.bat",
        "start.ps1",
        "start.sh",
        "run.bat",
        "requirements.txt",
    ):
        assert (root / script_name).exists(), f"Missing {script_name}"

    for sh_name in ("setup.sh", "start.sh"):
        raw = (root / sh_name).read_bytes()
        assert b"\r\n" not in raw, f"{sh_name} must use LF line endings for bash portability"
        assert raw.startswith(b"#!/usr/bin/env bash\n")

    for launcher_name in ("start.bat", "start.ps1", "start.sh"):
        text = (root / launcher_name).read_text(encoding="utf-8")
        assert "--inbrowser" in text, f"{launcher_name} must launch app.py with --inbrowser"

    req_text = (root / "requirements.txt").read_text(encoding="utf-8")
    assert "psutil==" in req_text
    assert 'sys_platform == "win32"' in req_text
    assert 'sys_platform == "darwin"' in req_text


def test_reg18_allocator_config_never_uses_max_split_size_fragmentation() -> None:
    root = Path(app.__file__).resolve().parent
    offenders = [
        name
        for name in ("app.py", "dust_app/engine.py", "start.bat", "start.ps1", "start.sh")
        if "max_split_size_mb" in (root / name).read_text(encoding="utf-8")
    ]
    assert not offenders, (
        f"max_split_size_mb doubled reserved VRAM (35.2 GiB vs 17.6 GiB allocated) "
        f"and spilled 13.9 GiB to system RAM at 1.2 tok/s: {offenders}"
    )
    proc = subprocess.run(
        [sys.executable, "-c", "import app, os; print(os.environ.get('PYTORCH_CUDA_ALLOC_CONF', ''))"],
        cwd=str(root),
        env={k: v for k, v in os.environ.items() if k != "PYTORCH_CUDA_ALLOC_CONF"},
        capture_output=True,
        text=True,
        check=True,
    )
    assert "max_split_size_mb" not in proc.stdout


def test_reg17_universal_save_as_dialog_for_all_downloads(tmp_path: Path) -> None:
    import base64
    import json
    from fastapi.testclient import TestClient
    from gradio.routes import App
    from dust_app import save_dialog

    assert save_dialog.sanitize_suggested_filename("file.py") == "sand3d_program.py"
    assert save_dialog.sanitize_suggested_filename("../../mug_v1.glb") == "mug_v1.glb"

    allowed_dir = tmp_path / "allowed"
    allowed_dir.mkdir()
    outside_dir = tmp_path / "outside"
    outside_dir.mkdir()

    glb_src = allowed_dir / "sample_mesh.glb"
    glb_bytes = b"glTF\x02\x00\x00\x00\x14\x00\x00\x00JSON{}"
    glb_src.write_bytes(glb_bytes)

    secret_src = outside_dir / "secret.txt"
    secret_src.write_text("forbidden", encoding="utf-8")

    encoded_good = f"http://127.0.0.1:7860/gradio_api/file={glb_src}"
    encoded_evil = f"http://127.0.0.1:7860/gradio_api/file={secret_src}"
    assert save_dialog.resolve_allowed_local_source(encoded_good, [allowed_dir]) == glb_src.resolve()
    assert save_dialog.resolve_allowed_local_source(encoded_evil, [allowed_dir]) is None

    picked_targets: list[tuple[str, Path]] = []
    dest_dir = tmp_path / "chosen_folder"

    def _fake_picker(suggested: str, initial_dir: Path) -> Path | None:
        picked_targets.append((suggested, initial_dir))
        if suggested.startswith("cancel_"):
            return None
        return dest_dir / suggested

    demo = app.build_app(
        engine=DustEngine(),
        save_picker=_fake_picker,
        extra_allowed_save_roots=[allowed_dir],
    )
    cfg = demo.get_config_file()
    dep_js_list = [d.get("js") or "" for d in cfg.get("dependencies", [])]
    combined_js = "\n".join(dep_js_list)
    for required_token in (
        "model3d-download-link",
        "/gradio_api/file=",
        "blob:",
        "showSaveFilePicker",
        "/gradio_api/run/save_file_as",
    ):
        assert required_token in combined_js, f"Missing {required_token} in Save-As interceptor JS"

    demo.queue()
    fastapi_app = App.create_app(demo)
    with TestClient(fastapi_app) as client:
        req_glb = json.dumps(
            {
                "suggested_name": "exported_mug.glb",
                "file_url": encoded_good,
                "content_b64": None,
            }
        )
        r_glb = client.post("/gradio_api/run/save_file_as", json={"data": [req_glb]})
        assert r_glb.status_code == 200
        res_glb = json.loads(r_glb.json()["data"][0])
        assert res_glb["status"] == "saved"
        assert (dest_dir / "exported_mug.glb").read_bytes() == glb_bytes

        py_code = b"import sand3d as s3d\ns3d.box('b', 10, 10, 10)\n"
        req_blob_py = json.dumps(
            {
                "suggested_name": "file.py",
                "file_url": None,
                "content_b64": base64.b64encode(py_code).decode("ascii"),
            }
        )
        r_py = client.post("/gradio_api/run/save_file_as", json={"data": [req_blob_py]})
        assert r_py.status_code == 200
        res_py = json.loads(r_py.json()["data"][0])
        assert res_py["status"] == "saved"
        assert (dest_dir / "sand3d_program.py").read_bytes() == py_code

        req_cancel = json.dumps(
            {
                "suggested_name": "cancel_me.glb",
                "file_url": encoded_good,
                "content_b64": None,
            }
        )
        r_cancel = client.post("/gradio_api/run/save_file_as", json={"data": [req_cancel]})
        assert r_cancel.status_code == 200
        res_cancel = json.loads(r_cancel.json()["data"][0])
        assert res_cancel["status"] == "cancelled"
        assert not (dest_dir / "cancel_me.glb").exists()

        req_evil = json.dumps(
            {
                "suggested_name": "stolen.txt",
                "file_url": encoded_evil,
                "content_b64": None,
            }
        )
        r_evil = client.post("/gradio_api/run/save_file_as", json={"data": [req_evil]})
        assert r_evil.status_code == 200
        res_evil = json.loads(r_evil.json()["data"][0])
        assert res_evil["status"] == "error"
        assert not (dest_dir / "stolen.txt").exists()

    assert len(picked_targets) == 3

    if sys.platform == "win32":
        import ctypes

        seen_hwnds: list[int] = []

        def _close_win32_dialog() -> None:
            u32 = ctypes.windll.user32
            deadline = time.monotonic() + 5.0
            while time.monotonic() < deadline:
                hwnd = int(u32.FindWindowW("#32770", save_dialog.SAVE_DIALOG_TITLE))
                if hwnd:
                    seen_hwnds.append(hwnd)
                    u32.PostMessageW(hwnd, 0x0010, 0, 0)
                    return
                time.sleep(0.04)

        closer = threading.Thread(target=_close_win32_dialog, daemon=True)
        closer.start()
        chosen = save_dialog.open_native_save_dialog("live_dialog_probe.glb", tmp_path)
        closer.join(timeout=5.0)
        assert chosen is None
        assert len(seen_hwnds) == 1, "Expected native Win32 Save-As dialog (#32770) to open"
