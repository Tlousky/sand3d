from __future__ import annotations

import argparse
import io
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import tokenize

ROOT = Path(__file__).resolve().parent
TESTS_DIR = ROOT / "tests_studio"
os.environ.setdefault("HF_HOME", str(ROOT / ".hf-cache"))
DEFAULT_STATECHART_TS = (
    Path.home()
    / ".gemini"
    / "config"
    / "plugins"
    / "pstack"
    / "skills"
    / "statechart"
    / "scripts"
    / "statechart.ts"
)


def _python_exe() -> str:
    candidates = (
        ROOT / ".venv" / "Scripts" / "python.exe",
        ROOT / ".venv" / "bin" / "python",
    )
    for candidate in candidates:
        if candidate.exists():
            return str(candidate)
    return sys.executable


def _target_python_files() -> list[Path]:
    files = [
        ROOT / "app.py",
        ROOT / "download_model.py",
        ROOT / "verify_all.py",
        *sorted((ROOT / "dust_app").glob("*.py")),
        *sorted(TESTS_DIR.glob("*.py")),
    ]
    return [p for p in files if p.exists()]


def check_zero_comments() -> None:
    targets = _target_python_files()
    violations: list[str] = []
    for path in targets:
        source = path.read_text(encoding="utf-8")
        reader = io.StringIO(source).readline
        for tok in tokenize.generate_tokens(reader):
            if tok.type == tokenize.COMMENT:
                rel = path.relative_to(ROOT)
                violations.append(f"{rel}:{tok.start[0]}:{tok.start[1]}: {tok.string.strip()}")
    if violations:
        detail = "\n".join(violations)
        raise RuntimeError(f"Comment/suppression tokens found:\n{detail}")
    print(f"[OK] Zero-comment tokenize gate passed across {len(targets)} Python files.")


def check_pytest() -> None:
    cmd = [_python_exe(), "-m", "pytest", str(TESTS_DIR), "-v"]
    proc = subprocess.run(cmd, cwd=str(ROOT), check=False)
    if proc.returncode != 0:
        raise RuntimeError(f"pytest failed with exit code {proc.returncode}")
    print("[OK] Full pytest suite passed.")


def check_tla_statechart() -> None:
    node_exe = shutil.which("node")
    script_env = os.environ.get("STATECHART_SCRIPT", "").strip()
    statechart_ts = Path(script_env) if script_env else DEFAULT_STATECHART_TS
    spec_src_dir = TESTS_DIR / "statechart"
    tla_src = spec_src_dir / "Dust3DFixed.tla"
    cfg_src = spec_src_dir / "Dust3DFixed.cfg"
    view_src = spec_src_dir / "view-fixed.mjs"

    if not (tla_src.exists() and cfg_src.exists() and view_src.exists()):
        raise RuntimeError(f"Missing TLA+ contract files in {spec_src_dir}")

    if node_exe is None or not statechart_ts.exists():
        print("[SKIP] TLA+ statechart check skipped (node or statechart.ts unavailable).")
        return

    with tempfile.TemporaryDirectory(prefix="dust3d-statechart-") as tmp:
        tmp_path = Path(tmp)
        spec_dir = tmp_path / "spec"
        spec_dir.mkdir(parents=True, exist_ok=True)
        out_dir = tmp_path / "out"
        tla_copy = spec_dir / "Dust3DFixed.tla"
        cfg_copy = spec_dir / "Dust3DFixed.cfg"
        view_copy = spec_dir / "view-fixed.mjs"
        shutil.copy2(tla_src, tla_copy)
        shutil.copy2(cfg_src, cfg_copy)
        shutil.copy2(view_src, view_copy)

        cmd = [
            node_exe,
            "--disable-warning=ExperimentalWarning",
            str(statechart_ts),
            str(tla_copy),
            "--config",
            str(cfg_copy),
            "--view",
            str(view_copy),
            "--out",
            str(out_dir),
        ]
        proc = subprocess.run(
            cmd,
            cwd=str(spec_dir),
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            check=False,
        )
        if proc.returncode != 0:
            raise RuntimeError(
                f"TLA+ statechart check failed (exit {proc.returncode}):\n"
                f"{proc.stdout}\n{proc.stderr}"
            )
        report_path = out_dir / "report.md"
        if not report_path.exists():
            raise RuntimeError("statechart succeeded without producing report.md")
        report_preview = " | ".join(
            line.strip()
            for line in report_path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        )[:240]
        print(f"[OK] TLA+ statechart verified: {report_preview}")


def check_live_gpu() -> None:
    from dust_app.domain import ExecutionRequest, GenerationRequest, HeaderSpec
    from dust_app.engine import DustEngine
    from dust_app.executor import execute_program

    engine = DustEngine()
    req = GenerationRequest(
        mode="text",
        header=HeaderSpec(form="flat", joints=False),
        text="A solid cylinder 30 mm diameter and 40 mm tall in brushed aluminium.",
        temperature=0.0,
        seed=0,
        max_new_tokens=1024,
    )
    final_code = ""
    final_receipt = None
    try:
        for partial_code, receipt in engine.stream_generate(req, precision="auto"):
            final_code = partial_code
            if receipt is not None:
                final_receipt = receipt
        if final_receipt is None or not final_code.strip():
            raise RuntimeError("Live GPU stream_generate did not return code and receipt.")
        with tempfile.TemporaryDirectory(prefix="dust3d-live-gpu-") as tmp:
            res = execute_program(
                ExecutionRequest(code=final_code, form="auto"),
                output_dir=Path(tmp),
            )
            if not res.ok or res.glb_path is None or not res.glb_path.exists():
                raise RuntimeError(f"Live GPU Blender build failed: {res.error}\n{res.stderr}")
            magic = res.glb_path.read_bytes()[:4]
            if magic != b"glTF":
                raise RuntimeError(f"Invalid GLB magic from live GPU build: {magic!r}")
            print(
                f"[OK] Live GPU E2E passed | precision={final_receipt.precision} | "
                f"tokens={final_receipt.completion_tokens} | meshes={res.mesh_count} | "
                f"faces={res.face_count}"
            )
    finally:
        import torch
        from dust_app.engine import usable_vram_bytes

        unload_msg = engine.unload()
        if engine.is_loaded:
            raise RuntimeError("Engine remained loaded after unload()!")
        alloc_mb = torch.cuda.memory_allocated() / (1024 ** 2) if torch.cuda.is_available() else 0.0
        if alloc_mb > 64.0:
            raise RuntimeError(f"CUDA memory remained allocated after unload(): {alloc_mb:.1f} MiB")
        if torch.cuda.is_available():
            usable_b, total_b = usable_vram_bytes()
            min_recovered_gib = min(16.0, (total_b / (1024 ** 3)) * 0.70)
            if usable_b / (1024 ** 3) < min_recovered_gib:
                raise RuntimeError(
                    f"Usable VRAM did not recover after unload(): {usable_b / (1024 ** 3):.1f} GiB"
                )
        print(f"[OK] Live GPU VRAM cleanup (allocated={alloc_mb:.1f} MiB): {unload_msg}")


def main() -> int:
    parser = argparse.ArgumentParser(description="Run full Dust3D verification gates.")
    parser.add_argument(
        "--live-gpu",
        action="store_true",
        help="Run live Dust 9B GPU streaming + Blender GLB verification and unload VRAM.",
    )
    args = parser.parse_args()

    check_zero_comments()
    check_pytest()
    check_tla_statechart()
    if args.live_gpu:
        check_live_gpu()
    print("[ALL GREEN] Dust3D verification suite succeeded.")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as exc:
        sys.stderr.write(f"[VERIFY FAILED] {exc}\n")
        raise SystemExit(1)
