from __future__ import annotations

from datetime import datetime, timezone
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
import time
import uuid

from dust_app import policy
from dust_app.domain import ExecutionRequest, ExecutionResult

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "outputs"
WORKER_PATH = Path(__file__).resolve().parent / "worker.py"

_BLENDER_NOISE_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"^Blender \d+\.\d+.*$"),
    re.compile(r"^Color management:.*$"),
    re.compile(r"^Read blend:.*$"),
    re.compile(r"^AL lib:.*$"),
    re.compile(r"^Saved session recovery to .*$"),
    re.compile(r"^Info: Deleted \d+ data-block\(s\)$"),
    re.compile(r"^register_class\(\.\.\.\):.*$"),
    re.compile(r"^unregister_class\(\.\.\.\):.*$"),
)

_SAFE_ENV_KEYS: tuple[str, ...] = (
    "SYSTEMROOT",
    "WINDIR",
    "COMSPEC",
    "PATHEXT",
    "PATH",
    "NUMBER_OF_PROCESSORS",
    "PROCESSOR_ARCHITECTURE",
    "LANG",
    "LC_ALL",
)


def _resolve_python_exe() -> str:
    for candidate in (
        PROJECT_ROOT / ".venv" / "Scripts" / "python.exe",
        PROJECT_ROOT / ".venv" / "bin" / "python",
    ):
        if candidate.exists():
            return str(candidate)
    return sys.executable


def _sanitized_env(work_dir: Path) -> dict[str, str]:
    env: dict[str, str] = {}
    for key in _SAFE_ENV_KEYS:
        val = os.environ.get(key)
        if val is not None:
            env[key] = val
    temp_str = str(work_dir)
    env["TEMP"] = temp_str
    env["TMP"] = temp_str
    env["TMPDIR"] = temp_str
    env["HOME"] = temp_str
    env["USERPROFILE"] = temp_str
    env["APPDATA"] = temp_str
    env["LOCALAPPDATA"] = temp_str
    env["PYTHONIOENCODING"] = "utf-8"
    env["PYTHONNOUSERSITE"] = "1"
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    return env


def strip_blender_logs(log_text: str) -> str:
    kept: list[str] = []
    for line in log_text.splitlines():
        stripped = line.strip()
        if not stripped:
            continue
        if any(pat.match(stripped) for pat in _BLENDER_NOISE_PATTERNS):
            continue
        kept.append(line)
    return "\n".join(kept)


def execute_program(
    req: ExecutionRequest,
    output_dir: Path | None = None,
) -> ExecutionResult:
    t0 = time.perf_counter()
    cleaned = policy.clean_program(req.code)
    if not cleaned:
        return ExecutionResult(
            ok=False,
            cleaned_code="",
            elapsed_s=time.perf_counter() - t0,
            error="PolicyViolation: program is empty",
        )

    try:
        sanitized = policy.check(cleaned)
        resolved_form = policy.detect_form(sanitized) if req.form == "auto" else req.form
    except policy.PolicyViolation as exc:
        return ExecutionResult(
            ok=False,
            cleaned_code=cleaned,
            elapsed_s=time.perf_counter() - t0,
            error=f"PolicyViolation: {exc}",
        )

    target_dir = Path(output_dir) if output_dir is not None else DEFAULT_OUTPUT_DIR
    target_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    short_id = uuid.uuid4().hex[:8]
    stem = f"{stamp}_{short_id}"
    final_py = target_dir / f"{stem}.py"
    final_py.write_text(sanitized, encoding="utf-8")

    work_dir = Path(tempfile.mkdtemp(prefix="dust-exec-"))
    try:
        (work_dir / "program.py").write_text(sanitized, encoding="utf-8")
        (work_dir / "job.json").write_text(
            json.dumps({
                "form": resolved_form,
                "strict_booleans": req.strict_booleans,
                "unit_scale": req.unit_scale,
            }),
            encoding="utf-8",
        )

        cmd = [_resolve_python_exe(), "-I", str(WORKER_PATH), str(work_dir)]
        try:
            proc = subprocess.run(
                cmd,
                cwd=str(work_dir),
                env=_sanitized_env(work_dir),
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=req.timeout_s,
            )
        except subprocess.TimeoutExpired as exc:
            out_s = strip_blender_logs(exc.stdout or "") if isinstance(exc.stdout, str) else ""
            err_s = strip_blender_logs(exc.stderr or "") if isinstance(exc.stderr, str) else ""
            return ExecutionResult(
                ok=False,
                code_path=final_py,
                cleaned_code=sanitized,
                resolved_form=resolved_form,
                elapsed_s=time.perf_counter() - t0,
                stdout=out_s,
                stderr=err_s,
                error=f"TimeoutError: Sand3D execution exceeded {req.timeout_s:.1f}s",
            )

        clean_out = strip_blender_logs(proc.stdout or "")
        clean_err = strip_blender_logs(proc.stderr or "")

        result_path = work_dir / "result.json"
        payload: dict[str, object] = {}
        if result_path.exists():
            raw_json = result_path.read_text(encoding="utf-8").strip()
            if raw_json:
                try:
                    payload = json.loads(raw_json)
                except json.JSONDecodeError:
                    payload = {}

        if proc.returncode != 0 or not payload.get("ok"):
            err_msg = str(payload.get("error") or clean_err or f"worker exited with code {proc.returncode}")
            tb_text = str(payload.get("traceback") or "")
            combined_err = f"{clean_err}\n{tb_text}".strip() if tb_text else clean_err
            return ExecutionResult(
                ok=False,
                code_path=final_py,
                cleaned_code=sanitized,
                resolved_form=resolved_form,
                elapsed_s=time.perf_counter() - t0,
                stdout=clean_out,
                stderr=combined_err,
                error=err_msg,
            )

        asset_glb = work_dir / "asset.glb"
        if not asset_glb.exists() or asset_glb.stat().st_size < 28:
            return ExecutionResult(
                ok=False,
                code_path=final_py,
                cleaned_code=sanitized,
                resolved_form=resolved_form,
                elapsed_s=time.perf_counter() - t0,
                stdout=clean_out,
                stderr=clean_err,
                error="RuntimeError: worker produced empty or missing asset.glb",
            )

        with asset_glb.open("rb") as fh:
            magic = fh.read(4)
        if magic != b"glTF":
            return ExecutionResult(
                ok=False,
                code_path=final_py,
                cleaned_code=sanitized,
                resolved_form=resolved_form,
                elapsed_s=time.perf_counter() - t0,
                stdout=clean_out,
                stderr=clean_err,
                error=f"RuntimeError: invalid glTF header magic {magic!r}",
            )

        final_glb = target_dir / f"{stem}.glb"
        shutil.copy2(asset_glb, final_glb)

        return ExecutionResult(
            ok=True,
            glb_path=final_glb,
            code_path=final_py,
            cleaned_code=sanitized,
            resolved_form=resolved_form,
            elapsed_s=time.perf_counter() - t0,
            mesh_count=int(payload.get("mesh_count", 0)),
            vertex_count=int(payload.get("vertex_count", 0)),
            face_count=int(payload.get("face_count", 0)),
            material_count=int(payload.get("material_count", 0)),
            stdout=clean_out,
            stderr=clean_err,
            error=None,
        )
    finally:
        shutil.rmtree(work_dir, ignore_errors=True)
