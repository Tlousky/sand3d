---
name: verify-dust3d
description: "Drive and verify the Dust3D Gradio web UI, Sandflow Dust 9B streaming engine, and isolated Blender GLB worker. Reach for this skill whenever changing app.py, dust_app/, or run.bat, or when proving end-to-end 3D generation, code rebuild, and VRAM cleanup."
---

# Verify Dust3D

Dust3D serves a Gradio web UI from `app.py` backed by `Sandflow/dust-research-v1-9b` in `dust_app/engine.py` and an isolated `python.exe -I` Blender worker in `dust_app/executor.py` and `dust_app/worker.py`. Two HTTP servers can bind separate ports, but live GPU inference shares a single CUDA device and must never run concurrently across two instances.

## Launch

Start an isolated verification server on a dedicated port such as `7869` from the repository root in PowerShell and record its process ID:

```powershell
$env:PYTHONUNBUFFERED = "1"
$env:HF_HOME = Join-Path $PWD ".hf-cache"
$proc = Start-Process -FilePath (Join-Path $PWD ".venv\Scripts\python.exe") `
  -ArgumentList @((Join-Path $PWD "app.py"), "--host", "127.0.0.1", "--port", "7869") `
  -WorkingDirectory $PWD -PassThru -WindowStyle Hidden
$proc.Id | Set-Content -Path "$env:TEMP\dust3d-verify.pid"
```

Poll `http://127.0.0.1:7869/config` until it returns HTTP `200` with JSON containing `"title": "Dust3D - Sandflow Dust 9B Studio"`. That response confirms Gradio mounted every block handler, configured `outputs/server.log`, and registered `outputs/` in `allowed_paths`. `DustEngine` loads weights lazily on the first generation call, so startup requires zero GPU allocation.

## Doctor

Run this read-only check before driving any journey or whenever state looks wrong:

```powershell
.\.venv\Scripts\python.exe -c "import json, os, pathlib, urllib.request; pid = int(pathlib.Path(os.environ['TEMP'], 'dust3d-verify.pid').read_text().strip()); cfg = json.loads(urllib.request.urlopen('http://127.0.0.1:7869/config', timeout=5).read().decode()); assert cfg.get('title') == 'Dust3D - Sandflow Dust 9B Studio'; assert pathlib.Path('models/dust-research-v1-9b/config.json').exists(); print('DOCTOR_OK pid=' + str(pid) + ' components=' + str(len(cfg.get('components', []))))"
```

Require `DOCTOR_OK`, confirming the recorded process owns port `7869`, serves the expected Gradio title, and sees the local model directory.

## Drive

Read [`.cursor/skills/verify-dust3d/features/README.md`](./features/README.md) for the feature map and drive the live Gradio server through `gradio_client.Client("http://127.0.0.1:7869")` or a browser against these stable endpoint names and labels:

- API endpoints on the live server:
  - `/on_generate_text` (`Generate 3D from Text` button on the `Text to 3D` tab)
  - `/on_generate_single_image` (`Generate 3D from Image` button on the `Single Image to 3D` tab)
  - `/on_generate_multi_image` (`Generate 3D from Views` button on the `Multi-Image to 3D (2-4 Views)` tab)
  - `/on_rebuild_code` (`Rebuild 3D from Edited Code` button below `Sand3D Python Code (Live Token Stream & Direct Edit)`)
  - `/on_unload_model` (`Unload Model from VRAM` button beside `VRAM Precision`)
  - `/on_size_mode_change` (`Size Constraint (mm, integers only; mutually exclusive)` radio group)
- UI radio choices for `VRAM Precision`: `auto`, `nf4`, `bf16`, `int8`.
- Workspace outputs returned as a 5-tuple by every generation and rebuild endpoint:
  1. `3D Preview (glTF 2.0 / .glb, meters)` file path or `None`
  2. `Sand3D Python Code (Live Token Stream & Direct Edit)` string
  3. `Download .glb` file path or `None`
  4. `Download .py` file path or `None`
  5. `Receipt & Execution Log` summary text

## Evidence

Store proof artifacts in a dedicated folder outside cleanup targets, such as `outputs/verify-proof/<run-id>/` or the session scratch proof directory. Every proof run must meet these standards:

1. Drive the real Gradio endpoint or browser UI rather than calling internal helper functions directly.
2. Record both the request inputs and the returned 5-tuple (`viewer_glb`, `code`, `download_glb`, `download_py`, `summary`).
3. Inspect side effects on disk:
   - On successful builds, confirm the `.glb` file starts with the 4-byte `glTF` header, loads in `trimesh.load(..., file_type="glb")` with positive mesh and face counts, and has a matching `.py` file in `outputs/`.
   - On failed Blender builds that pass AST policy (such as strict boolean `NothingCut`), confirm `viewer_glb` is `None` while `code` and `download_py` still exist on disk so the user can edit or download the program.
   - Confirm `outputs/server.log` records the run when generation executes.

## Cleanup

Always release GPU memory first if a live model ran, then terminate only the process ID started in Launch:

```powershell
.\.venv\Scripts\python.exe -c "from gradio_client import Client; print(Client('http://127.0.0.1:7869').predict(api_name='/on_unload_model'))"
$pidFile = "$env:TEMP\dust3d-verify.pid"
if (Test-Path $pidFile) {
  $targetPid = [int](Get-Content $pidFile)
  Stop-Process -Id $targetPid -Force -ErrorAction SilentlyContinue
  Remove-Item $pidFile -Force
}
```

Never kill `python.exe` by process name. Never delete the saved proof directory during cleanup. Confirm the proof files still exist after `Stop-Process` completes.

## Helpers

Run the repository verification gate script from the repository root:

```powershell
.\.venv\Scripts\python.exe .\verify_all.py
```

`verify_all.py` enforces four checks in sequence:
1. Zero comments or `#` lint suppressions via `tokenize` across `app.py`, `download_model.py`, `verify_all.py`, `dust_app/*.py`, and `tests_studio/*.py`.
2. Full `pytest` suite across `tests_studio/` (65 tests covering domain formatting, AST and runtime audit sandbox, Blender GLB export, and all 16 regressions).
3. TLA+ statechart invariant verification (`TypeOK`, `NoStreamHang`, `NoOrphanGpuWorker`, `NoUnloadDuringWorker`) on `tests_studio/statechart/Dust3DFixed.tla`.
4. Optional live Dust 9B GPU stream + Blender GLB export + VRAM unload when invoked with `--live-gpu`:

```powershell
.\.venv\Scripts\python.exe .\verify_all.py --live-gpu
```
