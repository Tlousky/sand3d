# Dust3D verification map

This directory is the maintained source for verifying user-facing behavior in Dust3D Studio. Read this index before driving the app, then follow the matching feature recipe.

## Baseline preconditions

- Launch `app.py` on `http://127.0.0.1:7869` using `.venv\Scripts\python.exe` (or `.venv/bin/python`) with `HF_HOME=.hf-cache` and `PYTHONUNBUFFERED=1`.
- Save the launched server PID to `$env:TEMP\dust3d-verify.pid`.
- Run the Doctor check from [`../SKILL.md`](../SKILL.md) and require `DOCTOR_OK`.
- Confirm no other process is running a concurrent CUDA job when testing live Dust 9B weights.
- Never drive or stop an instance that this verification run did not start.

## Driving conventions

- Drive Gradio endpoints through `gradio_client.Client("http://127.0.0.1:7869")` using explicit `api_name` strings, or through browser controls matched by accessible label.
- Keep quoted labels, radio values, and API names unchanged.
- Pass `"auto"` for `VRAM Precision` unless a journey tests an explicit precision mode or insufficient-VRAM guard.
- Copy or write proof JSON and file digests into a proof folder that survives server teardown.

## Proof and skip reporting

- Capture the exact call arguments, the returned 5-tuple, and on-disk checks for `.glb` magic bytes (`glTF`), `.py` file existence, and `outputs/server.log` lines.
- For 3D asset proof, load the returned `.glb` with `trimesh.load(path, file_type="glb")` and record geometry count and triangle count.
- Record the feature sub-ID and entry point (`gradio_client` or browser label) in the proof JSON.
- Report any skipped live-GPU journey with the attempted command and free VRAM reading from `torch.cuda.mem_get_info()`.
- Never mark a live model journey verified when only `/on_rebuild_code` ran.

## Feature entry contract

Each feature file starts with an H1 title and one paragraph describing user-visible behavior, followed by four H2 sections in this exact order:

1. `Sub-features` lists short IDs with one line per behavior.
2. `How to get to it (user POV)` lists every user entry point.
3. `Driving it with gradio_client` starts with `Preconditions:` and pairs each action with an exact command and observable result.
4. `Gotchas` lists traps that can invalidate a run.

## Features

- [Text to 3D](./text-to-3d.md) covers text prompts, presets, size constraints, live token streaming, and GLB + Python archive output.
- [Image and multi-view to 3D](./image-and-multiview-to-3d.md) covers single-image, 768x768 reference-sheet mode, and 2-4 multi-view generation with view shuffling.
- [Code rebuild and VRAM lifecycle](./code-rebuild-and-vram.md) covers direct Sand3D code rebuilds, failed-build `.py` preservation on strict booleans, auto precision selection, and VRAM unloading.
