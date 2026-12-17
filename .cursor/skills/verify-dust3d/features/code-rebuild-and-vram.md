# Code rebuild and VRAM lifecycle

Code rebuild and VRAM lifecycle compiles user-edited Sand3D Python code directly into a PBR `.glb` without loading the 9B language model, preserves `.py` downloads even when strict booleans fail, and releases CUDA memory on demand.

## Sub-features

- `rebuild-valid-sand3d` compiles `parts` or `flat` Sand3D code in the isolated Blender worker and returns `.glb` and `.py` artifacts.
- `rebuild-failed-preserves-py` rejects missed boolean cuts when `Strict Booleans` is enabled while still writing and returning the `.py` file for download and editing.
- `rebuild-policy-sandbox` blocks forbidden imports and dynamic escapes (`os`, `open`, `getattr` private traversal) before or inside the isolated worker.
- `vram-unload` unloads Dust 9B weights and clears CUDA cache cleanly when idle.

## How to get to it (user POV)

- Edit Python source in `Sand3D Python Code (Live Token Stream & Direct Edit)` and click `Rebuild 3D from Edited Code`.
- Select `auto`, `nf4`, `bf16`, or `int8` under `VRAM Precision`, or click `Unload Model from VRAM` to free GPU memory.

## Driving it with gradio_client

Preconditions:

- Dust3D is healthy at `http://127.0.0.1:7869` and passes Doctor.
- No GPU VRAM is required for `/on_rebuild_code` or `/on_unload_model`.

- **Rebuild valid Sand3D assembly.** Submit a two-part Sand3D program to `/on_rebuild_code`. Run `Client("http://127.0.0.1:7869").predict("import sand3d as s3d\ndef make_pedestal():\n    base = s3d.cylinder('base', d=40, h=8)\n    post = s3d.cylinder('post', d=16, h=30)\n    s3d.at(post, z=8)\n    s3d.material(base, 'steel')\n    s3d.material(post, 'brass')\n    return s3d.assembly('pedestal', base, post)\n", True, 120, api_name="/on_rebuild_code")`. The returned 5-tuple has a valid `.glb` path in slots 0 and 2, a `.py` path in slot 3, and `Build OK` with `form=parts | meshes=2` in slot 4.
- **Verify failed strict boolean preserves Python download.** Submit a missed boolean cut with `strict_booleans_val=True`. Run `Client("http://127.0.0.1:7869").predict("import sand3d as s3d\nbase = s3d.box('base', 20, 20, 20)\ntool = s3d.box('tool', 5, 5, 5)\ns3d.at(tool, x=250)\ns3d.cut(base, tool)\n", True, 60, api_name="/on_rebuild_code")`. Slots 0 and 2 (`glb`) are `None`, slot 1 retains the code, slot 3 (`download_py`) points to an existing `.py` file on disk, and slot 4 reports `Build FAILED` with `NothingCut`.
- **Verify sandbox policy rejection.** Submit `import os` to `/on_rebuild_code`. Run `Client("http://127.0.0.1:7869").predict("import os\n", True, 30, api_name="/on_rebuild_code")`. Slot 4 reports `PolicyViolation: import of module 'os' is not allowed` and no `.glb` or `.py` file is written.
- **Verify VRAM unload endpoint.** Call `/on_unload_model`. Run `Client("http://127.0.0.1:7869").predict(api_name="/on_unload_model")`. The returned status string contains `unloaded` and the live `Usable VRAM` reading.
- **Proof.** Write a JSON receipt containing the returned tuples, verify the valid `.glb` starts with `b"glTF"` and loads 2 meshes in `trimesh`, and verify the failed build's `.py` path exists on disk.

## Gotchas

- Policy violations fail before archiving, so `download_py` is `None` on `PolicyViolation`, whereas valid-policy programs that fail inside Blender (`NothingCut`, `ZeroDivisionError`) always write and return `download_py`.
- Calling `/on_unload_model` while a stream holds `DustEngine._lock` waits until the active stream finishes or cancels cleanly.
