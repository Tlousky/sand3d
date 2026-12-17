<h1>
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/Sandflow-ai/sand3d/main/docs/readme/sandflow-symbol-white.svg">
    <img src="https://raw.githubusercontent.com/Sandflow-ai/sand3d/main/docs/readme/sandflow-symbol-black.svg" alt="Sandflow" height="26">
  </picture>
  &nbsp;sand3d
</h1>

**3D modeling in Python, built for LLMs.**

sand3d is a Python library for writing 3D objects as short programs: profiles, solids,
edits, frames, joints and assemblies, and the forms of nature (grass, moss, trees, water,
rock), over Blender's `bpy`. A program says *how* a shape is made, part by part and in its
own words, so a model writes it in a few hundred tokens and a person can read it.

<p align="center"><img src="https://raw.githubusercontent.com/Sandflow-ai/sand3d/main/docs/readme/cover.jpg" alt="A washing machine overgrown with moss, a fern and a flowering vine, on a riverbank at sunset, next to a jetty and a tree, written in sand3d" width="830"></p>

<p align="center">
  <a href="https://sandflow.ai/sand3d/"><picture><source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/Sandflow-ai/sand3d/main/docs/readme/sandflow-symbol-white.svg"><img src="https://raw.githubusercontent.com/Sandflow-ai/sand3d/main/docs/readme/sandflow-symbol-black.svg" alt="" height="16" align="absmiddle"></picture>&nbsp;Website</a> ·
  <a href="https://sand3d.sandflow.ai/"><picture><source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/Sandflow-ai/sand3d/main/docs/readme/lucide-book-open-white.svg"><img src="https://raw.githubusercontent.com/Sandflow-ai/sand3d/main/docs/readme/lucide-book-open.svg" alt="" height="16" align="absmiddle"></picture>&nbsp;Docs</a> ·
  <a href="https://huggingface.co/collections/Sandflow/sand3d-6aec268fbdcd3bc174236168"><img src="https://raw.githubusercontent.com/Sandflow-ai/sand3d/main/docs/readme/hf-logo.svg" alt="" height="16" align="absmiddle">&nbsp;Datasets</a> ·
  <a href="https://huggingface.co/spaces/Sandflow/sand3d-explorer"><picture><source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/Sandflow-ai/sand3d/main/docs/readme/lucide-box-white.svg"><img src="https://raw.githubusercontent.com/Sandflow-ai/sand3d/main/docs/readme/lucide-box.svg" alt="" height="16" align="absmiddle"></picture>&nbsp;Explorer</a>
</p>

<p align="center">
  <a href="https://github.com/Sandflow-ai/sand3d/blob/main/LICENSE"><img alt="License: Apache-2.0" src="https://img.shields.io/badge/license-Apache--2.0-793CFF"></a>
  <img alt="Python 3.11 and 3.13" src="https://img.shields.io/badge/python-3.11%20%7C%203.13-121117">
  <img alt="bpy 4.5 and 5.2" src="https://img.shields.io/badge/bpy-4.5%20%7C%205.2-121117">
  <a href="https://github.com/Sandflow-ai/sand3d/actions/workflows/tests.yml"><img alt="tests" src="https://github.com/Sandflow-ai/sand3d/actions/workflows/tests.yml/badge.svg"></a>
</p>

## Dust3D Gradio studio

This fork adds a local Gradio web application for [Sandflow/dust-research-v1-9b](https://huggingface.co/Sandflow/dust-research-v1-9b). The application generates editable `sand3d` Python programs from text prompts, a single image or orthographic reference sheet, or up to four multi-view images, and compiles binary glTF 2.0 `.glb` files in an isolated Blender worker subprocess.

### Prerequisites

Install these dependencies before running the setup script:

- Python `3.13` or [uv](https://docs.astral.sh/uv/), which automatically downloads Python `3.13` for `bpy==5.2.5`.
- At least `25 GiB` of free disk space for the virtual environment, Hugging Face kernel cache, and the `17.53 GiB` `Sandflow/dust-research-v1-9b` checkpoint.
- An NVIDIA CUDA GPU with at least `8 GiB` of VRAM for `nf4` 4-bit inference, `12 GiB` for `int8`, or `22 GiB` for full `bf16`. Apple Silicon MPS and CPU fallback modes run unquantized `bf16` and require at least `24 GiB` of system memory.
- Microsoft Visual C++ Redistributable on Windows, or standard X11 and OpenGL runtime libraries such as `libx11-6`, `libxi6`, `libxxf86vm1`, `libxfixes3`, `libxrender1`, `libgl1`, and `libxkbcommon0` on headless Linux hosts for `bpy`.

### Set up the environment and weights

Clone the repository and run the setup script for your operating system. Each script creates `.venv` with Python `3.13`, installs the platform dependencies from `requirements.txt` or CPU PyTorch wheels on non-NVIDIA Linux hosts, caches the Qwen3.5 Hub kernels in `.hf-cache`, and downloads `Sandflow/dust-research-v1-9b` into `models/dust-research-v1-9b`.

On Windows Command Prompt:

```bat
git clone https://github.com/Tlousky/sand3d.git
cd sand3d
setup.bat
```

On Windows PowerShell:

```powershell
git clone https://github.com/Tlousky/sand3d.git
cd sand3d
.\setup.ps1
```

On Linux and macOS:

```bash
git clone https://github.com/Tlousky/sand3d.git
cd sand3d
chmod +x setup.sh start.sh
./setup.sh
```

Pass `--skip-download` to `setup.bat` or `./setup.sh`, or `-SkipDownload` to `.\setup.ps1`, if you want to create the virtual environment first and defer the `17.53 GiB` model download until first launch. Pass `--cpu` to `./setup.sh` on Linux machines without an NVIDIA GPU. Set `DUST_MODEL_PATH` if you already store the `Sandflow/dust-research-v1-9b` snapshot in another directory.

### Start the studio in your default browser

Run the startup script for your platform to start the Gradio server on `http://127.0.0.1:7860` and open it automatically in your default web browser.

On Windows Command Prompt or File Explorer:

```bat
start.bat
```

On Windows PowerShell:

```powershell
.\start.ps1
```

On Linux and macOS:

```bash
./start.sh
```

Forward extra `app.py` flags such as `--port 7861`, `--host 0.0.0.0`, `--share`, or `--no-browser` directly through `start.bat`, `.\start.ps1`, or `./start.sh`.

### Use the generation and rebuild modes

The Gradio interface provides three generation tabs, a live WebGL `.glb` preview, and an interactive Python editor:

1. Open **Text to 3D** to generate a 3D model from a prompt or one of the built-in presets.
2. Open **Single Image to 3D** to reconstruct an object from one image. Enable **Reference sheet mode** to preserve up to `768x768` factor-32 resolution so dimension labels on turnaround sheets remain sharp.
3. Open **Multi-Image to 3D (2-4 Views)** to reconstruct an object from two to four turntable photos or canonical Dust corner views.
4. Edit dimensions, boolean operations, or `s3d.material` assignments in **Sand3D Python Code**, then click **Rebuild 3D from Edited Code** to recompile the `.glb` asset in Blender without re-running the 9B language model.
5. Select `auto`, `nf4`, `bf16`, or `int8` under **VRAM Precision**, or click **Unload Model from VRAM** to release GPU memory when idle.

Generated `.glb` and `.py` files are archived in `outputs/`.

### Studio layout and verification suite

The studio files live alongside the upstream `sand3d` library without modifying `src/sand3d/`:

- `app.py` builds the Gradio Blocks UI and launches the HTTP server.
- `dust_app/domain.py` defines immutable request, JSON header, view, and execution types plus white-background factor-32 image resizing.
- `dust_app/engine.py` manages `Qwen3_5ForConditionalGeneration` weight loading, dynamic `auto` precision selection, token streaming, cancellation, and VRAM unloading.
- `dust_app/policy.py`, `dust_app/worker.py`, `dust_app/executor.py`, `dust_app/color_bounds.py`, and `dust_app/material_glb.py` enforce AST and `sys.addaudithook` sandboxing and export binary glTF 2.0 `.glb` files in an isolated `python -I` subprocess.
- `download_model.py` fetches `Sandflow/dust-research-v1-9b`, Qwen3.5 Hub kernels, and `examples/example_teapot.png`.
- `verify_all.py` runs the zero-comment `tokenize` check, the 65-test `pytest` suite in `tests_studio/`, the `Dust3DFixed.tla` statechart check, and an optional `--live-gpu` end-to-end 9B generation and VRAM recovery gate.

Run the automated verification suite on Windows:

```powershell
.\.venv\Scripts\python.exe .\verify_all.py
```

Run the automated verification suite on Linux or macOS:

```bash
./.venv/bin/python ./verify_all.py
```

Append `--live-gpu` to verify live Dust 9B token streaming, Blender `.glb` compilation, and post-unload VRAM recovery.

---

## Why sand3d

<p align="center"><img src="https://raw.githubusercontent.com/Sandflow-ai/sand3d/main/docs/readme/tokens.png" alt="Tokens per part, median: the same part takes 4.0 times sand3d's tokens in Blender Python, 2.3 in CadQuery, 6.0 in FeatureScript, 2.0 in the Articraft SDK" width="830"><br>
<a href="https://sand3d.sandflow.ai/tokens.html">How it is measured, part by part</a></p>

- **Short.** A part takes 2 to 6× fewer tokens than the same part in Blender Python, CadQuery or FeatureScript ([details](https://sand3d.sandflow.ai/tokens.html)).
- **One file to prompt.** Every signature, one line each, in [the API](https://sand3d.sandflow.ai/api.html); a short guide per technique (water, trees, terrain…) is read only when a task needs it.
- **Named, not computed.** Parts, edges and faces are reached by name, never by hand-computed coordinates.
- **Deterministic.** The same program builds the same mesh, bit for bit, in the same environment.

## A whole object, part by part

<p align="center"><img src="https://raw.githubusercontent.com/Sandflow-ai/sand3d/main/docs/readme/washer.png" alt="A washing machine written in sand3d: its part tree, its four joints, and the three files it exports" width="830"></p>

A front-loading washing machine in 38 lines of code ([play it and read it](https://sand3d.sandflow.ai/gallery.html)):
the cabinet, the drum, the door with its glass and handle, the detergent drawer and the dial,
each a named part, and four joints that say how they move.

```python
door = s3d.group("door", ring, glass, handle)                      # the handle and the glass move with it
s3d.joint("door_hinge", door, hinge, axis="-Z", range=(0, 143))
s3d.joint("drum_spin", drum, front.move(0, 400), kind="continuous")
s3d.joint("drawer_slide", drawer, top_band.move(150), kind="prismatic", axis="+X", range=(0, 200))
s3d.joint("dial_turn", dial, top_band.move(-150), kind="continuous")
return s3d.assembly("washing_machine", cab, drum, door, drawer, dial, front=front)
```

## Export: GLB, URDF, USD, IFC, OBJ, STL

One call; the file's extension names the format; lengths in metres.

```python
s3d.export(machine, "washer.glb")    # or .urdf, .usda, .ifc, .obj, .stl
```

| format | what it carries | for |
|---|---|---|
| **GLB** | meshes, materials, the joints in each node's extras, at the current pose; points, spots and suns, their size in extras | the web, viewers, game engines |
| **URDF** | a link per moving part, its joints and their limits, at rest; OBJ meshes beside it | ROS, PyBullet, MuJoCo, Isaac |
| **USDA** | the same tree in OpenUSD (UsdGeom, UsdPhysics), with the materials and every light (UsdLux) | Omniverse, Isaac Sim, USD pipelines |
| **IFC** | the part tree as an IFC4 project — assemblies, a proxy per part, triangulated face sets, the materials, a light fixture per point or spot | Revit, ArchiCAD, Tekla, BIM |
| **OBJ** | meshes in the root's tree at the current pose, Y up, with a mean colour per part for callable colours | any 3D tool |
| **STL** | meshes in the root's tree at the current pose, binary, Z up | any 3D tool, slicers |

`.usd`, `.usdc` and `.usdz` come from the `.usda` through USD's own tools (`usdcat`,
`usdzip`). Revit's own `.rvt` is written by Revit alone — no library writes one — so
`export` names `.ifc` for it, the open standard (ISO 16739) Revit opens and links.

`export` writes meshes and sand3d lights where the format supports them. Curves, text
objects and anything else added with raw `bpy` are left out. Convert them to meshes first,
or use Blender's own exporters.

GLB, URDF and USDA also follow joints to parts outside the root's tree. IFC, OBJ and STL
follow Blender parenting only.

IFC exports the current pose, without joints. Its `GlobalId` values depend on geometry
and placement: editing or moving a part can change its ID, and identical parts in separate
models can share one. Do not use them to track parts across exports.

## Install

Python 3.13 (recommended) or 3.11. Blender comes with it, as the `bpy` module: 5.2 LTS on
Python 3.13, 4.5 LTS on Python 3.11; CI runs bpy 5.2.
NumPy ships with the `bpy` dependency; no other dependency is needed.

```bash
pip install sand3d        # or, in a uv project: uv add sand3d
```

`bpy` has no wheel for Python 3.12, nor for Intel Macs from 5.2 on: there, use Python 3.11.

## A first program

<img src="https://raw.githubusercontent.com/Sandflow-ai/sand3d/main/docs/readme/bracket.png" alt="The bracket" width="300" align="right">

```python
import sand3d as s3d

def bracket(w=80, d=40, t=6, hole_d=6.6, pitch=50):
    plate = s3d.extrude("plate", s3d.rect(w, d, r=4), t)
    s3d.hole(plate, hole_d, on=s3d.grid(2, 1, pitch, 0))
    s3d.fillet(plate, 1, edges="top")
    return plate

s3d.export(bracket(), "bracket.glb")
```

Millimetres by default. Every verb with code that runs and its render: [the quickstart](https://sand3d.sandflow.ai/quickstart.html);
objects to play joint by joint: [the gallery](https://sand3d.sandflow.ai/gallery.html); every signature: [the API](https://sand3d.sandflow.ai/api.html).
The programs themselves: [docs/examples/](https://github.com/Sandflow-ai/sand3d/tree/main/docs/examples/) and [programs/](https://github.com/Sandflow-ai/sand3d/tree/main/programs/).

## Give it to your LLM

Put [docs/api.md](https://github.com/Sandflow-ai/sand3d/blob/main/docs/api.md) in the system prompt: the rules of the vocabulary, every
signature, and worked examples; [llms.txt](https://github.com/Sandflow-ai/sand3d/blob/main/llms.txt) points a
model at it, and at the task guides it reads on demand. For objects of several parts, [the guidelines](https://sand3d.sandflow.ai/guidelines.html) give
the eight rules of an assembly program: the plan first, then the details, then the parts.

## What is in it

Everything on one flat `s3d.<verb>` surface:

| family | verbs |
|---|---|
| profiles | `rect` `circle` `slot` `polygon` `poly` `arc` `spline` `superellipse` `text` `offset` `stroke` … (16) |
| solids and paths | `extrude` `revolve` `sweep` `loft` `wire` `helix` `box` `cylinder` `tube` `sphere` `torus` `dome` `hull` `field` `fill` `waves` … (19) |
| edits | `cut` `join` `intersect` `split` `hole` `pocket` `fillet` `chamfer` `shell` `dent` `bend` `twist` `taper` `displace` `smooth` `blend` … (21) |
| frames and placement | `Frame` `face` `edge` `bbox` `local` `at` `transform` `grid` `ring` `along` `snap` `lay` |
| distributions | `Frames` `scatter` `tufts` `branches` `phyllotaxis` `spiral` `vary` `noise` (8) |
| articulation | `joint` `pose` `seat` |
| assembly | `group` `assembly` `attach` `export` `units` `fingerprint` … (8) |
| parts, materials and lights | `gear` `knurl` `thread` `material` `light` |

No category verbs (`chair()`, `table()`): a category is a program written *in* sand3d.

## Datasets

sand3d programs for six sources of 3D objects, on Hugging Face under CC BY 4.0.

<p align="center"><img src="https://raw.githubusercontent.com/Sandflow-ai/sand3d/main/docs/readme/hero.png" alt="Objects written in sand3d" width="830"></p>

<table>
  <tr>
    <td width="33%" valign="top"><a href="https://huggingface.co/datasets/Sandflow/sand3d-objaverse"><img src="https://raw.githubusercontent.com/Sandflow-ai/sand3d/main/docs/readme/datasets/sand3d-objaverse.jpg" alt="sand3d-objaverse" width="240"></a><br>
      <a href="https://huggingface.co/datasets/Sandflow/sand3d-objaverse"><b>sand3d-objaverse</b></a> · Objaverse<br><sub>Everyday objects from Objaverse, each rebuilt as a program.</sub></td>
    <td width="33%" valign="top"><a href="https://huggingface.co/datasets/Sandflow/sand3d-cad"><img src="https://raw.githubusercontent.com/Sandflow-ai/sand3d/main/docs/readme/datasets/sand3d-cad.jpg" alt="sand3d-cad" width="240"></a><br>
      <a href="https://huggingface.co/datasets/Sandflow/sand3d-cad"><b>sand3d-cad</b></a> · CAD<br><sub>Mechanical parts from public CAD models.</sub></td>
    <td width="33%" valign="top"><a href="https://huggingface.co/datasets/Sandflow/sand3d-articraft"><img src="https://raw.githubusercontent.com/Sandflow-ai/sand3d/main/docs/readme/datasets/sand3d-articraft.jpg" alt="sand3d-articraft" width="240"></a><br>
      <a href="https://huggingface.co/datasets/Sandflow/sand3d-articraft"><b>sand3d-articraft</b></a> · Articraft<br><sub>Articulated objects from Articraft, their joints declared.</sub></td>
  </tr>
</table>
<table>
  <tr>
    <td width="33%" valign="top"><a href="https://huggingface.co/datasets/Sandflow/sand3d-simready"><img src="https://raw.githubusercontent.com/Sandflow-ai/sand3d/main/docs/readme/datasets/sand3d-simready.jpg" alt="sand3d-simready" width="240"></a><br>
      <a href="https://huggingface.co/datasets/Sandflow/sand3d-simready"><b>sand3d-simready</b></a> · SimReady<br><sub>Simulation-ready assets from NVIDIA SimReady.</sub></td>
    <td width="33%" valign="top"><a href="https://huggingface.co/datasets/Sandflow/sand3d-automate"><img src="https://raw.githubusercontent.com/Sandflow-ai/sand3d/main/docs/readme/datasets/sand3d-automate.jpg" alt="sand3d-automate" width="240"></a><br>
      <a href="https://huggingface.co/datasets/Sandflow/sand3d-automate"><b>sand3d-automate</b></a> · AutoMate<br><sub>Mechanical assemblies from AutoMate, each part a function of its program.</sub></td>
    <td width="33%" valign="top"><a href="https://huggingface.co/datasets/Sandflow/sand3d-nature"><img src="https://raw.githubusercontent.com/Sandflow-ai/sand3d/main/docs/readme/datasets/sand3d-nature.jpg" alt="sand3d-nature" width="240"></a><br>
      <a href="https://huggingface.co/datasets/Sandflow/sand3d-nature"><b>sand3d-nature</b></a> · Nature<br><sub>Plants, trees, rocks, corals and fungi, built with the organic verbs.</sub></td>
  </tr>
</table>

Browse them in [the explorer](https://huggingface.co/spaces/Sandflow/sand3d-explorer), or all six in [the collection](https://huggingface.co/collections/Sandflow/sand3d-6aec268fbdcd3bc174236168).

## Citation

If you use sand3d in your work, please cite it. `CITATION.cff` holds the same, and GitHub
shows it as "Cite this repository".

```bibtex
@misc{sand3d2026,
  author = {Neveu, Thibault and Loy, Andr{\'e}a},
  title  = {sand3d},
  year   = {2026},
  note   = {Version 1.7.0},
  url    = {https://github.com/Sandflow-ai/sand3d}
}
```

## Contributing and license

How the library is built, tested and versioned: [CONTRIBUTING.md](https://github.com/Sandflow-ai/sand3d/blob/main/CONTRIBUTING.md).
Apache License 2.0: see [LICENSE](https://github.com/Sandflow-ai/sand3d/blob/main/LICENSE).
