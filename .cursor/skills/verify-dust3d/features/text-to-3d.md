# Text to 3D

Text to 3D turns a natural-language object description and optional millimetre scale constraints into a streamed Sand3D Python program and an exported PBR glTF 2.0 `.glb` model.

## Sub-features

- `text-presets` populates prompt text, `Program Form`, and `Articulated Joints` from the four preset buttons.
- `text-size-modes` toggles `auto`, `largest_dimension`, and `bbox` integer millimetre constraints in the Dust JSON header.
- `text-stream-and-build` streams Sand3D tokens into the code editor, compiles a `.glb` in the isolated Blender worker, and enables `.glb` and `.py` downloads.
- `text-empty-guard` rejects blank prompts without loading model weights or launching Blender.

## How to get to it (user POV)

- Open the `Text to 3D` tab (active by default at launch).
- Choose `Coffee Mug`, `Articulated Desk Lamp`, `Ribbed CAD Bracket (flat)`, or `Electric Guitar` to load a preset, or edit `3D Object Description`.
- Choose `Generate 3D from Text`.

## Driving it with gradio_client

Preconditions:

- Dust3D is healthy at `http://127.0.0.1:7869` and passes Doctor.
- At least `7.0 GiB` of CUDA VRAM is free for live `nf4` / `auto` generation.

- **Reject blank prompt.** Submit whitespace text. Run `Client("http://127.0.0.1:7869").predict("   ", "auto", "parts", False, 0.0, 0, 1024, "auto", 150, -50, -50, 0, 50, 50, 100, True, 60, api_name="/on_generate_text")`. The 5th element (`Receipt & Execution Log`) starts with `Invalid input: text mode requires a non-empty prompt` and both download slots are `None`.
- **Toggle size constraint visibility.** Switch size modes. Run `Client("http://127.0.0.1:7869").predict("largest_dimension", api_name="/on_size_mode_change")` and `Client("http://127.0.0.1:7869").predict("bbox", api_name="/on_size_mode_change")`. Each call returns a 2-element visibility update tuple matching the selected constraint mode.
- **Generate 3D asset from text.** Submit a concise CAD prompt with `auto` precision. Run `Client("http://127.0.0.1:7869").predict("A solid cylinder 30 mm diameter and 40 mm tall in brushed aluminium.", "auto", "flat", False, 0.0, 0, 1024, "largest_dimension", 40, -50, -50, 0, 50, 50, 100, True, 120, api_name="/on_generate_text")`. The returned 5-tuple contains a non-null `.glb` path, non-empty Sand3D Python code, matching `.glb` and `.py` download paths, and `Build OK` with `"largest_dimension":40` in `Receipt & Execution Log`.
- **Proof.** Verify binary glTF output and server log. Confirm the returned `.glb` path starts with `b"glTF"`, loads in `trimesh.load(glb_path, file_type="glb")`, and `outputs/server.log` contains `Generation start | mode=text | choice=auto` and `Execution complete | ok=True`.

## Gotchas

- `largest_dimension` and `bbox` coordinates must be integers with `min < max` on every axis; equal `min` and `max` raises `Invalid input`.
- Live generation loads Dust 9B into VRAM (`~7.5 GiB` in `nf4` or `~19.5 GiB` in `bf16`); always call `/on_unload_model` during cleanup.
- Program execution uses `form="auto"` detection at the Blender boundary so a model output that omits a wrapper function still exports cleanly as `flat`.
