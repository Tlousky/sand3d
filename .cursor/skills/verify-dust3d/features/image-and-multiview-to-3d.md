# Image and multi-view to 3D

Image and multi-view to 3D reconstructs editable Sand3D Python programs and PBR `.glb` assets from one image, an orthographic reference sheet up to `768x768`, or 2 to 4 multi-view images.

## Sub-features

- `single-missing-guard` rejects single-image generation when no image is uploaded.
- `single-reference-sheet` composites RGBA input onto white, preserves up to `768x768` factor-32 resolution when `Reference sheet mode` is checked, and exports `.glb` and `.py` files.
- `multi-missing-guard` rejects multi-view generation when all four view slots are empty.
- `multi-view-shuffle` accepts 2 to 4 views with optional deterministic `Order Seed` shuffling and optional multi-view text guidance.

## How to get to it (user POV)

- Select the `Single Image to 3D` tab, upload an image or click `Load Example Teapot`, optionally enable `Reference sheet mode`, and click `Generate 3D from Image`.
- Select the `Multi-Image to 3D (2-4 Views)` tab, upload 1 to 4 views into `View A` through `View D`, optionally enable `Shuffle view order`, and click `Generate 3D from Views`.

## Driving it with gradio_client

Preconditions:

- Dust3D is healthy at `http://127.0.0.1:7869` and passes Doctor.
- `examples/example_teapot.png` exists on disk, and at least `7.0 GiB` of CUDA VRAM is free for live generation.

- **Reject missing single image.** Call `/on_generate_single_image` with `None`. Run `Client("http://127.0.0.1:7869").predict(None, False, "", "auto", "parts", False, 0.0, 0, 1024, "auto", 150, -50, -50, 0, 50, 50, 100, True, 60, api_name="/on_generate_single_image")`. The status text reads `Invalid input: upload an image before generating.`
- **Reject missing multi-view images.** Call `/on_generate_multi_image` with four `None` views. Run `Client("http://127.0.0.1:7869").predict(None, None, None, None, False, False, "0", "", "auto", "parts", False, 0.0, 0, 1024, "auto", 150, -50, -50, 0, 50, 50, 100, True, 60, api_name="/on_generate_multi_image")`. The status text reads `Invalid input: upload between 1 and 4 view images.`
- **Generate from single image in reference-sheet mode.** Pass `handle_file("examples/example_teapot.png")` with `preserve_res=True`. Run `Client("http://127.0.0.1:7869").predict(handle_file("examples/example_teapot.png"), True, "", "auto", "parts", False, 0.0, 0, 4096, "auto", 150, -50, -50, 0, 50, 50, 100, True, 240, api_name="/on_generate_single_image")`. The response contains `Generation: single_image`, `Build OK`, and valid `.glb` and `.py` paths.
- **Proof.** Save the returned receipt summary and confirm the exported `.glb` has `b"glTF"` magic bytes and loads in `trimesh`.

## Gotchas

- `gradio_client` requires `gradio_client.handle_file(<path>)` when sending local image paths over HTTP.
- Transparent PNG inputs are alpha-composited onto pure white `(255, 255, 255)` before resizing to factor-32 dimensions; dark foreground objects on transparent backgrounds remain visible without manual pre-flattening.
