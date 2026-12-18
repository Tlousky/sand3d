from __future__ import annotations

import argparse
import logging
from logging.handlers import RotatingFileHandler
import os
from pathlib import Path
import sys
import time
from typing import Any, Iterator, Sequence

PROJECT_ROOT = Path(__file__).resolve().parent
os.environ.setdefault("HF_HOME", str(PROJECT_ROOT / ".hf-cache"))
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "garbage_collection_threshold:0.8")

import gradio as gr
from PIL import Image

from dust_app.domain import (
    BBoxSpec,
    ExecutionRequest,
    ExecutionResult,
    FormMode,
    GenerationReceipt,
    GenerationRequest,
    HeaderSpec,
    PrecisionChoice,
    SizeKind,
    SizeSpec,
    ViewSpec,
)
from dust_app.engine import (
    DEFAULT_MODEL_DIR,
    DustEngine,
    recommended_precision,
    resolve_model_source,
    vram_status_text,
)
from dust_app import save_dialog
from dust_app.executor import DEFAULT_OUTPUT_DIR, execute_program

EXAMPLE_TEAPOT = PROJECT_ROOT / "examples" / "example_teapot.png"


def _configure_logging() -> logging.Logger:
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            try:
                stream.reconfigure(line_buffering=True)
            except Exception:
                pass
    DEFAULT_OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    log_path = (DEFAULT_OUTPUT_DIR / "server.log").resolve()
    logger = logging.getLogger("dust3d")
    logger.setLevel(logging.INFO)
    logger.propagate = False
    has_file = any(
        isinstance(h, logging.FileHandler) and Path(h.baseFilename).resolve() == log_path
        for h in logger.handlers
    )
    if not has_file:
        fmt = logging.Formatter("%(asctime)s %(levelname)s %(message)s")
        fh = RotatingFileHandler(
            log_path,
            maxBytes=5 * 1024 * 1024,
            backupCount=2,
            encoding="utf-8",
        )
        fh.setFormatter(fmt)
        logger.addHandler(fh)
        sh = logging.StreamHandler()
        sh.setFormatter(fmt)
        logger.addHandler(sh)
    return logger


LOGGER = _configure_logging()


def normalize_server_port(port: int | None) -> int | None:
    if port is None or int(port) == 0:
        return None
    return int(port)

PRESET_MUG = (
    "A ceramic coffee mug, 95 mm tall and 82 mm outer diameter, with a gently rounded rim, "
    "recessed foot ring on the bottom, and an ergonomic C-shaped ear handle in matte navy glaze."
)
PRESET_LAMP = (
    "An articulated metal desk lamp with a weighted circular base, lower arm and upper arm "
    "connected by revolute elbow joints, and a conical shade with a warm glowing bulb inside."
)
PRESET_BRACKET = (
    "A precision machined aluminium L-shaped mounting bracket, 120 mm wide, 80 mm deep, "
    "90 mm tall, 10 mm wall thickness, with two triangular gusset ribs, filleted outer edges, "
    "and four countersunk M8 bolt holes on the base flange."
)
PRESET_GUITAR = (
    "A solid-body electric guitar with a contoured double-cutaway alder body, maple neck with "
    "fretted rosewood fingerboard, headstock with six tuning pegs, three single-coil pickups, "
    "pickguard, and chrome bridge."
)


def _build_size_spec(
    size_mode: str,
    largest_dim: float | int | None,
    min_x: float | int | None,
    min_y: float | int | None,
    min_z: float | int | None,
    max_x: float | int | None,
    max_y: float | int | None,
    max_z: float | int | None,
) -> SizeSpec:
    kind: SizeKind = "auto"
    if size_mode == "largest_dimension":
        kind = "largest_dimension"
        if largest_dim is None:
            raise ValueError("Largest dimension (mm) is required when size mode is largest_dimension.")
        return SizeSpec(kind=kind, largest_dimension=int(round(float(largest_dim))))
    if size_mode == "bbox":
        kind = "bbox"
        coords = (min_x, min_y, min_z, max_x, max_y, max_z)
        if any(c is None for c in coords):
            raise ValueError("All 6 bounding box coordinates (min/max X, Y, Z) are required.")
        vals = [int(round(float(c))) for c in coords if c is not None]
        bbox = BBoxSpec(
            min_xyz=(vals[0], vals[1], vals[2]),
            max_xyz=(vals[3], vals[4], vals[5]),
        )
        return SizeSpec(kind=kind, bbox=bbox)
    return SizeSpec(kind="auto")


def execute_with_boolean_fallback(
    code: str,
    strict_booleans: bool,
    timeout_s: float,
) -> tuple[ExecutionResult, str | None]:
    result = execute_program(
        ExecutionRequest(
            code=code,
            form="auto",
            strict_booleans=bool(strict_booleans),
            timeout_s=float(timeout_s),
        )
    )
    if result.ok or not strict_booleans or not (result.error or "").startswith("NothingCut"):
        return result, None
    soft = execute_program(
        ExecutionRequest(
            code=code,
            form="auto",
            strict_booleans=False,
            timeout_s=float(timeout_s),
        )
    )
    if not soft.ok:
        return result, None
    note = (
        "Warning: a boolean edit missed its target, so the model was rebuilt with Strict Booleans off "
        f"and that edit was skipped. {result.error}"
    )
    return soft, note


def _format_receipt_and_result(
    receipt: GenerationReceipt | None,
    result: ExecutionResult,
    note: str | None = None,
) -> str:
    lines: list[str] = []
    if receipt is not None:
        tok_s = receipt.completion_tokens / max(receipt.elapsed_s, 1e-3)
        lines.append(
            f"Generation: {receipt.mode} | precision={receipt.precision} | "
            f"prompt={receipt.prompt_tokens} tok | output={receipt.completion_tokens} tok "
            f"({receipt.elapsed_s:.1f}s, {tok_s:.1f} tok/s)"
        )
        lines.append(f"Header: {receipt.header_json}")
    if result.ok and result.glb_path is not None:
        lines.append(
            f"Build OK ({result.elapsed_s:.2f}s) | form={result.resolved_form} | "
            f"meshes={result.mesh_count} | vertices={result.vertex_count} | "
            f"triangles={result.face_count} | materials={result.material_count}"
        )
        lines.append(f"GLB: {result.glb_path}")
        if result.code_path is not None:
            lines.append(f"Code: {result.code_path}")
        if note:
            lines.append(note)
    else:
        lines.append(f"Build FAILED ({result.elapsed_s:.2f}s): {result.error or 'unknown error'}")
        if result.code_path is not None:
            lines.append(f"Code: {result.code_path}")
    if result.stdout:
        lines.append(f"Stdout:\n{result.stdout}")
    if result.stderr and not result.ok:
        lines.append(f"Details:\n{result.stderr}")
    return "\n".join(lines)


def build_app(
    engine: DustEngine | None = None,
    *,
    default_precision: PrecisionChoice | None = None,
    save_picker: save_dialog.SavePicker | None = None,
    extra_allowed_save_roots: Sequence[Path] | None = None,
) -> gr.Blocks:
    dust_engine = engine if engine is not None else DustEngine()
    initial_choice: PrecisionChoice = default_precision or "auto"
    active_picker: save_dialog.SavePicker = (
        save_picker if save_picker is not None else save_dialog.open_native_save_dialog
    )
    save_roots: list[Path] = [
        DEFAULT_OUTPUT_DIR,
        save_dialog.gradio_cache_dir(),
        *(Path(p) for p in (extra_allowed_save_roots or ())),
    ]

    def save_file_as(payload_json: str) -> str:
        return save_dialog.handle_save_request(
            payload_json,
            allowed_roots=save_roots,
            picker=active_picker,
        )

    def _run_stream_and_execute(
        req: GenerationRequest,
        precision_val: str,
        strict_booleans_val: bool,
        timeout_val: float,
    ) -> Iterator[tuple[Any, str, Any, Any, str]]:
        prec_choice: PrecisionChoice = (
            precision_val
            if precision_val in ("auto", "nf4", "bf16", "int8")
            else initial_choice
        )
        resolved_preview = dust_engine.resolve_target_precision(prec_choice)
        vram_text = vram_status_text()
        LOGGER.info(
            "Generation start | mode=%s | choice=%s | resolved=%s | %s",
            req.mode,
            prec_choice,
            resolved_preview,
            vram_text,
        )
        yield (
            gr.skip(),
            gr.skip(),
            gr.skip(),
            gr.skip(),
            (
                f"Loading {resolve_model_source()} ({prec_choice} -> {resolved_preview}) "
                f"and starting Sand3D generation...\n{vram_text}"
            ),
        )

        final_code = ""
        final_receipt: GenerationReceipt | None = None
        last_ui_push = 0.0
        try:
            for partial_code, receipt in dust_engine.stream_generate(req, precision=prec_choice):
                final_code = partial_code
                now = time.monotonic()
                if receipt is not None:
                    final_receipt = receipt
                    yield (
                        gr.skip(),
                        final_code,
                        gr.skip(),
                        gr.skip(),
                        (
                            f"Generated {receipt.completion_tokens} tokens in {receipt.elapsed_s:.1f}s. "
                            "Executing Sand3D program in isolated Blender worker..."
                        ),
                    )
                elif now - last_ui_push >= 0.08:
                    last_ui_push = now
                    yield (
                        gr.skip(),
                        partial_code,
                        gr.skip(),
                        gr.skip(),
                        f"Streaming Sand3D code ({len(partial_code)} chars)...",
                    )
        except Exception as exc:
            LOGGER.exception(
                "Generation failed | mode=%s | choice=%s | %s",
                req.mode,
                prec_choice,
                vram_status_text(),
            )
            yield (
                gr.skip(),
                final_code if final_code else gr.skip(),
                gr.skip(),
                gr.skip(),
                f"Generation failed: {type(exc).__name__}: {exc}",
            )
            return

        exec_res, fallback_note = execute_with_boolean_fallback(
            final_code, strict_booleans_val, timeout_val
        )
        LOGGER.info(
            "Execution complete | ok=%s | form=%s | glb=%s | py=%s | err=%s",
            exec_res.ok,
            exec_res.resolved_form,
            exec_res.glb_path,
            exec_res.code_path,
            exec_res.error,
        )
        glb_str = str(exec_res.glb_path) if exec_res.ok and exec_res.glb_path else None
        py_str = str(exec_res.code_path) if exec_res.code_path else None
        code_out = exec_res.cleaned_code or final_code
        summary = _format_receipt_and_result(final_receipt, exec_res, fallback_note)
        yield glb_str, code_out, glb_str, py_str, summary

    def on_generate_text(
        prompt_text: str,
        precision_val: str,
        form_val: str,
        joints_val: bool,
        temp_val: float,
        seed_val: float,
        max_tokens_val: float,
        size_mode_val: str,
        largest_dim_val: float | None,
        min_x: float | None,
        min_y: float | None,
        min_z: float | None,
        max_x: float | None,
        max_y: float | None,
        max_z: float | None,
        strict_booleans_val: bool,
        timeout_val: float,
    ) -> Iterator[tuple[Any, str, Any, Any, str]]:
        try:
            size_spec = _build_size_spec(
                size_mode_val, largest_dim_val, min_x, min_y, min_z, max_x, max_y, max_z
            )
            form_typed: FormMode = "flat" if form_val == "flat" else "parts"
            header = HeaderSpec(form=form_typed, joints=bool(joints_val), size=size_spec)
            req = GenerationRequest(
                mode="text",
                header=header,
                text=prompt_text or "",
                temperature=float(temp_val),
                seed=int(seed_val or 0),
                max_new_tokens=int(max_tokens_val),
            )
        except Exception as exc:
            yield None, "", None, None, f"Invalid input: {exc}"
            return
        yield from _run_stream_and_execute(req, precision_val, strict_booleans_val, timeout_val)

    def on_generate_single_image(
        image: Image.Image | None,
        preserve_res: bool,
        instruction_text: str,
        precision_val: str,
        form_val: str,
        joints_val: bool,
        temp_val: float,
        seed_val: float,
        max_tokens_val: float,
        size_mode_val: str,
        largest_dim_val: float | None,
        min_x: float | None,
        min_y: float | None,
        min_z: float | None,
        max_x: float | None,
        max_y: float | None,
        max_z: float | None,
        strict_booleans_val: bool,
        timeout_val: float,
    ) -> Iterator[tuple[Any, str, Any, Any, str]]:
        if image is None:
            yield None, "", None, None, "Invalid input: upload an image before generating."
            return
        try:
            size_spec = _build_size_spec(
                size_mode_val, largest_dim_val, min_x, min_y, min_z, max_x, max_y, max_z
            )
            form_typed: FormMode = "flat" if form_val == "flat" else "parts"
            header = HeaderSpec(form=form_typed, joints=bool(joints_val), size=size_spec)
            views = ViewSpec(
                images=(image,),
                preserve_resolution=bool(preserve_res),
                image_instruction=instruction_text or "",
            )
            req = GenerationRequest(
                mode="single_image",
                header=header,
                views=views,
                temperature=float(temp_val),
                seed=int(seed_val or 0),
                max_new_tokens=int(max_tokens_val),
            )
        except Exception as exc:
            yield None, "", None, None, f"Invalid input: {exc}"
            return
        yield from _run_stream_and_execute(req, precision_val, strict_booleans_val, timeout_val)

    def on_generate_multi_image(
        view_a: Image.Image | None,
        view_b: Image.Image | None,
        view_c: Image.Image | None,
        view_d: Image.Image | None,
        preserve_res: bool,
        shuffle_val: bool,
        order_seed_val: str,
        instruction_text: str,
        precision_val: str,
        form_val: str,
        joints_val: bool,
        temp_val: float,
        seed_val: float,
        max_tokens_val: float,
        size_mode_val: str,
        largest_dim_val: float | None,
        min_x: float | None,
        min_y: float | None,
        min_z: float | None,
        max_x: float | None,
        max_y: float | None,
        max_z: float | None,
        strict_booleans_val: bool,
        timeout_val: float,
    ) -> Iterator[tuple[Any, str, Any, Any, str]]:
        uploaded = tuple(im for im in (view_a, view_b, view_c, view_d) if im is not None)
        if not uploaded:
            yield None, "", None, None, "Invalid input: upload between 1 and 4 view images."
            return
        try:
            size_spec = _build_size_spec(
                size_mode_val, largest_dim_val, min_x, min_y, min_z, max_x, max_y, max_z
            )
            form_typed: FormMode = "flat" if form_val == "flat" else "parts"
            header = HeaderSpec(form=form_typed, joints=bool(joints_val), size=size_spec)
            views = ViewSpec(
                images=uploaded,
                preserve_resolution=bool(preserve_res),
                shuffle_views=bool(shuffle_val),
                order_seed=(order_seed_val or "0").strip() or "0",
                image_instruction=instruction_text or "",
            )
            req = GenerationRequest(
                mode="multi_image",
                header=header,
                views=views,
                temperature=float(temp_val),
                seed=int(seed_val or 0),
                max_new_tokens=int(max_tokens_val),
            )
        except Exception as exc:
            yield None, "", None, None, f"Invalid input: {exc}"
            return
        yield from _run_stream_and_execute(req, precision_val, strict_booleans_val, timeout_val)

    def on_rebuild_code(
        edited_code: str,
        strict_booleans_val: bool,
        timeout_val: float,
    ) -> Iterator[tuple[Any, str, Any, Any, str]]:
        if not (edited_code or "").strip():
            yield None, edited_code or "", None, None, "Code editor is empty."
            return
        yield (
            gr.skip(),
            edited_code,
            gr.skip(),
            gr.skip(),
            "Rebuilding 3D asset from edited Sand3D Python code...",
        )
        res, fallback_note = execute_with_boolean_fallback(
            edited_code, strict_booleans_val, timeout_val
        )
        glb_str = str(res.glb_path) if res.ok and res.glb_path else None
        py_str = str(res.code_path) if res.code_path else None
        summary = _format_receipt_and_result(None, res, fallback_note)
        yield glb_str, res.cleaned_code or edited_code, glb_str, py_str, summary

    def on_unload_model() -> str:
        return dust_engine.unload()

    def present_model3d(glb_path: str | None) -> str | None:
        cleaned = (glb_path or "").strip()
        return cleaned if cleaned else None

    def on_size_mode_change(mode_val: str) -> tuple[Any, Any]:
        return (
            gr.update(visible=(mode_val == "largest_dimension")),
            gr.update(visible=(mode_val == "bbox")),
        )

    with gr.Blocks(title="Dust3D - Sandflow Dust 9B Studio", fill_width=True) as demo:
        gr.Markdown(
            "# Dust3D Studio (`Sandflow/dust-research-v1-9b`)\n"
            "Generate editable **Sand3D** Python programs and PBR **glTF 2.0 (`.glb`)** models "
            "from text descriptions, a single image / reference sheet, or up to 4 multi-view images."
        )

        with gr.Row():
            with gr.Column(scale=5):
                with gr.Tabs():
                    with gr.Tab("Text to 3D"):
                        text_prompt = gr.Textbox(
                            label="3D Object Description",
                            placeholder="Describe the object's parts, geometry, dimensions (mm), and materials...",
                            lines=5,
                            value=PRESET_MUG,
                        )
                        gr.Markdown("**Presets:**")
                        with gr.Row():
                            btn_preset_mug = gr.Button("Coffee Mug", size="sm")
                            btn_preset_lamp = gr.Button("Articulated Desk Lamp", size="sm")
                            btn_preset_bracket = gr.Button("Ribbed CAD Bracket (flat)", size="sm")
                            btn_preset_guitar = gr.Button("Electric Guitar", size="sm")
                        btn_gen_text = gr.Button("Generate 3D from Text", variant="primary")

                    with gr.Tab("Single Image to 3D"):
                        single_img = gr.Image(
                            type="pil",
                            image_mode="RGBA",
                            label="Input Image or Orthographic Reference Sheet",
                            height=300,
                        )
                        single_preserve_res = gr.Checkbox(
                            value=False,
                            label="Reference sheet mode (preserve up to 768x768 resolution for turnaround sheets & dimension labels)",
                        )
                        single_instruction = gr.Textbox(
                            label="Optional Image Instruction",
                            placeholder="Optional guidance (e.g. target material preset or unseen rear geometry)",
                            lines=2,
                        )
                        if EXAMPLE_TEAPOT.exists():
                            btn_load_teapot = gr.Button("Load Example Teapot", size="sm")
                        else:
                            btn_load_teapot = None
                        btn_gen_single = gr.Button("Generate 3D from Image", variant="primary")

                    with gr.Tab("Multi-Image to 3D (2-4 Views)"):
                        gr.Markdown(
                            "Upload 2 to 4 views in Dust canonical corner order "
                            "(or 2-4 uncalibrated turntable photos with white/alpha background):"
                        )
                        with gr.Row():
                            view_a = gr.Image(
                                type="pil",
                                image_mode="RGBA",
                                label="View A: Az 45, El +35.26",
                                height=200,
                            )
                            view_b = gr.Image(
                                type="pil",
                                image_mode="RGBA",
                                label="View B: Az 225, El +35.26",
                                height=200,
                            )
                        with gr.Row():
                            view_c = gr.Image(
                                type="pil",
                                image_mode="RGBA",
                                label="View C: Az 135, El -35.26",
                                height=200,
                            )
                            view_d = gr.Image(
                                type="pil",
                                image_mode="RGBA",
                                label="View D: Az 315, El -35.26",
                                height=200,
                            )
                        multi_preserve_res = gr.Checkbox(
                            value=False,
                            label="High-detail view resolution (768x768 budget per view)",
                        )
                        with gr.Row():
                            shuffle_views = gr.Checkbox(
                                value=False,
                                label="Shuffle view order",
                            )
                            order_seed = gr.Textbox(
                                value="0",
                                label="Order Seed",
                                scale=1,
                            )
                        multi_instruction = gr.Textbox(
                            label="Optional Multi-View Instruction",
                            placeholder="Optional scale, material, or mechanism guidance...",
                            lines=2,
                        )
                        btn_gen_multi = gr.Button("Generate 3D from Views", variant="primary")

                with gr.Row():
                    precision_radio = gr.Radio(
                        choices=["auto", "nf4", "bf16", "int8"],
                        value=initial_choice,
                        label="VRAM Precision",
                        info="auto (live VRAM/RAM check), nf4 (~7.5 GB, fast 4-bit), bf16 (~19.5 GB, >=21.5 GB free VRAM), int8 (~11.5 GB)",
                        scale=3,
                    )
                    btn_unload = gr.Button("Unload Model from VRAM", size="sm", scale=1)

                with gr.Row():
                    form_radio = gr.Radio(
                        choices=["parts", "flat"],
                        value="parts",
                        label="Program Form",
                        info="parts: named assembly functions | flat: sequential CAD script",
                        scale=2,
                    )
                    joints_chk = gr.Checkbox(
                        value=False,
                        label="Articulated Joints (joints=true)",
                        scale=1,
                    )

                with gr.Accordion("Sampling, Scale & Execution", open=False):
                    with gr.Row():
                        temp_slider = gr.Slider(
                            minimum=0.0,
                            maximum=0.6,
                            value=0.0,
                            step=0.05,
                            label="Temperature (0.0 = greedy deterministic)",
                        )
                        seed_num = gr.Number(
                            value=0,
                            precision=0,
                            minimum=0,
                            step=1,
                            label="Sampling Seed",
                        )
                    max_tokens_slider = gr.Slider(
                        minimum=512,
                        maximum=32768,
                        value=16384,
                        step=512,
                        label="Max New Tokens",
                    )
                    size_mode_radio = gr.Radio(
                        choices=["auto", "largest_dimension", "bbox"],
                        value="auto",
                        label="Size Constraint (mm, integers only; mutually exclusive)",
                    )
                    largest_dim_num = gr.Number(
                        value=150,
                        precision=0,
                        minimum=1,
                        step=1,
                        label="Largest Dimension (mm)",
                        visible=False,
                    )
                    with gr.Column(visible=False) as bbox_group:
                        with gr.Row():
                            bbox_min_x = gr.Number(value=-50, precision=0, step=1, label="Min X (mm)")
                            bbox_min_y = gr.Number(value=-50, precision=0, step=1, label="Min Y (mm)")
                            bbox_min_z = gr.Number(value=0, precision=0, step=1, label="Min Z (mm)")
                        with gr.Row():
                            bbox_max_x = gr.Number(value=50, precision=0, step=1, label="Max X (mm)")
                            bbox_max_y = gr.Number(value=50, precision=0, step=1, label="Max Y (mm)")
                            bbox_max_z = gr.Number(value=100, precision=0, step=1, label="Max Z (mm)")
                    with gr.Row():
                        strict_bool_chk = gr.Checkbox(
                            value=True,
                            label="Strict Booleans",
                        )
                        timeout_slider = gr.Slider(
                            minimum=15,
                            maximum=600,
                            value=240,
                            step=15,
                            label="Worker Timeout (s)",
                        )

            with gr.Column(scale=6):
                viewer_3d = gr.Model3D(
                    label="3D Preview (glTF 2.0 / .glb, meters)",
                    height=430,
                    clear_color=(0.12, 0.13, 0.16, 1.0),
                )
                with gr.Row():
                    download_glb = gr.File(label="Download .glb", interactive=False)
                    download_py = gr.File(label="Download .py", interactive=False)
                code_editor = gr.Code(
                    value="",
                    language="python",
                    interactive=True,
                    lines=20,
                    max_lines=30,
                    label="Sand3D Python Code (Live Token Stream & Direct Edit)",
                )
                btn_rebuild = gr.Button(
                    "Rebuild 3D from Edited Code",
                    variant="secondary",
                )
                status_box = gr.Textbox(
                    label="Receipt & Execution Log",
                    value=(
                        f"Ready. Model path: {DEFAULT_MODEL_DIR} | "
                        f"Precision: {initial_choice} (recommended: {recommended_precision()})"
                    ),
                    lines=6,
                    max_lines=12,
                    interactive=False,
                )

        save_request_box = gr.Textbox(value="", visible=False)
        save_result_box = gr.Textbox(value="", visible=False)
        save_trigger = gr.Button(visible=False)
        save_trigger.click(
            fn=save_file_as,
            inputs=[save_request_box],
            outputs=[save_result_box],
            api_name="save_file_as",
            queue=False,
            concurrency_limit=None,
        )
        demo.load(fn=None, js=save_dialog.SAVE_AS_JS)

        size_mode_radio.change(
            fn=on_size_mode_change,
            inputs=[size_mode_radio],
            outputs=[largest_dim_num, bbox_group],
        )

        btn_preset_mug.click(
            fn=lambda: (PRESET_MUG, "parts", False),
            outputs=[text_prompt, form_radio, joints_chk],
        )
        btn_preset_lamp.click(
            fn=lambda: (PRESET_LAMP, "parts", True),
            outputs=[text_prompt, form_radio, joints_chk],
        )
        btn_preset_bracket.click(
            fn=lambda: (PRESET_BRACKET, "flat", False),
            outputs=[text_prompt, form_radio, joints_chk],
        )
        btn_preset_guitar.click(
            fn=lambda: (PRESET_GUITAR, "parts", False),
            outputs=[text_prompt, form_radio, joints_chk],
        )

        if btn_load_teapot is not None:
            btn_load_teapot.click(
                fn=lambda: Image.open(EXAMPLE_TEAPOT),
                outputs=[single_img],
            )

        glb_path_box = gr.Textbox(value="", visible=False, label="Generated GLB Path")
        shared_inputs = [
            precision_radio,
            form_radio,
            joints_chk,
            temp_slider,
            seed_num,
            max_tokens_slider,
            size_mode_radio,
            largest_dim_num,
            bbox_min_x,
            bbox_min_y,
            bbox_min_z,
            bbox_max_x,
            bbox_max_y,
            bbox_max_z,
            strict_bool_chk,
            timeout_slider,
        ]
        stream_outputs = [
            glb_path_box,
            code_editor,
            download_glb,
            download_py,
            status_box,
        ]

        btn_gen_text.click(
            fn=on_generate_text,
            inputs=[text_prompt, *shared_inputs],
            outputs=stream_outputs,
        ).then(
            fn=present_model3d,
            inputs=[glb_path_box],
            outputs=[viewer_3d],
        )
        btn_gen_single.click(
            fn=on_generate_single_image,
            inputs=[single_img, single_preserve_res, single_instruction, *shared_inputs],
            outputs=stream_outputs,
        ).then(
            fn=present_model3d,
            inputs=[glb_path_box],
            outputs=[viewer_3d],
        )
        btn_gen_multi.click(
            fn=on_generate_multi_image,
            inputs=[
                view_a,
                view_b,
                view_c,
                view_d,
                multi_preserve_res,
                shuffle_views,
                order_seed,
                multi_instruction,
                *shared_inputs,
            ],
            outputs=stream_outputs,
        ).then(
            fn=present_model3d,
            inputs=[glb_path_box],
            outputs=[viewer_3d],
        )
        btn_rebuild.click(
            fn=on_rebuild_code,
            inputs=[code_editor, strict_bool_chk, timeout_slider],
            outputs=stream_outputs,
        ).then(
            fn=present_model3d,
            inputs=[glb_path_box],
            outputs=[viewer_3d],
        )
        btn_unload.click(
            fn=on_unload_model,
            outputs=[status_box],
        )

    return demo


def main() -> None:
    parser = argparse.ArgumentParser(description="Launch the Dust3D Gradio studio.")
    parser.add_argument("--host", default=os.environ.get("GRADIO_SERVER_NAME", "127.0.0.1"))
    parser.add_argument("--port", type=int, default=int(os.environ.get("GRADIO_SERVER_PORT", "7860")))
    parser.add_argument("--share", action="store_true", help="Create a public Gradio share link.")
    parser.add_argument("--inbrowser", action="store_true", help="Open browser automatically on launch.")
    args = parser.parse_args()

    DEFAULT_OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    demo = build_app()
    demo.launch(
        server_name=args.host,
        server_port=normalize_server_port(args.port),
        share=args.share,
        inbrowser=args.inbrowser,
        allowed_paths=[str(DEFAULT_OUTPUT_DIR)],
    )


if __name__ == "__main__":
    main()
