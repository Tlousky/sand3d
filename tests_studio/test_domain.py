from __future__ import annotations

import json
from pathlib import Path
import subprocess
import sys

from PIL import Image
from typing import Any

import pytest

from dust_app.domain import (
    VISION_TOKEN,
    BBoxSpec,
    ExecutionRequest,
    GenerationRequest,
    HeaderSpec,
    SizeSpec,
    ViewSpec,
    photo_size,
    prepare_view,
    white_background,
)


def test_domain_module_has_zero_heavy_imports() -> None:
    root_dir = Path(__file__).resolve().parent.parent
    proc = subprocess.run(
        [
            sys.executable,
            "-c",
            (
                "import sys, dust_app.domain; "
                "loaded = [m for m in ('torch', 'bpy', 'gradio') if m in sys.modules]; "
                "assert not loaded, f'unexpected heavy imports: {loaded}'"
            ),
        ],
        cwd=str(root_dir),
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr


def test_header_key_order_and_json_formatting() -> None:
    default_hdr = HeaderSpec()
    assert list(default_hdr.to_dict().keys()) == [
        "task",
        "lang",
        "version",
        "form",
        "joints",
    ]
    assert default_hdr.to_json() == (
        '{"task":"generate","lang":"sand3d","version":"1.x.x","form":"parts","joints":false}'
    )

    dim_hdr = HeaderSpec(
        form="flat",
        joints=True,
        size=SizeSpec(kind="largest_dimension", largest_dimension=180),
    )
    assert list(dim_hdr.to_dict().keys()) == [
        "task",
        "lang",
        "version",
        "form",
        "joints",
        "largest_dimension",
    ]
    raw_dim = dim_hdr.to_json()
    assert '"largest_dimension":180}' in raw_dim
    assert "180." not in raw_dim
    assert '"bbox"' not in raw_dim

    bbox_hdr = HeaderSpec(
        form="parts",
        joints=False,
        size=SizeSpec(
            kind="bbox",
            bbox=BBoxSpec(min_xyz=(-40, -30, 0), max_xyz=(40, 30, 120)),
        ),
    )
    assert list(bbox_hdr.to_dict().keys()) == [
        "task",
        "lang",
        "version",
        "form",
        "joints",
        "bbox",
    ]
    raw_bbox = bbox_hdr.to_json()
    assert '"bbox":{"min":[-40,-30,0],"max":[40,30,120]}' in raw_bbox
    assert '"largest_dimension"' not in raw_bbox
    parsed = json.loads(raw_bbox)
    assert parsed["bbox"] == {"min": [-40, -30, 0], "max": [40, 30, 120]}


def test_bbox_and_size_mutual_exclusion_and_integer_validation() -> None:
    with pytest.raises(ValueError, match="mutually exclusive"):
        SizeSpec(
            kind="largest_dimension",
            largest_dimension=100,
            bbox=BBoxSpec(min_xyz=(0, 0, 0), max_xyz=(10, 10, 10)),
        )

    with pytest.raises(ValueError):
        SizeSpec(kind="auto", largest_dimension=100)

    with pytest.raises(ValueError):
        SizeSpec(kind="largest_dimension", largest_dimension=0)

    bad_bool_dim: Any = True
    with pytest.raises(ValueError):
        SizeSpec(kind="largest_dimension", largest_dimension=bad_bool_dim)

    bad_float_dim: Any = 12.5
    with pytest.raises(ValueError):
        SizeSpec(kind="largest_dimension", largest_dimension=bad_float_dim)

    for bad_min, bad_max in (
        ((10, 0, 0), (10, 5, 5)),
        ((0, 5, 0), (5, 2, 5)),
        ((0, 0, 8), (5, 5, 8)),
    ):
        with pytest.raises(ValueError):
            BBoxSpec(min_xyz=bad_min, max_xyz=bad_max)

    bad_bool_min: Any = (True, 0, 0)
    with pytest.raises(ValueError):
        BBoxSpec(min_xyz=bad_bool_min, max_xyz=(5, 5, 5))


def test_white_background_and_factor_32_resizing() -> None:
    rgba = Image.new("RGBA", (64, 64), (0, 0, 0, 0))
    rgba.putpixel((10, 10), (200, 40, 60, 255))
    flattened = white_background(rgba)
    assert flattened.mode == "RGB"
    assert flattened.getpixel((0, 0)) == (255, 255, 255)
    assert flattened.getpixel((10, 10)) == (200, 40, 60)

    assert photo_size(500, 500, max_pixels=512 * 512) == (512, 512)
    assert photo_size(10, 15, max_pixels=512 * 512) == (32, 32)

    w_std, h_std = photo_size(1600, 1200, max_pixels=512 * 512)
    assert w_std % 32 == 0 and h_std % 32 == 0
    assert w_std * h_std <= 512 * 512

    w_sheet, h_sheet = photo_size(1600, 1200, max_pixels=768 * 768)
    assert w_sheet % 32 == 0 and h_sheet % 32 == 0
    assert w_sheet * h_sheet <= 768 * 768
    assert w_sheet * h_sheet > w_std * h_std

    sheet_src = Image.new("RGBA", (1024, 1024), (20, 40, 80, 255))
    prep_std = prepare_view(sheet_src, preserve_resolution=False)
    prep_ref = prepare_view(sheet_src, preserve_resolution=True)
    assert prep_std.size == (512, 512)
    assert prep_ref.size == (768, 768)


def test_chatml_prompt_text_mode() -> None:
    hdr = HeaderSpec(
        form="parts",
        joints=True,
        size=SizeSpec(kind="largest_dimension", largest_dimension=240),
    )
    req = GenerationRequest(mode="text", header=hdr, text="  An articulated desk lamp.  ")
    prompt, images = req.build_prompt()
    assert images == []
    expected = (
        "<|im_start|>system\n"
        "You are a Sandflow 3D model.<|im_end|>\n"
        "<|im_start|>user\n"
        '{"task":"generate","lang":"sand3d","version":"1.x.x","form":"parts","joints":true,"largest_dimension":240}\n\n'
        "An articulated desk lamp.<|im_end|>\n"
        "<|im_start|>assistant\n"
    )
    assert prompt == expected

    with pytest.raises(ValueError):
        GenerationRequest(mode="text", text="   ")

    with pytest.raises(ValueError):
        GenerationRequest(
            mode="text",
            text="A mug",
            views=ViewSpec(images=(Image.new("RGB", (64, 64)),)),
        )


def test_chatml_prompt_single_image_and_reference_sheet() -> None:
    src = Image.new("RGBA", (1000, 1000), (120, 30, 30, 255))
    req = GenerationRequest(
        mode="single_image",
        views=ViewSpec(
            images=(src,),
            preserve_resolution=True,
            image_instruction="  Keep wall thickness at 4 mm. ",
        ),
    )
    prompt, prepared = req.build_prompt()
    assert len(prepared) == 1
    assert prepared[0].size == (768, 768)
    expected = (
        "<|im_start|>system\n"
        "You are a Sandflow 3D model.<|im_end|>\n"
        "<|im_start|>user\n"
        '{"task":"generate","lang":"sand3d","version":"1.x.x","form":"parts","joints":false}\n\n'
        f"{VISION_TOKEN}\n\n"
        "Keep wall thickness at 4 mm.<|im_end|>\n"
        "<|im_start|>assistant\n"
    )
    assert prompt == expected


def test_chatml_prompt_four_views_ordered_and_shuffled() -> None:
    colors = [(255, 0, 0), (0, 255, 0), (0, 0, 255), (255, 255, 0)]
    views_abcd = tuple(Image.new("RGB", (64, 64), c) for c in colors)

    ordered_req = GenerationRequest(
        mode="multi_image",
        views=ViewSpec(images=views_abcd, shuffle_views=False),
    )
    prompt, ordered_imgs = ordered_req.build_prompt()
    assert len(ordered_imgs) == 4
    assert [im.getpixel((0, 0)) for im in ordered_imgs] == colors
    expected_tokens = "\n".join([VISION_TOKEN] * 4)
    assert f"\n\n{expected_tokens}<|im_end|>\n<|im_start|>assistant\n" in prompt

    shuffled_req = GenerationRequest(
        mode="multi_image",
        views=ViewSpec(images=views_abcd, shuffle_views=True, order_seed="seed-7"),
    )
    _, shuffled_a = shuffled_req.build_prompt()
    _, shuffled_b = shuffled_req.build_prompt()
    shuffled_colors = [im.getpixel((0, 0)) for im in shuffled_a]
    assert shuffled_colors == [im.getpixel((0, 0)) for im in shuffled_b]
    assert sorted(shuffled_colors) == sorted(colors)
    assert shuffled_colors != colors

    with pytest.raises(ValueError):
        ViewSpec(images=())

    with pytest.raises(ValueError):
        ViewSpec(images=tuple(Image.new("RGB", (32, 32)) for _ in range(5)))


def test_execution_request_validation() -> None:
    req = ExecutionRequest(code="import sand3d as s3d")
    assert req.form == "auto"
    assert req.unit_scale == 0.001
    with pytest.raises(ValueError):
        ExecutionRequest(code="x", timeout_s=0)
    with pytest.raises(ValueError):
        ExecutionRequest(code="x", unit_scale=-1.0)
