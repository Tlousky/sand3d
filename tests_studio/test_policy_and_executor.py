from __future__ import annotations

import json
from pathlib import Path
import struct
from typing import Any

import pytest
import sand3d
import trimesh

from dust_app import policy
from dust_app.domain import ExecutionRequest
from dust_app.executor import execute_program


def parse_glb(glb_path: Path) -> tuple[bytes, int, dict[str, Any], bytes]:
    raw = glb_path.read_bytes()
    assert len(raw) >= 28
    magic, version, total_len = struct.unpack_from("<4sII", raw, 0)
    assert magic == b"glTF"
    assert version == 2
    assert total_len == len(raw)

    json_len, json_type = struct.unpack_from("<II", raw, 12)
    assert json_type == 0x4E4F534A
    json_end = 20 + json_len
    gltf_json = json.loads(raw[20:json_end].decode("utf-8"))

    bin_len, bin_type = struct.unpack_from("<II", raw, json_end)
    assert bin_type == 0x004E4942
    bin_blob = raw[json_end + 8 : json_end + 8 + bin_len]
    return magic, version, gltf_json, bin_blob


def test_sand3d_public_matches_installed_sand3d_all() -> None:
    installed_all = frozenset(sand3d.__all__)
    assert policy.SAND3D_PUBLIC == installed_all - {"export", "fingerprint"}


def test_clean_program_strips_tokens_think_and_fences() -> None:
    raw = (
        "<think>Planning geometry...</think>\n"
        "```python\n"
        "import sand3d as s3d\n"
        "b = s3d.box('b', 10, 20, 30)\n"
        "```<|im_end|><|endoftext|>"
    )
    assert policy.clean_program(raw) == (
        "import sand3d as s3d\nb = s3d.box('b', 10, 20, 30)"
    )


def test_policy_accepts_valid_programs_and_strips_text_font() -> None:
    parts_code = """
import math
import numpy as np
from mathutils import Vector
import sand3d as s3d

HEIGHT = 90

def build_badge():
    plate = s3d.box("plate", 60, 30, 4)
    label = s3d.extrude("label", s3d.text("DUST", 10, font="C:/Windows/Fonts/arial.ttf"), h=2)
    s3d.at(label, z=4)
    s3d.material(plate, "brass")
    s3d.material(label, "plastic", color="#ffffff")
    return s3d.assembly("badge", plate, label)
"""
    sanitized = policy.check(parts_code)
    assert "arial.ttf" not in sanitized
    assert "font=" not in sanitized
    assert policy.detect_form(sanitized) == "parts"

    flat_pos_font = """
from sky3d import text, extrude
outline = text("A", 12, "/usr/share/fonts/foo.otf")
solid = extrude("letter", outline, h=3)
"""
    sanitized_flat = policy.check(flat_pos_font)
    assert "foo.otf" not in sanitized_flat
    assert policy.detect_form(sanitized_flat) == "flat"


@pytest.mark.parametrize(
    "malicious_code",
    [
        "import os\nos.system('whoami')",
        "import socket\nsocket.socket()",
        "import subprocess",
        "import bpy\nbpy.ops.wm.quit_blender()",
        "from pathlib import Path",
        "from . import worker",
        "from math import *",
        "open('secret.txt', 'w')",
        "eval('1 + 1')",
        "exec('x = 1')",
        "compile('x = 1', 'a', 'exec')",
        "__import__('os')",
        "(1).__class__.__bases__",
        "g = (x for x in (1, 2))\ng.gi_frame.f_builtins",
        "import sand3d as s3d\ns3d._core",
        "import sand3d as s3d\ns3d.sys.exit(1)",
        "import sand3d as s3d\ns3d.pathlib.Path('.')",
        "import sand3d as s3d\ns3d.edit.bpy.ops.wm.save_as_mainfile(filepath='x.blend')",
        "import sand3d as s3d\nb = s3d.box('b', 10, 10, 10)\ns3d.export(b, 'evil.glb')",
        "from sand3d import export",
        "import numpy as np\nnp.load('weights.npy')",
        "import numpy as np\nnp.loadtxt('data.csv')",
        "import numpy as np\nnp.fromfile('raw.bin')",
        "import numpy as np\nnp.memmap('raw.bin', dtype='float32', mode='w+', shape=(4,))",
        "import numpy as np\nnp.zeros(4).tofile('dump.bin')",
        "C = type('Dynamic', (), {})",
    ],
)
def test_policy_rejects_forbidden_constructs(malicious_code: str) -> None:
    with pytest.raises(policy.PolicyViolation):
        policy.check(malicious_code)


def test_end_to_end_parts_execution_with_booleans_and_materials(tmp_path: Path) -> None:
    parts_program = """
import math
import sand3d as s3d

def chalice():
    cup = build_cup()
    stem = build_stem()
    stray = s3d.box("stray_helper", 5, 5, 5)
    return s3d.assembly("chalice", cup, stem)

def build_cup():
    outer = s3d.cylinder("cup_outer", d=70, h=60)
    cavity = s3d.cylinder("cup_inner", d=62, h=52)
    s3d.at(cavity, z=8)
    bowl = s3d.cut(outer, cavity)
    bowl = s3d.fillet(bowl, 2)
    s3d.at(bowl, z=50)
    s3d.material(bowl, "brass", roughness=0.22)
    return bowl

def build_stem():
    pedestal = s3d.cylinder("pedestal", d=56, h=8)
    pillar = s3d.cylinder("pillar", d=16, h=44)
    s3d.at(pillar, z=7)
    joined = s3d.join(pedestal, pillar)
    s3d.material(
        joined,
        "ceramic",
        color=lambda x, y, z: (0.2 + 0.01 * z, 0.4, 1.25 * abs(math.cos(z * 0.05))),
    )
    return joined
"""
    res = execute_program(
        ExecutionRequest(code=parts_program, form="auto", strict_booleans=True),
        output_dir=tmp_path,
    )
    assert res.ok, f"parts execution failed: {res.error}\n{res.stderr}"
    assert res.resolved_form == "parts"
    assert res.glb_path is not None and res.glb_path.exists()
    assert res.code_path is not None and res.code_path.exists()
    assert res.mesh_count == 2
    assert res.face_count > 50
    assert res.material_count == 2

    magic, version, gltf_json, bin_blob = parse_glb(res.glb_path)
    assert magic == b"glTF"
    assert version == 2
    assert len(bin_blob) > 0

    meshes = gltf_json["meshes"]
    materials = gltf_json["materials"]
    nodes = gltf_json["nodes"]
    assert isinstance(meshes, list) and len(meshes) == 2
    assert isinstance(materials, list) and len(materials) == 2
    node_names = {n["name"] for n in nodes}
    assert "stray_helper" not in node_names
    for mesh in meshes:
        prims = mesh["primitives"]
        assert len(prims) >= 1
        assert "POSITION" in prims[0]["attributes"]
        assert "NORMAL" in prims[0]["attributes"]
        assert "material" in prims[0]

    has_vertex_colors = any(
        "COLOR_0" in m["primitives"][0]["attributes"] for m in meshes
    )
    assert has_vertex_colors

    scene = trimesh.load(res.glb_path, file_type="glb")
    assert isinstance(scene, trimesh.Scene)
    assert len(scene.geometry) == 2
    extents = scene.extents
    assert 0.065 < float(extents[0]) < 0.075
    assert 0.105 < float(extents[1]) < 0.115


def test_end_to_end_flat_cad_execution(tmp_path: Path) -> None:
    flat_program = """
import sand3d as s3d

plate = s3d.extrude("base_plate", s3d.rect(100, 60, r=6), h=10)
plate = s3d.hole(plate, d=8, on=[(-38, -18), (38, -18), (-38, 18), (38, 18)])
plate = s3d.chamfer(plate, 1)
s3d.material(plate, "aluminium")

boss = s3d.tube("center_boss", d=32, d_in=18, h=22)
s3d.at(boss, z=10)
s3d.material(boss, "steel")

mark = s3d.extrude("stamp", s3d.text("M8", 8, font="missing_font_ignored.ttf"), h=1.5)
s3d.at(mark, y=-18, z=10)
s3d.material(mark, "painted_metal")
"""
    res = execute_program(
        ExecutionRequest(code=flat_program, form="auto", strict_booleans=True),
        output_dir=tmp_path,
    )
    assert res.ok, f"flat execution failed: {res.error}\n{res.stderr}"
    assert res.resolved_form == "flat"
    assert res.glb_path is not None and res.glb_path.exists()
    assert res.mesh_count == 3
    assert res.material_count == 3
    assert "missing_font_ignored.ttf" not in res.cleaned_code

    magic, _ver, gltf_json, bin_blob = parse_glb(res.glb_path)
    assert magic == b"glTF"
    assert len(bin_blob) > 0
    assert len(gltf_json["meshes"]) == 3
    assert len(gltf_json["materials"]) == 3

    scene = trimesh.load(res.glb_path, file_type="glb")
    assert isinstance(scene, trimesh.Scene)
    assert len(scene.geometry) == 3


@pytest.mark.parametrize(
    "dynamic_escape_code",
    [
        "import sand3d as s3d\nb = s3d.box('b', 10, 10, 10)\ngetattr(s3d, 's' + 'ys')",
        "import sand3d as s3d\nb = s3d.box('b', 10, 10, 10)\ngetattr(s3d, 'ex' + 'port')(b, 'x.glb')",
        "import numpy as np\ngetattr(np, 'lo' + 'ad')('x.npy')",
        "import sand3d as s3d\ngetattr(1, '__cl' + 'ass__')",
        "import sand3d as s3d\nt = type\nt(*('Evil', (), {}))",
    ],
)
def test_runtime_blocks_dynamic_escapes_in_worker(
    dynamic_escape_code: str,
    tmp_path: Path,
) -> None:
    res = execute_program(
        ExecutionRequest(code=dynamic_escape_code, form="flat"),
        output_dir=tmp_path,
    )
    assert not res.ok
    assert res.glb_path is None
    assert res.error is not None
    assert "PermissionError" in res.error


def test_strict_booleans_rejects_missed_cut(tmp_path: Path) -> None:
    missed_cut_code = """
import sand3d as s3d

base = s3d.box("base", 20, 20, 20)
far_tool = s3d.box("tool", 10, 10, 10)
s3d.at(far_tool, x=200)
base = s3d.cut(base, far_tool)
"""
    strict_res = execute_program(
        ExecutionRequest(code=missed_cut_code, form="flat", strict_booleans=True),
        output_dir=tmp_path,
    )
    assert not strict_res.ok
    assert strict_res.error is not None
    assert "NothingCut" in strict_res.error


def test_numpy_submodules_and_helper_class_in_parts_worker(tmp_path: Path) -> None:
    code = """
import numpy.random
import numpy.linalg
from numpy.linalg import norm
import sand3d as s3d

class DimSpec:
    def __init__(self, width: float, height: float) -> None:
        self.width = width
        self.height = height

def build_pillar():
    rng = numpy.random.default_rng(7)
    jitter = float(rng.uniform(0.0, 1.0))
    diag = float(norm([30.0, 40.0])) + float(numpy.linalg.norm([3.0, 4.0]))
    spec = DimSpec(diag + jitter, 60.0)
    col = s3d.box("pillar", spec.width, spec.width, spec.height)
    s3d.material(col, "marble")
    return col
"""
    assert policy.detect_form(code) == "parts"
    res = execute_program(
        ExecutionRequest(code=code, form="auto"),
        output_dir=tmp_path,
    )
    assert res.ok, f"helper class / numpy submodule build failed: {res.error}\n{res.stderr}"
    assert res.resolved_form == "parts"
    assert res.glb_path is not None and res.glb_path.exists()
    assert res.mesh_count == 1
