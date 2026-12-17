from __future__ import annotations

from dataclasses import dataclass
import json
import struct
from typing import Any, Sequence

import bpy
import numpy as np
import sand3d

ARRAY_BUFFER = 34962
ELEMENT_ARRAY_BUFFER = 34963
COMPONENT_UNSIGNED_INT = 5125
COMPONENT_FLOAT = 5126
GLB_MAGIC = b"glTF"
GLB_VERSION = 2
CHUNK_JSON = 0x4E4F534A
CHUNK_BIN = 0x004E4942


@dataclass(frozen=True)
class GlbStats:
    mesh_count: int
    vertex_count: int
    face_count: int
    material_count: int


def _append_aligned(buf: bytearray, payload: bytes) -> tuple[int, int]:
    while len(buf) % 4 != 0:
        buf.append(0)
    offset = len(buf)
    buf.extend(payload)
    length = len(payload)
    while len(buf) % 4 != 0:
        buf.append(0)
    return offset, length


def _build_gltf_material(
    mat: bpy.types.Material | None,
    cache: dict[str, int],
    materials_out: list[dict[str, Any]],
    extensions_used: set[str],
) -> int:
    if mat is None or sand3d.materials.TAG not in mat:
        key = "__default__"
        if key in cache:
            return cache[key]
        idx = len(materials_out)
        materials_out.append({
            "name": mat.name if mat is not None else "default",
            "pbrMetallicRoughness": {
                "baseColorFactor": [0.65, 0.67, 0.70, 1.0],
                "metallicFactor": 0.05,
                "roughnessFactor": 0.45,
            },
        })
        cache[key] = idx
        return idx

    tag = str(mat[sand3d.materials.TAG])
    cache_key = f"{mat.name}:{tag}"
    if cache_key in cache:
        return cache[cache_key]

    look = sand3d.materials.look(tag)
    rgba = sand3d.materials._linear(look["color"])
    opacity = max(0.0, min(1.0, float(look.get("opacity", 1.0))))
    metallic = max(0.0, min(1.0, float(look.get("metallic", 0.0))))
    roughness = max(0.0, min(1.0, float(look.get("roughness", 0.5))))

    gmat: dict[str, Any] = {
        "name": mat.name,
        "pbrMetallicRoughness": {
            "baseColorFactor": [float(rgba[0]), float(rgba[1]), float(rgba[2]), opacity],
            "metallicFactor": metallic,
            "roughnessFactor": roughness,
        },
    }
    if opacity < 1.0:
        gmat["alphaMode"] = "BLEND"
        gmat["doubleSided"] = True

    exts: dict[str, Any] = {}
    emission = float(look.get("emission", 0.0))
    if emission > 0.0:
        gmat["emissiveFactor"] = [float(rgba[0]), float(rgba[1]), float(rgba[2])]
        if abs(emission - 1.0) > 1e-4:
            exts["KHR_materials_emissive_strength"] = {"emissiveStrength": emission}
            extensions_used.add("KHR_materials_emissive_strength")

    transmission = float(look.get("transmission", 0.0))
    if transmission > 0.0:
        exts["KHR_materials_transmission"] = {
            "transmissionFactor": max(0.0, min(1.0, transmission)),
        }
        extensions_used.add("KHR_materials_transmission")
        gmat["doubleSided"] = True
        ior = float(look.get("ior", 1.5))
        if abs(ior - 1.5) > 1e-4:
            exts["KHR_materials_ior"] = {"ior": ior}
            extensions_used.add("KHR_materials_ior")

    coat = float(look.get("coat", 0.0))
    if coat > 0.0:
        exts["KHR_materials_clearcoat"] = {
            "clearcoatFactor": max(0.0, min(1.0, coat)),
            "clearcoatRoughnessFactor": 0.03,
        }
        extensions_used.add("KHR_materials_clearcoat")

    sheen = float(look.get("sheen", 0.0))
    if sheen > 0.0:
        sh = max(0.0, min(1.0, sheen))
        exts["KHR_materials_sheen"] = {
            "sheenColorFactor": [sh, sh, sh],
            "sheenRoughnessFactor": roughness,
        }
        extensions_used.add("KHR_materials_sheen")

    if exts:
        gmat["extensions"] = exts

    idx = len(materials_out)
    materials_out.append(gmat)
    cache[cache_key] = idx
    return idx


def export_glb(
    objects: Sequence[bpy.types.Object],
    *,
    unit_scale: float = 0.001,
) -> tuple[bytes, GlbStats]:
    mm_per_unit = float(getattr(sand3d._core, "MM", 1.0))
    scale = float(unit_scale) / (mm_per_unit if mm_per_unit > 0.0 else 1.0)

    seen_ptrs: set[int] = set()
    mesh_objects: list[bpy.types.Object] = []
    for ob in objects:
        if not isinstance(ob, bpy.types.Object) or ob.type != "MESH" or ob.data is None:
            continue
        ptr = ob.as_pointer()
        if ptr in seen_ptrs:
            continue
        seen_ptrs.add(ptr)
        mesh_objects.append(ob)

    bin_buf = bytearray()
    buffer_views: list[dict[str, Any]] = []
    accessors: list[dict[str, Any]] = []
    materials_out: list[dict[str, Any]] = []
    mat_cache: dict[str, int] = {}
    extensions_used: set[str] = set()
    meshes_out: list[dict[str, Any]] = []
    nodes_out: list[dict[str, Any]] = []

    total_verts = 0
    total_faces = 0

    def add_accessor(
        payload: bytes,
        *,
        target: int,
        component_type: int,
        count: int,
        acc_type: str,
        min_vals: list[float] | None = None,
        max_vals: list[float] | None = None,
    ) -> int:
        offset, length = _append_aligned(bin_buf, payload)
        bv_idx = len(buffer_views)
        buffer_views.append({
            "buffer": 0,
            "byteOffset": offset,
            "byteLength": length,
            "target": target,
        })
        acc: dict[str, Any] = {
            "bufferView": bv_idx,
            "componentType": component_type,
            "count": count,
            "type": acc_type,
        }
        if min_vals is not None:
            acc["min"] = min_vals
        if max_vals is not None:
            acc["max"] = max_vals
        acc_idx = len(accessors)
        accessors.append(acc)
        return acc_idx

    for ob in mesh_objects:
        me = ob.data
        me.calc_loop_triangles()
        n_tris = len(me.loop_triangles)
        n_raw_verts = len(me.vertices)
        n_loops = len(me.loops)
        if n_tris == 0 or n_raw_verts == 0 or n_loops == 0:
            continue

        world_m = sand3d._core.world(ob)
        m4 = np.array([[float(world_m[r][c]) for c in range(4)] for r in range(4)], dtype=np.float64)
        linear = m4[:3, :3]
        translation = m4[:3, 3]
        det = float(np.linalg.det(linear))
        flip_winding = det < 0.0

        verts = np.empty((n_raw_verts, 3), dtype=np.float64)
        me.vertices.foreach_get("co", verts.ravel())
        world_xyz = (verts @ linear.T + translation) * scale
        gltf_pos_verts = np.stack(
            [world_xyz[:, 0], world_xyz[:, 2], -world_xyz[:, 1]],
            axis=1,
        ).astype(np.float32)

        cn = np.empty((n_loops, 3), dtype=np.float64)
        me.corner_normals.foreach_get("vector", cn.ravel())
        normal_m = np.linalg.inv(linear).T if abs(det) > 1e-12 else linear
        world_n = cn @ normal_m.T
        norms = np.linalg.norm(world_n, axis=1, keepdims=True)
        safe_n = np.where(norms > 1e-12, world_n / np.maximum(norms, 1e-12), np.array([[0.0, 0.0, 1.0]]))
        gltf_nrm_loops = np.stack(
            [safe_n[:, 0], safe_n[:, 2], -safe_n[:, 1]],
            axis=1,
        ).astype(np.float32)

        color_attr = me.color_attributes.get(sand3d.materials.COLOR_ATTRIBUTE)
        corner_colors: np.ndarray | None = None
        if color_attr is not None and color_attr.domain == "CORNER":
            corner_colors = np.empty((n_loops, 4), dtype=np.float32)
            color_attr.data.foreach_get("color", corner_colors.ravel())
            corner_colors = np.clip(corner_colors, 0.0, 1.0)

        tri_loops = np.empty((n_tris, 3), dtype=np.int32)
        me.loop_triangles.foreach_get("loops", tri_loops.ravel())
        tri_verts = np.empty((n_tris, 3), dtype=np.int32)
        me.loop_triangles.foreach_get("vertices", tri_verts.ravel())
        if flip_winding:
            tri_loops = tri_loops[:, [0, 2, 1]]
            tri_verts = tri_verts[:, [0, 2, 1]]

        flat_loops = tri_loops.ravel()
        flat_verts = tri_verts.ravel()
        cols = [gltf_pos_verts[flat_verts], gltf_nrm_loops[flat_loops]]
        if corner_colors is not None:
            cols.append(corner_colors[flat_loops])

        packed = np.ascontiguousarray(np.hstack(cols), dtype=np.float32)
        row_dtype = np.dtype((np.void, packed.shape[1] * 4))
        _, first_idx, inv_idx = np.unique(
            packed.view(row_dtype).ravel(),
            return_index=True,
            return_inverse=True,
        )
        uniq = packed[first_idx]
        uniq_pos = np.ascontiguousarray(uniq[:, 0:3], dtype=np.float32)
        uniq_nrm = np.ascontiguousarray(uniq[:, 3:6], dtype=np.float32)
        indices = np.ascontiguousarray(inv_idx.ravel(), dtype=np.uint32)

        v_count = int(uniq_pos.shape[0])
        pos_min = [float(v) for v in uniq_pos.min(axis=0)]
        pos_max = [float(v) for v in uniq_pos.max(axis=0)]

        pos_acc = add_accessor(
            uniq_pos.tobytes(),
            target=ARRAY_BUFFER,
            component_type=COMPONENT_FLOAT,
            count=v_count,
            acc_type="VEC3",
            min_vals=pos_min,
            max_vals=pos_max,
        )
        nrm_acc = add_accessor(
            uniq_nrm.tobytes(),
            target=ARRAY_BUFFER,
            component_type=COMPONENT_FLOAT,
            count=v_count,
            acc_type="VEC3",
        )
        attrs: dict[str, int] = {
            "POSITION": pos_acc,
            "NORMAL": nrm_acc,
        }
        if corner_colors is not None:
            uniq_col = np.ascontiguousarray(uniq[:, 6:10], dtype=np.float32)
            col_acc = add_accessor(
                uniq_col.tobytes(),
                target=ARRAY_BUFFER,
                component_type=COMPONENT_FLOAT,
                count=v_count,
                acc_type="VEC4",
            )
            attrs["COLOR_0"] = col_acc

        idx_acc = add_accessor(
            indices.tobytes(),
            target=ELEMENT_ARRAY_BUFFER,
            component_type=COMPONENT_UNSIGNED_INT,
            count=int(indices.shape[0]),
            acc_type="SCALAR",
        )

        mat = me.materials[0] if len(me.materials) > 0 else None
        mat_idx = _build_gltf_material(mat, mat_cache, materials_out, extensions_used)

        part_name = sand3d._core.given_name(ob)
        mesh_idx = len(meshes_out)
        meshes_out.append({
            "name": part_name,
            "primitives": [{
                "attributes": attrs,
                "indices": idx_acc,
                "material": mat_idx,
                "mode": 4,
            }],
        })

        node: dict[str, Any] = {"name": part_name, "mesh": mesh_idx}
        joints = sand3d.joints.joints_of(ob)
        if joints:
            node["extras"] = {"s3d_joints": joints}
        nodes_out.append(node)

        total_verts += v_count
        total_faces += n_tris

    if not meshes_out:
        raise RuntimeError("Sand3D program produced no 3D mesh geometry")

    while len(bin_buf) % 4 != 0:
        bin_buf.append(0)

    gltf_doc: dict[str, Any] = {
        "asset": {"version": "2.0", "generator": "Dust3D Sand3D Exporter"},
        "scene": 0,
        "scenes": [{"name": "Scene", "nodes": list(range(len(nodes_out)))}],
        "nodes": nodes_out,
        "meshes": meshes_out,
        "materials": materials_out,
        "accessors": accessors,
        "bufferViews": buffer_views,
        "buffers": [{"byteLength": len(bin_buf)}],
    }
    if extensions_used:
        gltf_doc["extensionsUsed"] = sorted(extensions_used)

    json_bytes = json.dumps(gltf_doc, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    pad_json = (4 - (len(json_bytes) % 4)) % 4
    if pad_json:
        json_bytes += b" " * pad_json

    total_length = 12 + 8 + len(json_bytes) + 8 + len(bin_buf)
    glb_bytes = (
        struct.pack("<4sII", GLB_MAGIC, GLB_VERSION, total_length)
        + struct.pack("<II", len(json_bytes), CHUNK_JSON)
        + json_bytes
        + struct.pack("<II", len(bin_buf), CHUNK_BIN)
        + bytes(bin_buf)
    )

    stats = GlbStats(
        mesh_count=len(meshes_out),
        vertex_count=total_verts,
        face_count=total_faces,
        material_count=len(materials_out),
    )
    return glb_bytes, stats
