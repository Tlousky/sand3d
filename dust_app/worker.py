from __future__ import annotations

import ast
import builtins
import contextlib
import functools
import importlib
import json
from pathlib import Path
import pkgutil
import sys
import traceback
import types
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from dust_app import policy

SAFE_BUILTIN_NAMES: frozenset[str] = frozenset({
    "abs",
    "all",
    "any",
    "bin",
    "bool",
    "bytearray",
    "bytes",
    "callable",
    "chr",
    "classmethod",
    "complex",
    "dict",
    "divmod",
    "enumerate",
    "filter",
    "float",
    "format",
    "frozenset",
    "hash",
    "hex",
    "id",
    "int",
    "isinstance",
    "issubclass",
    "iter",
    "len",
    "list",
    "map",
    "max",
    "min",
    "next",
    "object",
    "oct",
    "ord",
    "pow",
    "print",
    "property",
    "range",
    "repr",
    "reversed",
    "round",
    "set",
    "slice",
    "sorted",
    "staticmethod",
    "str",
    "sum",
    "super",
    "tuple",
    "zip",
    "Exception",
    "ValueError",
    "TypeError",
    "ArithmeticError",
    "ZeroDivisionError",
    "IndexError",
    "KeyError",
    "AttributeError",
    "RuntimeError",
    "StopIteration",
    "AssertionError",
    "NotImplementedError",
    "LookupError",
    "OverflowError",
    "True",
    "False",
    "None",
    "Ellipsis",
    "NotImplemented",
})

_BLOCKED_AUDIT_PREFIXES: tuple[str, ...] = (
    "os.",
    "subprocess.",
    "socket.",
    "urllib.",
    "http.",
    "ftplib.",
    "poplib.",
    "imaplib.",
    "smtplib.",
    "telnetlib.",
    "ctypes.",
    "winreg.",
    "msvcrt.",
    "mmap.",
    "shutil.",
    "tempfile.",
    "glob.",
    "sqlite3.",
    "webbrowser.",
    "pty.",
    "fcntl.",
    "pdb.",
    "marshal.",
    "pickle.",
)

_BLOCKED_AUDIT_EXACT: frozenset[str] = frozenset({
    "open",
    "compile",
    "builtins.input",
    "builtins.breakpoint",
    "sys.addaudithook",
})


def safe_getattr(obj: Any, name: str, *default: Any) -> Any:
    if not isinstance(name, str):
        raise TypeError("attribute name must be a string")
    if len(default) > 1:
        raise TypeError(f"getattr expected at most 3 arguments, got {2 + len(default)}")
    if (name.startswith("_") and name not in policy.SAFE_DUNDER_ATTRIBUTES) or name in policy.FORBIDDEN_ATTRS:
        raise PermissionError(f"access to attribute {name!r} is blocked")
    if isinstance(obj, types.ModuleType):
        mod_name = getattr(obj, "__name__", "")
        if mod_name not in policy.ALLOWED_MODULES:
            raise PermissionError(f"access to module {mod_name!r} is blocked")
        if mod_name in ("sand3d", "sky3d") and name not in policy.SAND3D_PUBLIC:
            raise PermissionError(f"sand3d symbol {name!r} is not allowed")
        if mod_name == "numpy" and name in policy.BLOCKED_NUMPY_ATTRS:
            raise PermissionError(f"numpy attribute {name!r} is blocked")
    return getattr(obj, name, *default)


def safe_hasattr(obj: Any, name: str) -> bool:
    try:
        safe_getattr(obj, name)
        return True
    except AttributeError:
        return False


def safe_type(obj: Any, *rest: Any) -> type:
    if rest:
        raise PermissionError("dynamic class creation via 3-argument type() is blocked")
    return type(obj)


def safe_import(
    name: str,
    globals: dict[str, Any] | None = None,
    locals: dict[str, Any] | None = None,
    fromlist: tuple[str, ...] | list[str] = (),
    level: int = 0,
) -> Any:
    if level != 0 or name not in policy.ALLOWED_MODULES:
        raise PermissionError(f"import of module {name!r} is blocked")
    top = name.split(".")[0]
    for item in fromlist or ():
        if item == "*" or item.startswith("_"):
            raise PermissionError(f"import of {item!r} from {name!r} is blocked")
        if top in ("sand3d", "sky3d") and item not in policy.SAND3D_PUBLIC:
            raise PermissionError(f"sand3d symbol {item!r} is blocked")
        if top == "numpy" and item in policy.BLOCKED_NUMPY_ATTRS:
            raise PermissionError(f"numpy symbol {item!r} is blocked")
    if not fromlist:
        return sys.modules[top]
    return sys.modules[name]


def build_safe_builtins() -> dict[str, Any]:
    env = {name: getattr(builtins, name) for name in SAFE_BUILTIN_NAMES}
    env["__build_class__"] = builtins.__build_class__
    env["getattr"] = safe_getattr
    env["hasattr"] = safe_hasattr
    env["type"] = safe_type
    env["__import__"] = safe_import
    return env


_BLOCKED_IMPORT_ROOTS: frozenset[str] = frozenset({
    "os",
    "subprocess",
    "socket",
    "shutil",
    "ctypes",
    "winreg",
    "msvcrt",
    "urllib",
    "http",
    "ftplib",
    "poplib",
    "imaplib",
    "smtplib",
    "telnetlib",
    "webbrowser",
    "pty",
    "fcntl",
    "mmap",
    "sqlite3",
    "pdb",
    "code",
    "importlib",
    "builtins",
    "pathlib",
    "tempfile",
    "glob",
    "pickle",
    "marshal",
})

_FROZEN_IMPORTER_FILES: frozenset[str] = frozenset({
    "<frozen importlib._bootstrap>",
    "<frozen importlib._bootstrap_external>",
})

_STDLIB_ROOTS: tuple[Path, ...] = (
    Path(sys.prefix).resolve(),
    Path(sys.base_prefix).resolve(),
)


def _is_direct_user_call() -> bool:
    for depth in (2, 3):
        try:
            if sys._getframe(depth).f_code.co_filename == "<sand3d_program>":
                return True
        except ValueError:
            break
    return False


def _is_frozen_importer_call() -> bool:
    for depth in (2, 3, 4):
        try:
            fname = sys._getframe(depth).f_code.co_filename
        except ValueError:
            break
        if fname == "<sand3d_program>":
            return False
        if fname in _FROZEN_IMPORTER_FILES:
            return True
    return False


def _is_readonly_stdlib_module_file(path_arg: Any, mode_arg: Any) -> bool:
    if mode_arg not in ("r", "rb", None):
        return False
    if not isinstance(path_arg, (str, Path)):
        return False
    try:
        resolved = Path(path_arg).resolve()
    except OSError:
        return False
    if resolved.suffix.lower() not in (".py", ".pyc"):
        return False
    return any(resolved.is_relative_to(root) for root in _STDLIB_ROOTS)


class AuditGuard:
    def __init__(self, allowed_code: types.CodeType) -> None:
        self._allowed_code = allowed_code

    def __call__(self, event: str, args: tuple[Any, ...]) -> None:
        if event == "import":
            mod_root = str(args[0] or "").split(".")[0]
            if mod_root in _BLOCKED_IMPORT_ROOTS:
                raise PermissionError(f"runtime audit blocked import of {args[0]!r}")
            if _is_direct_user_call() and mod_root not in policy.ALLOWED_MODULES:
                raise PermissionError(f"runtime audit blocked user import of {args[0]!r}")
            return
        if event == "open":
            path_arg = args[0] if len(args) > 0 else None
            mode_arg = args[1] if len(args) > 1 else None
            if _is_frozen_importer_call() and _is_readonly_stdlib_module_file(path_arg, mode_arg):
                return
            raise PermissionError("runtime audit blocked 'open'")
        if event in ("compile", "marshal.loads"):
            if _is_frozen_importer_call():
                return
            raise PermissionError(f"runtime audit blocked {event!r}")
        if event == "exec":
            if (args and args[0] is self._allowed_code) or _is_frozen_importer_call():
                return
            raise PermissionError("runtime audit blocked dynamic exec")
        if event in _BLOCKED_AUDIT_EXACT:
            raise PermissionError(f"runtime audit blocked {event!r}")
        if event.startswith(_BLOCKED_AUDIT_PREFIXES):
            raise PermissionError(f"runtime audit blocked {event!r}")


def _disabled_file_io(*_args: Any, **_kwargs: Any) -> Any:
    raise PermissionError("sand3d file I/O is disabled in the execution sandbox")


def _run_job(work_dir: Path) -> int:
    job_data = json.loads((work_dir / "job.json").read_text(encoding="utf-8"))
    raw_code = (work_dir / "program.py").read_text(encoding="utf-8")
    form: str = job_data["form"]
    strict_booleans: bool = bool(job_data.get("strict_booleans", True))
    unit_scale: float = float(job_data.get("unit_scale", 0.001))

    glb_fh = open(work_dir / "asset.glb", "wb")
    result_fh = open(work_dir / "result.json", "w", encoding="utf-8")
    try:
        sanitized = policy.check(raw_code)
        tree = ast.parse(sanitized, filename="<sand3d_program>", mode="exec")
        first_func = next(
            (stmt.name for stmt in tree.body if isinstance(stmt, ast.FunctionDef)),
            None,
        )
        compiled = compile(tree, "<sand3d_program>", "exec")

        import bpy
        import sand3d
        from dust_app import color_bounds, material_glb

        sys.modules["sky3d"] = sand3d
        for submod in pkgutil.iter_modules(sand3d.__path__, sand3d.__name__ + "."):
            importlib.import_module(submod.name)
        for mod_name in (
            *policy.ALLOWED_MODULES,
            "bmesh",
            "fractions",
            "decimal",
            "numpy.ma",
            "numpy.linalg",
            "numpy.fft",
            "numpy.random",
            "numpy.polynomial",
            "numpy.rec",
            "numpy.strings",
        ):
            if mod_name != "sky3d":
                importlib.import_module(mod_name)

        sand3d._core.settled = True
        sand3d.empty_scene()

        sand3d.export = _disabled_file_io
        sys.modules["sand3d.assembly"].export = _disabled_file_io
        sand3d.fingerprint = _disabled_file_io
        sand3d._core.text_file = _disabled_file_io

        orig_text = sand3d.text

        @functools.wraps(orig_text)
        def _fontless_text(s: str, size: float, font: Any = None) -> Any:
            return orig_text(s, size, font=None)

        sand3d.text = _fontless_text
        orig_profile_text = sys.modules["sand3d.profile"].text

        @functools.wraps(orig_profile_text)
        def _fontless_profile_text(s: str, size: float, font: Any = None) -> Any:
            return orig_profile_text(s, size, font=None)

        sys.modules["sand3d.profile"].text = _fontless_profile_text

        def _in_memory_empty_scene() -> None:
            sand3d._guard.reset()
            if bpy.data.objects:
                bpy.data.batch_remove(list(bpy.data.objects))
            if bpy.data.meshes:
                bpy.data.batch_remove(list(bpy.data.meshes))
            if bpy.data.materials:
                bpy.data.batch_remove(list(bpy.data.materials))
            sand3d._core.UNIT = "mm"
            sand3d._core.MM = sand3d._core.UNITS["mm"]
            sand3d._core.FACETS = None
            sand3d._core.FACET_SMOOTH = False
            sand3d._core.FACET_CONFIGURED = False
            sand3d._core.settled = False
            sand3d._core.dressed = False
            sand3d.materials.FUNCTIONS.clear()

        sand3d.empty_scene = _in_memory_empty_scene
        sys.modules["sand3d.assembly"].empty_scene = _in_memory_empty_scene

        if strict_booleans:
            orig_boolean = sand3d.edit._boolean

            @functools.wraps(orig_boolean)
            def _strict_boolean(*args: Any, **kwargs: Any) -> Any:
                with sand3d.edit.strict(True):
                    return orig_boolean(*args, **kwargs)

            sand3d.edit._boolean = _strict_boolean

        color_bounds.install_color_bounds(sand3d)

        guard = AuditGuard(compiled)
        sys.addaudithook(guard)

        namespace: dict[str, Any] = {
            "__name__": "__sand3d__",
            "__builtins__": build_safe_builtins(),
        }
        exec(compiled, namespace)

        export_roots: list[tuple[Any, list[Any]]] = []
        export_objects: list[Any] = []

        if form == "parts":
            if first_func is None or not callable(namespace.get(first_func)):
                raise RuntimeError("parts mode program did not define a callable top-level function")
            returned = namespace[first_func]()
            if isinstance(returned, sand3d.Handle):
                returned = returned.root
            if isinstance(returned, bpy.types.Object):
                try:
                    members = list(sand3d.urdf.Mechanism(returned).members)
                except Exception:
                    members = [returned, *list(returned.children_recursive)]
                keep_ptrs = {m.as_pointer() for m in members}
                anc = returned.parent
                while anc is not None:
                    keep_ptrs.add(anc.as_pointer())
                    anc = anc.parent
                stray = [o for o in list(bpy.context.scene.objects) if o.as_pointer() not in keep_ptrs]
                if stray:
                    bpy.data.batch_remove(stray)
                export_roots = [(returned, members)]
                export_objects = members
            elif isinstance(returned, (list, tuple)) and returned:
                objs = [
                    x.root if isinstance(x, sand3d.Handle) else x
                    for x in returned
                ]
                bpy_objs = [o for o in objs if isinstance(o, bpy.types.Object)]
                if bpy_objs:
                    all_members: list[Any] = []
                    keep_ptrs = set()
                    for root_ob in bpy_objs:
                        try:
                            m = list(sand3d.urdf.Mechanism(root_ob).members)
                        except Exception:
                            m = [root_ob, *list(root_ob.children_recursive)]
                        export_roots.append((root_ob, m))
                        for item in m:
                            if item.as_pointer() not in keep_ptrs:
                                keep_ptrs.add(item.as_pointer())
                                all_members.append(item)
                    stray = [o for o in list(bpy.context.scene.objects) if o.as_pointer() not in keep_ptrs]
                    if stray:
                        bpy.data.batch_remove(stray)
                    export_objects = all_members

        if not export_objects:
            scene_objs = list(bpy.context.scene.objects)
            top_roots = [o for o in scene_objs if o.parent is None]
            for r_ob in top_roots:
                try:
                    m = list(sand3d.urdf.Mechanism(r_ob).members)
                except Exception:
                    m = [r_ob, *list(r_ob.children_recursive)]
                export_roots.append((r_ob, m))
            export_objects = scene_objs

        sand3d.materials.resolve()
        with contextlib.ExitStack() as stack:
            for root_ob, members in export_roots:
                stack.enter_context(sand3d.materials.exporting(root_ob, members=members))
            glb_bytes, stats = material_glb.export_glb(export_objects, unit_scale=unit_scale)

        glb_fh.write(glb_bytes)
        glb_fh.flush()
        result_fh.write(json.dumps({
            "ok": True,
            "mesh_count": stats.mesh_count,
            "vertex_count": stats.vertex_count,
            "face_count": stats.face_count,
            "material_count": stats.material_count,
        }))
        result_fh.flush()
        return 0
    except BaseException as exc:
        tb = "".join(traceback.format_exception(type(exc), exc, exc.__traceback__))
        result_fh.write(json.dumps({
            "ok": False,
            "error": f"{type(exc).__name__}: {exc}",
            "traceback": tb,
        }))
        result_fh.flush()
        return 1
    finally:
        glb_fh.close()
        result_fh.close()


def main() -> int:
    if len(sys.argv) != 2:
        sys.stderr.write("usage: worker.py <work_dir>\n")
        return 2
    return _run_job(Path(sys.argv[1]).resolve())


if __name__ == "__main__":
    raise SystemExit(main())
