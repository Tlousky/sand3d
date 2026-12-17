from __future__ import annotations

import ast
import re
from typing import Literal

from dust_app.domain import FormMode


class PolicyViolation(ValueError):
    pass


ALLOWED_MODULES: frozenset[str] = frozenset({
    "sand3d",
    "sky3d",
    "math",
    "cmath",
    "random",
    "numpy",
    "numpy.random",
    "numpy.linalg",
    "mathutils",
    "itertools",
    "functools",
    "collections",
    "colorsys",
    "statistics",
    "bisect",
    "heapq",
    "copy",
    "__future__",
})

SAFE_DUNDER_ATTRIBUTES: frozenset[str] = frozenset({"__name__", "__init__"})
SAFE_DUNDER_DEFS: frozenset[str] = frozenset({
    "__init__", "__repr__", "__str__", "__eq__", "__ne__", "__hash__",
    "__lt__", "__le__", "__gt__", "__ge__", "__len__", "__iter__", "__next__",
    "__getitem__", "__contains__", "__call__", "__add__", "__radd__", "__sub__",
    "__rsub__", "__mul__", "__rmul__", "__truediv__", "__neg__", "__bool__",
    "__enter__", "__exit__", "__post_init__",
})

SAND3D_PUBLIC: frozenset[str] = frozenset({
    "rect", "circle", "ellipse", "slot", "polygon", "poly", "arc", "tangent_arc",
    "spline", "superellipse", "station", "text", "offset", "stroke", "wrap", "mirror",
    "extrude", "revolve", "sweep", "loft", "body", "hull", "field", "noise", "waves",
    "fill", "wire", "helix", "spiral", "box", "cylinder", "tube", "cone", "sphere",
    "wedge", "torus", "dome", "cut", "join", "intersect", "split", "delete", "copy",
    "hole", "pocket", "merge", "scale", "fillet", "chamfer", "soften", "shell", "dent",
    "lay", "blend", "displace", "bend", "twist", "taper", "Frame", "Frames", "bbox",
    "local", "at", "transform", "grid", "ring", "along", "phyllotaxis", "branches",
    "vary", "scatter", "snap", "gear", "knurl", "thread", "tufts", "material",
    "smooth", "light", "joint", "pose", "seat", "group", "assembly", "attach",
    "Handle", "empty_scene", "units", "facets",
})

BLOCKED_NUMPY_ATTRS: frozenset[str] = frozenset({
    "load",
    "loads",
    "save",
    "savez",
    "savez_compressed",
    "savetxt",
    "loadtxt",
    "genfromtxt",
    "fromfile",
    "fromregex",
    "memmap",
    "DataSource",
    "ctypeslib",
    "f2py",
    "distutils",
    "testing",
    "recfromtxt",
    "recfromcsv",
})

FORBIDDEN_NAMES: frozenset[str] = frozenset({
    "open",
    "eval",
    "exec",
    "compile",
    "input",
    "breakpoint",
    "help",
    "license",
    "credits",
    "copyright",
    "exit",
    "quit",
    "vars",
    "locals",
    "globals",
    "dir",
    "delattr",
    "setattr",
    "memoryview",
    "__import__",
    "bpy",
})

FORBIDDEN_ATTRS: frozenset[str] = frozenset({
    "gi_frame",
    "gi_code",
    "gi_yieldfrom",
    "cr_frame",
    "cr_code",
    "cr_await",
    "ag_frame",
    "ag_code",
    "ag_await",
    "f_globals",
    "f_locals",
    "f_builtins",
    "f_back",
    "f_code",
    "tb_frame",
    "tb_next",
    "func_globals",
    "func_code",
    "func_closure",
    "im_func",
    "im_class",
    "im_self",
    "tofile",
    "dump",
    "dumps",
})

_THINK_RE = re.compile(r"<think>.*?</think>", flags=re.DOTALL)
_FENCE_BLOCK_RE = re.compile(r"```(?:python|py)?[ \t]*\r?\n(.*?)```", flags=re.DOTALL | re.IGNORECASE)
_OPEN_FENCE_RE = re.compile(r"^\s*```(?:python|py)?[ \t]*\r?\n?", flags=re.IGNORECASE)
_CLOSE_FENCE_RE = re.compile(r"\r?\n?```\s*$")


def clean_program(text: str) -> str:
    s = _THINK_RE.sub("", text)
    if s.lstrip().startswith("<|im_start|>assistant"):
        s = re.sub(r"^\s*<\|im_start\|>assistant[ \t]*\r?\n?", "", s)
    for stop_tok in ("<|im_end|>", "<|endoftext|>"):
        idx = s.find(stop_tok)
        if idx == 0:
            s = s[len(stop_tok):]
        elif idx > 0:
            s = s[:idx]
    s = s.replace("<|im_end|>", "").replace("<|endoftext|>", "")
    match = _FENCE_BLOCK_RE.search(s)
    if match is not None:
        s = match.group(1)
    elif s.lstrip().startswith("```"):
        s = _OPEN_FENCE_RE.sub("", s)
        s = _CLOSE_FENCE_RE.sub("", s)
    return s.strip()


class _PolicyTransformer(ast.NodeTransformer):
    def __init__(self) -> None:
        self.sand3d_aliases: set[str] = set()
        self.numpy_aliases: set[str] = set()
        self.text_aliases: set[str] = set()
        self.mutated: bool = False

    def visit_Import(self, node: ast.Import) -> ast.AST:
        for alias in node.names:
            if alias.name not in ALLOWED_MODULES:
                raise PolicyViolation(f"import of module {alias.name!r} is not allowed")
            local = (alias.asname or alias.name.split(".")[0])
            if local.startswith("__"):
                raise PolicyViolation(f"dunder alias {local!r} is not allowed")
            top = alias.name.split(".")[0]
            if top in ("sand3d", "sky3d"):
                self.sand3d_aliases.add(local)
            elif top == "numpy":
                self.numpy_aliases.add(local)
        return node

    def visit_ImportFrom(self, node: ast.ImportFrom) -> ast.AST:
        if node.level != 0 or not node.module:
            raise PolicyViolation("relative imports are not allowed")
        if node.module not in ALLOWED_MODULES:
            raise PolicyViolation(f"import from module {node.module!r} is not allowed")
        for alias in node.names:
            if alias.name == "*":
                raise PolicyViolation("wildcard imports are not allowed")
            if alias.name.startswith("_"):
                raise PolicyViolation(f"private import {alias.name!r} is not allowed")
            local = alias.asname or alias.name
            if local.startswith("__"):
                raise PolicyViolation(f"dunder alias {local!r} is not allowed")
            if node.module in ("sand3d", "sky3d"):
                if alias.name not in SAND3D_PUBLIC:
                    raise PolicyViolation(f"sand3d symbol {alias.name!r} is not in public allowlist")
                if alias.name == "text":
                    self.text_aliases.add(local)
            elif node.module == "numpy":
                if alias.name in BLOCKED_NUMPY_ATTRS:
                    raise PolicyViolation(f"numpy symbol {alias.name!r} is not allowed")
        return node

    def visit_Name(self, node: ast.Name) -> ast.AST:
        if node.id.startswith("__"):
            raise PolicyViolation(f"dunder identifier {node.id!r} is not allowed")
        if node.id in FORBIDDEN_NAMES:
            raise PolicyViolation(f"forbidden identifier {node.id!r}")
        return node

    def visit_Attribute(self, node: ast.Attribute) -> ast.AST:
        self.generic_visit(node)
        if node.attr.startswith("_") and node.attr not in SAFE_DUNDER_ATTRIBUTES:
            raise PolicyViolation(f"underscore attribute access {node.attr!r} is not allowed")
        if node.attr in FORBIDDEN_ATTRS:
            raise PolicyViolation(f"forbidden attribute access {node.attr!r}")
        if isinstance(node.value, ast.Name):
            base = node.value.id
            if base in self.sand3d_aliases and node.attr not in SAND3D_PUBLIC:
                raise PolicyViolation(f"sand3d attribute {node.attr!r} is not in public allowlist")
            if base in self.numpy_aliases and node.attr in BLOCKED_NUMPY_ATTRS:
                raise PolicyViolation(f"numpy I/O attribute {node.attr!r} is not allowed")
        return node

    def visit_FunctionDef(self, node: ast.FunctionDef) -> ast.AST:
        if node.name.startswith("__") and node.name not in SAFE_DUNDER_DEFS:
            raise PolicyViolation(f"dunder function name {node.name!r} is not allowed")
        self._check_arg_names(node.args)
        self.generic_visit(node)
        return node

    def visit_AsyncFunctionDef(self, node: ast.AsyncFunctionDef) -> ast.AST:
        raise PolicyViolation("async functions are not allowed")

    def visit_ClassDef(self, node: ast.ClassDef) -> ast.AST:
        if node.name.startswith("__"):
            raise PolicyViolation(f"dunder class name {node.name!r} is not allowed")
        self.generic_visit(node)
        return node

    def visit_Call(self, node: ast.Call) -> ast.AST:
        self.generic_visit(node)
        if isinstance(node.func, ast.Name) and node.func.id == "type" and len(node.args) != 1:
            raise PolicyViolation("3-argument type() class construction is not allowed")
        if self._is_sand3d_text_call(node.func):
            if any(kw.arg is None for kw in node.keywords):
                raise PolicyViolation("**kwargs expansion on sand3d.text() is not allowed")
            new_keywords = [kw for kw in node.keywords if kw.arg != "font"]
            if len(new_keywords) != len(node.keywords):
                node.keywords = new_keywords
                self.mutated = True
            if len(node.args) > 2:
                node.args = node.args[:2]
                self.mutated = True
        return node

    def _check_arg_names(self, args: ast.arguments) -> None:
        all_args = [*args.posonlyargs, *args.args, *args.kwonlyargs]
        if args.vararg:
            all_args.append(args.vararg)
        if args.kwarg:
            all_args.append(args.kwarg)
        for arg in all_args:
            if arg.arg.startswith("__"):
                raise PolicyViolation(f"dunder parameter {arg.arg!r} is not allowed")

    def _is_sand3d_text_call(self, func: ast.expr) -> bool:
        if isinstance(func, ast.Name) and func.id in self.text_aliases:
            return True
        if isinstance(func, ast.Attribute) and func.attr == "text":
            if isinstance(func.value, ast.Name) and func.value.id in self.sand3d_aliases:
                return True
        return False


def check(source: str) -> str:
    cleaned = clean_program(source)
    if not cleaned:
        raise PolicyViolation("program is empty")
    try:
        tree = ast.parse(cleaned, filename="<sand3d_program>", mode="exec")
    except SyntaxError as exc:
        raise PolicyViolation(f"syntax error at line {exc.lineno}: {exc.msg}") from exc
    transformer = _PolicyTransformer()
    tree = transformer.visit(tree)
    ast.fix_missing_locations(tree)
    if transformer.mutated:
        return ast.unparse(tree)
    return cleaned


def _is_pure_const_expr(expr: ast.expr) -> bool:
    if isinstance(expr, ast.Constant):
        return True
    if isinstance(expr, ast.Name):
        return True
    if isinstance(expr, ast.UnaryOp):
        return _is_pure_const_expr(expr.operand)
    if isinstance(expr, ast.BinOp):
        return _is_pure_const_expr(expr.left) and _is_pure_const_expr(expr.right)
    if isinstance(expr, (ast.Tuple, ast.List, ast.Set)):
        return all(_is_pure_const_expr(e) for e in expr.elts)
    if isinstance(expr, ast.Dict):
        return all(
            (k is None or _is_pure_const_expr(k)) and _is_pure_const_expr(v)
            for k, v in zip(expr.keys, expr.values)
        )
    return False


def _can_call_zero_args(fn: ast.FunctionDef) -> bool:
    required_pos = len(fn.args.posonlyargs) + len(fn.args.args) - len(fn.args.defaults)
    if required_pos > 0:
        return False
    return all(default is not None for default in fn.args.kw_defaults)


def detect_form(source: str) -> Literal["parts", "flat"]:
    cleaned = clean_program(source)
    tree = ast.parse(cleaned, filename="<sand3d_program>", mode="exec")
    funcs = [stmt for stmt in tree.body if isinstance(stmt, ast.FunctionDef)]
    if not funcs or not _can_call_zero_args(funcs[0]):
        return "flat"
    for stmt in tree.body:
        if isinstance(stmt, (ast.Import, ast.ImportFrom, ast.FunctionDef, ast.ClassDef, ast.Pass)):
            continue
        if isinstance(stmt, ast.Expr) and isinstance(stmt.value, ast.Constant) and isinstance(stmt.value.value, str):
            continue
        if isinstance(stmt, ast.Assign) and _is_pure_const_expr(stmt.value):
            continue
        if isinstance(stmt, ast.AnnAssign) and (stmt.value is None or _is_pure_const_expr(stmt.value)):
            continue
        return "flat"
    return "parts"
