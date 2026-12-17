from __future__ import annotations

import base64
import binascii
import json
import os
from pathlib import Path
import sys
import tempfile
from typing import Callable, Iterable
from urllib.parse import unquote

SAVE_DIALOG_TITLE = "Save Dust3D download as"
FILE_MARKER = "/gradio_api/file="
SavePicker = Callable[[str, Path], "Path | None"]

SAVE_AS_JS = """
() => {
  if (window.__dust3dSaveAs) { return; }
  window.__dust3dSaveAs = true;
  const MIME = { glb: 'model/gltf-binary', py: 'text/x-python' };
  const nameOf = (a) => {
    let n = (a.getAttribute('download') || '').trim();
    if (!n) { n = decodeURIComponent((a.href.split('/').pop() || 'download').split('?')[0]); }
    return /^file\\.py$/i.test(n) ? 'sand3d_program.py' : n;
  };
  const toB64 = async (blob) => {
    const buf = new Uint8Array(await blob.arrayBuffer());
    let s = '';
    for (let i = 0; i < buf.length; i += 32768) {
      s += String.fromCharCode.apply(null, buf.subarray(i, i + 32768));
    }
    return btoa(s);
  };
  const viaServer = async (name, href) => {
    const payload = { suggested_name: name, file_url: null, content_b64: null };
    if (href.startsWith('blob:')) {
      payload.content_b64 = await toB64(await (await fetch(href)).blob());
    } else if (href.indexOf('/gradio_api/file=') >= 0) {
      payload.file_url = href;
    } else {
      throw new Error('unsupported download source');
    }
    const r = await fetch('/gradio_api/run/save_file_as', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ data: [JSON.stringify(payload)] }),
    });
    return JSON.parse((await r.json()).data[0]);
  };
  document.addEventListener('click', async (ev) => {
    const a = ev.target.closest ? ev.target.closest('a[download], a[data-testid="model3d-download-link"]') : null;
    if (!a || !a.href) { return; }
    ev.preventDefault();
    ev.stopPropagation();
    const name = nameOf(a);
    const href = a.href;
    let handle = null;
    if (window.showSaveFilePicker) {
      try {
        const ext = (name.split('.').pop() || '').toLowerCase();
        const types = ext && ext !== name
          ? [{ description: ext.toUpperCase() + ' file', accept: { [MIME[ext] || 'application/octet-stream']: ['.' + ext] } }]
          : undefined;
        handle = await window.showSaveFilePicker({ suggestedName: name, types });
      } catch (e) {
        if (e && e.name === 'AbortError') { return; }
        handle = null;
      }
    }
    try {
      if (handle) {
        const blob = await (await fetch(href)).blob();
        const w = await handle.createWritable();
        await w.write(blob);
        await w.close();
        return;
      }
      const res = await viaServer(name, href);
      if (res.status === 'error') { console.error('Save As failed', res.message); }
    } catch (e) {
      console.error('Save As failed', e);
    }
  }, true);
}
"""


def sanitize_suggested_filename(name: str | None) -> str:
    raw = (name or "").replace("\\", "/").split("/")[-1].strip().strip(".")
    if not raw:
        return "download.bin"
    stem, dot, ext = raw.rpartition(".")
    if dot and stem.lower() == "file" and ext.lower() == "py":
        return "sand3d_program.py"
    cleaned = "".join(ch for ch in raw if ch not in '<>:"|?*' and ord(ch) >= 32)
    return cleaned or "download.bin"


def gradio_cache_dir() -> Path:
    override = os.environ.get("GRADIO_TEMP_DIR", "").strip()
    return Path(override) if override else Path(tempfile.gettempdir()) / "gradio"


def resolve_allowed_local_source(url: str | None, roots: Iterable[Path]) -> Path | None:
    if not url or FILE_MARKER not in url:
        return None
    tail = url.split(FILE_MARKER, 1)[1].split("?", 1)[0]
    try:
        candidate = Path(unquote(tail)).resolve()
    except (OSError, ValueError):
        return None
    if not candidate.is_file():
        return None
    for root in roots:
        try:
            candidate.relative_to(Path(root).resolve())
        except (OSError, ValueError):
            continue
        return candidate
    return None


def default_initial_dir() -> Path:
    downloads = Path.home() / "Downloads"
    return downloads if downloads.is_dir() else Path.home()


def _win32_save_dialog(suggested: str, initial_dir: Path) -> Path | None:
    import ctypes
    import ctypes.wintypes as wt

    class OpenFileName(ctypes.Structure):
        _fields_ = [
            ("lStructSize", wt.DWORD),
            ("hwndOwner", wt.HWND),
            ("hInstance", wt.HINSTANCE),
            ("lpstrFilter", wt.LPCWSTR),
            ("lpstrCustomFilter", wt.LPWSTR),
            ("nMaxCustFilter", wt.DWORD),
            ("nFilterIndex", wt.DWORD),
            ("lpstrFile", ctypes.c_void_p),
            ("nMaxFile", wt.DWORD),
            ("lpstrFileTitle", wt.LPWSTR),
            ("nMaxFileTitle", wt.DWORD),
            ("lpstrInitialDir", wt.LPCWSTR),
            ("lpstrTitle", wt.LPCWSTR),
            ("Flags", wt.DWORD),
            ("nFileOffset", wt.WORD),
            ("nFileExtension", wt.WORD),
            ("lpstrDefExt", wt.LPCWSTR),
            ("lCustData", wt.LPARAM),
            ("lpfnHook", ctypes.c_void_p),
            ("lpTemplateName", wt.LPCWSTR),
            ("pvReserved", ctypes.c_void_p),
            ("dwReserved", wt.DWORD),
            ("FlagsEx", wt.DWORD),
        ]

    ext = suggested.rsplit(".", 1)[-1] if "." in suggested else ""
    label = f"{ext.upper()} file (*.{ext})" if ext else "All files"
    pattern = f"*.{ext}" if ext else "*.*"
    filters = f"{label}\0{pattern}\0All files (*.*)\0*.*\0\0"
    buf = ctypes.create_unicode_buffer(suggested, 32768)
    ofn = OpenFileName()
    ofn.lStructSize = ctypes.sizeof(OpenFileName)
    ofn.hwndOwner = ctypes.windll.user32.GetForegroundWindow()
    ofn.lpstrFilter = filters
    ofn.nFilterIndex = 1
    ofn.lpstrFile = ctypes.cast(buf, ctypes.c_void_p)
    ofn.nMaxFile = 32768
    ofn.lpstrInitialDir = str(initial_dir)
    ofn.lpstrTitle = SAVE_DIALOG_TITLE
    ofn.lpstrDefExt = ext or None
    ofn.Flags = 0x00080000 | 0x00000002 | 0x00000800 | 0x00000008
    if not ctypes.windll.comdlg32.GetSaveFileNameW(ctypes.byref(ofn)):
        return None
    return Path(buf.value)


def _tk_save_dialog(suggested: str, initial_dir: Path) -> Path | None:
    import tkinter
    from tkinter import filedialog

    root = tkinter.Tk()
    root.withdraw()
    root.attributes("-topmost", True)
    try:
        ext = suggested.rsplit(".", 1)[-1] if "." in suggested else ""
        chosen = filedialog.asksaveasfilename(
            title=SAVE_DIALOG_TITLE,
            initialdir=str(initial_dir),
            initialfile=suggested,
            defaultextension=f".{ext}" if ext else "",
        )
    finally:
        root.destroy()
    return Path(chosen) if chosen else None


def open_native_save_dialog(suggested: str, initial_dir: Path) -> Path | None:
    if sys.platform == "win32":
        return _win32_save_dialog(suggested, initial_dir)
    return _tk_save_dialog(suggested, initial_dir)


def handle_save_request(
    payload_json: str,
    *,
    allowed_roots: Iterable[Path],
    picker: SavePicker,
) -> str:
    roots = [Path(r) for r in allowed_roots]
    try:
        payload = json.loads(payload_json or "{}")
        suggested = sanitize_suggested_filename(payload.get("suggested_name"))
        content_b64 = payload.get("content_b64")
        source: Path | None = None
        data: bytes | None = None
        if content_b64:
            data = base64.b64decode(content_b64, validate=True)
        else:
            source = resolve_allowed_local_source(payload.get("file_url"), roots)
            if source is None:
                return json.dumps({"status": "error", "message": "source file is not an allowed download"})
        target = picker(suggested, default_initial_dir())
        if target is None:
            return json.dumps({"status": "cancelled"})
        target = Path(target)
        target.parent.mkdir(parents=True, exist_ok=True)
        if data is not None:
            target.write_bytes(data)
        elif source is not None:
            target.write_bytes(source.read_bytes())
        return json.dumps({"status": "saved", "path": str(target)})
    except (json.JSONDecodeError, binascii.Error, OSError, RuntimeError, ValueError) as exc:
        return json.dumps({"status": "error", "message": f"{type(exc).__name__}: {exc}"})
