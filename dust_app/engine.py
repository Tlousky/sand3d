from __future__ import annotations

import contextlib
import gc
import logging
import os
from pathlib import Path
import threading
import time
import traceback
from typing import Any, Iterator

from dust_app import policy
from dust_app.domain import (
    GenerationReceipt,
    GenerationRequest,
    PrecisionChoice,
    PrecisionMode,
)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_HF_CACHE = PROJECT_ROOT / ".hf-cache"
os.environ.setdefault("HF_HOME", str(DEFAULT_HF_CACHE))
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "garbage_collection_threshold:0.8")
DEFAULT_MODEL_DIR = PROJECT_ROOT / "models" / "dust-research-v1-9b"
DEFAULT_REPO_ID = "Sandflow/dust-research-v1-9b"
REQUIRED_KERNEL_CACHES: tuple[str, ...] = (
    "kernels--kernels-community--fla",
    "kernels--kernels-community--mamba-ssm",
    "kernels--kernels-community--activation",
    "kernels--kernels-community--einops",
)

_GIB = 1024 ** 3
_PAD_TOKEN_ID = 248044
_DEFAULT_EOS_IDS = [248046, 248044]
MIN_FREE_VRAM_GIB: dict[PrecisionMode, float] = {
    "bf16": 19.5,
    "int8": 11.5,
    "nf4": 7.0,
}


@contextlib.contextmanager
def _prefer_offline_hub(enable: bool) -> Iterator[None]:
    if not enable:
        yield
        return
    import huggingface_hub.constants as hf_const

    hub_logger = logging.getLogger("kernels._internals.hf_hub")
    prev_level = hub_logger.level
    prev_const = hf_const.HF_HUB_OFFLINE
    prev_env = os.environ.get("HF_HUB_OFFLINE")
    hub_logger.setLevel(logging.ERROR)
    hf_const.HF_HUB_OFFLINE = True
    os.environ["HF_HUB_OFFLINE"] = "1"
    try:
        yield
    finally:
        hub_logger.setLevel(prev_level)
        hf_const.HF_HUB_OFFLINE = prev_const
        if prev_env is None:
            os.environ.pop("HF_HUB_OFFLINE", None)
        else:
            os.environ["HF_HUB_OFFLINE"] = prev_env


def _sync_hf_cache_constants(hf_cache: Path) -> None:
    try:
        import huggingface_hub.constants as hf_const

        resolved_home = str(hf_cache.resolve())
        resolved_hub = str((hf_cache / "hub").resolve())
        hf_const.HF_HOME = resolved_home
        hf_const.HF_HUB_CACHE = resolved_hub
        hf_const.HUGGINGFACE_HUB_CACHE = resolved_hub
    except Exception:
        pass


def _enable_kernels_in_place(
    model: Any,
    *,
    device_map: dict[str, int] | str,
    prefer_offline: bool,
) -> None:
    if not isinstance(device_map, dict):
        return
    if prefer_offline:
        try:
            with _prefer_offline_hub(True):
                model.set_use_kernels(True, None, None, device_map)
            return
        except Exception as exc:
            msg = str(exc)
            traceback.clear_frames(exc.__traceback__)
            if "not available in the local cache" not in msg:
                if (isinstance(exc, ModuleNotFoundError) and exc.name == "triton") or (
                    "kernels-community" in msg or "trustedKernelPublisher" in msg
                ):
                    logging.getLogger("dust3d").warning(
                        "Hub kernels unavailable offline; falling back to reference ops: %s",
                        msg,
                    )
                    return
                raise
    try:
        model.set_use_kernels(True, None, None, device_map)
    except Exception as exc:
        msg = str(exc)
        traceback.clear_frames(exc.__traceback__)
        is_triton_missing = isinstance(exc, ModuleNotFoundError) and exc.name == "triton"
        is_kernel_hub_err = "kernels-community" in msg or "trustedKernelPublisher" in msg
        if not (is_triton_missing or is_kernel_hub_err):
            raise
        logging.getLogger("dust3d").warning(
            "Hub kernels unavailable; falling back to reference ops: %s",
            msg,
        )


def resolve_model_source(model_path: str | Path | None = None) -> str:
    if model_path is not None:
        return str(model_path)
    env_path = os.environ.get("DUST_MODEL_PATH", "").strip()
    if env_path:
        return env_path
    if (DEFAULT_MODEL_DIR / "config.json").exists():
        return str(DEFAULT_MODEL_DIR)
    return DEFAULT_REPO_ID


def usable_vram_bytes() -> tuple[int, int]:
    import torch

    free_b, total_b = torch.cuda.mem_get_info()
    pooled_free = max(0, int(torch.cuda.memory_reserved()) - int(torch.cuda.memory_allocated()))
    return min(int(total_b), int(free_b) + pooled_free), int(total_b)


def recommended_precision() -> PrecisionMode:
    try:
        import psutil
        import torch

        if not torch.cuda.is_available():
            return "bf16"
        free_bytes, _total_bytes = usable_vram_bytes()
        free_vram_gib = free_bytes / _GIB
        avail_ram_gib = psutil.virtual_memory().available / _GIB
        if free_vram_gib >= 21.5 and avail_ram_gib >= 8.0:
            return "bf16"
    except Exception:
        pass
    return "nf4"


def resolve_precision(choice: PrecisionChoice | str | None = None) -> PrecisionMode:
    if choice == "bf16":
        return "bf16"
    if choice == "nf4":
        return "nf4"
    if choice == "int8":
        return "int8"
    if choice in (None, "auto"):
        return recommended_precision()
    raise ValueError(f"unsupported precision: {choice!r}")


def vram_status_text() -> str:
    try:
        import torch

        if not torch.cuda.is_available():
            if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
                return "Apple Silicon MPS"
            return "CUDA not available (CPU mode)"
        usable_b, total_b = usable_vram_bytes()
        name = torch.cuda.get_device_name(0)
        return f"{name} | Usable VRAM: {usable_b / _GIB:.1f} / {total_b / _GIB:.1f} GiB"
    except Exception as exc:
        return f"VRAM query unavailable ({exc})"


class DustEngine:
    def __init__(self, model_path: str | Path | None = None) -> None:
        self._explicit_model_path = model_path
        self._lock = threading.Lock()
        self._model: Any = None
        self._processor: Any = None
        self._loaded_precision: PrecisionMode | None = None
        self._loaded_source: str | None = None

    @property
    def is_loaded(self) -> bool:
        return self._model is not None and self._processor is not None

    @property
    def loaded_precision(self) -> PrecisionMode | None:
        return self._loaded_precision

    @property
    def loaded_source(self) -> str | None:
        return self._loaded_source

    def resolve_target_precision(
        self,
        choice: PrecisionChoice | str | None = None,
    ) -> PrecisionMode:
        if choice == "bf16":
            return "bf16"
        if choice == "nf4":
            return "nf4"
        if choice == "int8":
            return "int8"
        if choice in (None, "auto"):
            source = resolve_model_source(self._explicit_model_path)
            if (
                self.is_loaded
                and self._loaded_precision is not None
                and self._loaded_source == source
            ):
                return self._loaded_precision
            return recommended_precision()
        raise ValueError(f"unsupported precision: {choice!r}")

    def unload(self) -> str:
        with self._lock:
            return self._unload_unlocked()

    def _unload_unlocked(self) -> str:
        was_loaded = self._model is not None or self._processor is not None
        prev_prec = self._loaded_precision
        if self._model is not None:
            try:
                from accelerate.hooks import remove_hook_from_submodules

                remove_hook_from_submodules(self._model)
            except Exception:
                pass
        self._model = None
        self._processor = None
        self._loaded_precision = None
        self._loaded_source = None
        gc.collect()
        gc.collect()
        try:
            import torch

            if torch.cuda.is_available():
                torch.cuda.synchronize()
                torch.cuda.empty_cache()
                torch.cuda.ipc_collect()
        except Exception:
            pass
        if was_loaded:
            return f"Unloaded model ({prev_prec}). {vram_status_text()}"
        return f"Model already unloaded. {vram_status_text()}"

    def _ensure_loaded_unlocked(self, precision: PrecisionMode) -> tuple[Any, Any, str]:
        if precision not in MIN_FREE_VRAM_GIB:
            raise ValueError(f"unsupported precision: {precision!r}")
        source = resolve_model_source(self._explicit_model_path)
        if (
            self._model is not None
            and self._processor is not None
            and self._loaded_precision == precision
            and self._loaded_source == source
        ):
            return self._model, self._processor, source

        self._unload_unlocked()

        import torch
        from transformers import (
            AutoProcessor,
            BitsAndBytesConfig,
            Qwen3_5ForConditionalGeneration,
        )

        has_cuda = torch.cuda.is_available()
        has_mps = bool(hasattr(torch.backends, "mps") and torch.backends.mps.is_available())
        if not has_cuda and precision in ("nf4", "int8"):
            raise RuntimeError(
                f"Precision {precision!r} requires an NVIDIA CUDA GPU. "
                "Select 'auto' or 'bf16' on CPU or Apple Silicon."
            )
        if has_cuda:
            free_bytes, _total_bytes = usable_vram_bytes()
            free_gib = free_bytes / _GIB
            min_gib = MIN_FREE_VRAM_GIB[precision]
            if free_gib < min_gib:
                raise RuntimeError(
                    f"Precision {precision!r} requires at least {min_gib:.1f} GiB free VRAM "
                    f"({free_gib:.1f} GiB currently free). Select 'auto' or 'nf4'."
                )

        device_map: dict[str, int] | str = (
            {"": 0} if has_cuda else ("mps" if has_mps else "cpu")
        )
        load_kwargs: dict[str, Any] = {
            "dtype": torch.bfloat16,
            "device_map": device_map,
            "low_cpu_mem_usage": True,
        }
        if precision == "nf4":
            load_kwargs["quantization_config"] = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_use_double_quant=True,
                bnb_4bit_compute_dtype=torch.bfloat16,
                llm_int8_skip_modules=["visual", "lm_head", "mtp"],
            )
        elif precision == "int8":
            load_kwargs["quantization_config"] = BitsAndBytesConfig(
                load_in_8bit=True,
                llm_int8_skip_modules=["visual", "lm_head", "mtp"],
            )

        hf_cache = Path(os.environ.setdefault("HF_HOME", str(DEFAULT_HF_CACHE)))
        if hf_cache.resolve() == DEFAULT_HF_CACHE.resolve():
            _sync_hf_cache_constants(hf_cache)
        is_local = Path(source).is_dir()
        kernels_cached = all(
            (hf_cache / "hub" / name).exists() for name in REQUIRED_KERNEL_CACHES
        )
        try:
            processor = AutoProcessor.from_pretrained(source, local_files_only=is_local)
            model = Qwen3_5ForConditionalGeneration.from_pretrained(
                source,
                local_files_only=is_local,
                use_kernels=False,
                **load_kwargs,
            )
            _enable_kernels_in_place(
                model,
                device_map=device_map,
                prefer_offline=bool(is_local and kernels_cached),
            )
            model.eval()
        except BaseException as exc:
            traceback.clear_frames(exc.__traceback__)
            self._unload_unlocked()
            raise

        self._processor = processor
        self._model = model
        self._loaded_precision = precision
        self._loaded_source = source
        return model, processor, source

    def _prepare_generation(
        self,
        req: GenerationRequest,
        model: Any,
        processor: Any,
    ) -> tuple[dict[str, Any], int, int]:
        import torch

        prompt, images = req.build_prompt()
        if images:
            inputs = processor(text=[prompt], images=images, return_tensors="pt")
        else:
            inputs = processor(text=[prompt], return_tensors="pt")

        target_device = next(model.parameters()).device
        moved = {
            k: v.to(target_device) if hasattr(v, "to") else v
            for k, v in inputs.items()
        }
        prompt_tokens = int(moved["input_ids"].shape[-1])

        cfg_eos = getattr(model.generation_config, "eos_token_id", None)
        raw_eos: list[int] = []
        if isinstance(cfg_eos, int):
            raw_eos.append(cfg_eos)
        elif isinstance(cfg_eos, (list, tuple)):
            raw_eos.extend(int(x) for x in cfg_eos)
        raw_eos.extend(_DEFAULT_EOS_IDS)
        eos_ids = list(dict.fromkeys(raw_eos))

        do_sample = req.temperature > 0.0
        gen_kwargs: dict[str, Any] = {
            **moved,
            "max_new_tokens": req.max_new_tokens,
            "eos_token_id": eos_ids,
            "pad_token_id": _PAD_TOKEN_ID,
            "do_sample": do_sample,
            "use_cache": True,
        }
        if do_sample:
            torch.manual_seed(req.seed)
            if torch.cuda.is_available():
                torch.cuda.manual_seed_all(req.seed)
            gen_kwargs["temperature"] = float(req.temperature)
        else:
            gen_kwargs["temperature"] = None
            gen_kwargs["top_p"] = None
            gen_kwargs["top_k"] = None

        return gen_kwargs, prompt_tokens, len(images)

    def generate(
        self,
        req: GenerationRequest,
        precision: PrecisionChoice | None = None,
    ) -> tuple[str, GenerationReceipt]:
        import torch

        with self._lock, torch.inference_mode():
            target_prec = self.resolve_target_precision(precision)
            t0 = time.perf_counter()
            model, processor, source = self._ensure_loaded_unlocked(target_prec)
            gen_kwargs, prompt_tokens, num_views = self._prepare_generation(req, model, processor)
            output_ids = model.generate(**gen_kwargs)
            new_ids = output_ids[0, prompt_tokens:]
            completion_tokens = int(new_ids.shape[-1])
            tokenizer = getattr(processor, "tokenizer", processor)
            decoded = tokenizer.decode(new_ids, skip_special_tokens=False)
            cleaned = policy.clean_program(decoded)
            receipt = GenerationReceipt(
                model_id=source,
                precision=target_prec,
                header_json=req.header.to_json(),
                mode=req.mode,
                num_views=num_views,
                prompt_tokens=prompt_tokens,
                completion_tokens=completion_tokens,
                elapsed_s=time.perf_counter() - t0,
                temperature=req.temperature,
                seed=req.seed,
            )
            return cleaned, receipt

    def stream_generate(
        self,
        req: GenerationRequest,
        precision: PrecisionChoice | None = None,
    ) -> Iterator[tuple[str, GenerationReceipt | None]]:
        import torch
        from transformers import (
            StoppingCriteria,
            StoppingCriteriaList,
            TextIteratorStreamer,
        )

        class _StopOnEvent(StoppingCriteria):
            def __init__(self, event: threading.Event) -> None:
                super().__init__()
                self._event = event

            def __call__(self, input_ids: Any, scores: Any, **kwargs: Any) -> Any:
                return torch.full(
                    (input_ids.shape[0],),
                    self._event.is_set(),
                    device=input_ids.device,
                    dtype=torch.bool,
                )

        with self._lock:
            target_prec = self.resolve_target_precision(precision)
            t0 = time.perf_counter()
            model, processor, source = self._ensure_loaded_unlocked(target_prec)
            gen_kwargs, prompt_tokens, num_views = self._prepare_generation(req, model, processor)
            tokenizer = getattr(processor, "tokenizer", processor)
            streamer = TextIteratorStreamer(
                tokenizer,
                skip_prompt=True,
                skip_special_tokens=False,
            )
            stop_event = threading.Event()
            gen_kwargs["streamer"] = streamer
            gen_kwargs["stopping_criteria"] = StoppingCriteriaList([_StopOnEvent(stop_event)])

            errors: list[BaseException] = []

            def _worker() -> None:
                try:
                    with torch.inference_mode():
                        model.generate(**gen_kwargs)
                except BaseException as exc:
                    errors.append(exc)
                    streamer.text_queue.put(streamer.stop_signal)

            thread = threading.Thread(target=_worker, daemon=True)
            thread.start()

            chunks: list[str] = []
            try:
                for piece in streamer:
                    chunks.append(piece)
                    yield policy.clean_program("".join(chunks)), None
            finally:
                stop_event.set()
                thread.join()

            if errors:
                raise errors[0]

            raw_full = "".join(chunks)
            final_code = policy.clean_program(raw_full)
            completion_tokens = len(tokenizer.encode(raw_full, add_special_tokens=False))
            receipt = GenerationReceipt(
                model_id=source,
                precision=target_prec,
                header_json=req.header.to_json(),
                mode=req.mode,
                num_views=num_views,
                prompt_tokens=prompt_tokens,
                completion_tokens=completion_tokens,
                elapsed_s=time.perf_counter() - t0,
                temperature=req.temperature,
                seed=req.seed,
            )
            yield final_code, receipt
