"""OCR and embedding models, and the manager that loads each once per process.

The heavy imports (torch, transformers, rapidocr) happen on first use, so text
search, stats and dry runs stay fast.
"""
from __future__ import annotations

import contextlib
import threading
from collections.abc import Callable
from typing import Protocol

from shotsearch.core.errors import MissingDependencyError, SettingsError
from shotsearch.core.types import ModelState, ModelStatus, OcrModelChoice


class EmbedderLike(Protocol):
    """What the core needs from an embedding model. Tests substitute a stub."""
    name: str
    scale: float  # logit scale used to turn similarities into category probabilities

    def images(self, images: list): ...   # -> (n, d) float32, L2-normalised
    def texts(self, texts: list[str]): ...


def rapidocr_params(params: dict | None) -> dict:
    """Parameters as RapidOCR accepts them. It insists on its own enum objects for the values
    that pick a model, where a config file or the command line can only hold their names."""
    try:
        from rapidocr.utils.typings import EngineType, ModelType, OCRVersion, TaskType
    except ImportError as e:
        raise MissingDependencyError("ocr", "rapidocr is not installed") from e
    enums = {"engine_type": EngineType, "model_type": ModelType, "ocr_version": OCRVersion, "task_type": TaskType}
    out = {}
    for key, value in (params or {}).items():
        enum = enums.get(key.rsplit(".", 1)[-1])
        if enum is not None and isinstance(value, str):
            try:
                value = enum(value)
            except ValueError:
                choices = ", ".join(member.value for member in enum)
                raise SettingsError(f"OCR setting {key}: {value!r} is not one of {choices}") from None
        out[key] = value
    return out


class OCR:
    def __init__(self, params: dict | None = None, threads: int | None = None):
        try:
            from rapidocr import RapidOCR
        except ImportError as e:
            raise MissingDependencyError("ocr", "rapidocr is not installed") from e
        base = {"Global.log_level": "error"}
        if threads:
            base["EngineConfig.onnxruntime.intra_op_num_threads"] = threads
        base.update(rapidocr_params(params))
        try:
            self.engine = RapidOCR(params=base)
        except (ValueError, TypeError, KeyError) as e:  # an unknown key, or a model that does not exist
            raise SettingsError(f"RapidOCR does not accept the OCR settings: {e}") from e

    def __call__(self, image) -> tuple[str, float | None]:
        import numpy as np
        bgr = np.asarray(image)[:, :, ::-1]  # RapidOCR expects OpenCV BGR arrays
        res = self.engine(np.ascontiguousarray(bgr))
        txts = getattr(res, "txts", None) or ()
        scores = getattr(res, "scores", None) or ()
        text = "\n".join(t.strip() for t in txts if t and t.strip())
        conf = float(sum(scores) / len(scores)) if scores else None
        return text, conf


class Embedder:
    """SigLIP (2) through transformers."""

    def __init__(self, model_name: str, device: str = "auto", *,
                 on_download: Callable[[str], None] | None = None,
                 on_download_done: Callable[[str, BaseException | None], None] | None = None,
                 download_progress: bool = False):
        try:
            import torch
            from transformers import AutoImageProcessor, AutoModel, AutoTokenizer
            from transformers.utils import logging as hf_logging
        except ImportError as e:
            raise MissingDependencyError(
                "embeddings", "torch and transformers are needed for embeddings: install the `cpu` or `rocm` extra",
            ) from e
        if device == "auto":
            device = "cuda" if torch.cuda.is_available() else "cpu"
        self.torch, self.device, self.name = torch, device, model_name
        self._hf_logging = hf_logging
        self._on_download, self._on_download_done = on_download, on_download_done
        self._download_progress = download_progress
        # The tokenizer is not safe for concurrent use, and the image processor loads lazily;
        # a search may run on another thread while images are being indexed.
        self._lock = threading.Lock()
        hf_logging.set_verbosity_error()  # config warnings on every load
        self.model = self._pretrained(AutoModel).eval().to(device)
        self.tok = self._pretrained(AutoTokenizer)
        self._image_proc_cls, self._image_proc = AutoImageProcessor, None  # only indexing needs it
        self.scale = self.model.logit_scale.detach().exp().item()

    def _pretrained(self, cls):
        """Load from the local HF cache, skipping the hub round-trip (~1 s); download only if needed."""
        self._hf_logging.disable_progress_bar()  # "Loading weights" bar on every run
        try:
            return cls.from_pretrained(self.name, local_files_only=True)
        except Exception:  # noqa: BLE001 - not cached (or incomplete): the normal path downloads or reports
            if self._on_download:
                self._on_download(self.name)
            if self._download_progress:
                self._hf_logging.enable_progress_bar()
            err: BaseException | None = None
            try:
                return cls.from_pretrained(self.name)
            except BaseException as e:
                err = e
                raise
            finally:
                if self._on_download_done:
                    self._on_download_done(self.name, err)

    def _norm(self, out):
        t = out if isinstance(out, self.torch.Tensor) else getattr(out, "pooler_output", out[0])
        t = t / t.norm(dim=-1, keepdim=True)
        return t.float().cpu().numpy()

    def images(self, images):
        with self._lock:
            if self._image_proc is None:
                self._image_proc = self._pretrained(self._image_proc_cls)
        with self.torch.inference_mode():
            inputs = self._image_proc(images=images, return_tensors="pt").to(self.device)
            return self._norm(self.model.get_image_features(**inputs))

    def texts(self, texts):
        # SigLIP was trained on lowercased text and the SigLIP 2 tokenizer doesn't lowercase:
        # "A Seal" and "a seal" otherwise embed quite differently.
        texts = [t.lower() for t in texts]
        with self.torch.inference_mode():
            with self._lock:
                inputs = self.tok(texts, padding="max_length", max_length=64,
                                  truncation=True, return_tensors="pt").to(self.device)
            return self._norm(self.model.get_text_features(**inputs))


def classify(img_emb, cat_emb, cat_names, scale):
    """Zero-shot: closest category prompt; score is the softmax probability over all categories.

    (SigLIP's own per-pair sigmoid stays near zero for short prompts, so it says
    little about how clear the choice was.)
    """
    import numpy as np
    logits = img_emb @ cat_emb.T * scale
    probs = np.exp(logits - logits.max(axis=1, keepdims=True))
    probs /= probs.sum(axis=1, keepdims=True)
    idx = probs.argmax(axis=1)
    return [(cat_names[i], float(probs[n, i])) for n, i in enumerate(idx)]


StatusListener = Callable[[ModelStatus], None]


class ModelManager:
    """Loads OCR and the embedding model lazily, once, and keeps them for the life of the process.

    Safe to call from several threads: a load happens under a lock, so concurrent
    callers wait for and share the same instance. `status` describes the embedding
    model (the slow one); listeners are called on whichever thread changed it.
    `set_device` and `is_loaded` never wait for that lock (they may be called on a
    UI thread, and a load can take minutes).
    """

    def __init__(self, device: str = "auto", *, download_progress: bool = False,
                 embedder_factory: Callable[..., EmbedderLike] | None = None,
                 ocr_factory: Callable[..., Callable] | None = None):
        self._device = device                 # what the loaded models use (guarded by _load_lock)
        self._next_device: str | None = None  # asked for during a load; applied when the lock is next free
        self._download_progress = download_progress
        self._embedder_factory = embedder_factory
        self._ocr_factory = ocr_factory or OCR
        self._load_lock = threading.Lock()
        self._embedders: dict[str, EmbedderLike] = {}
        self._ocrs: dict[str, Callable] = {}
        self._state_lock = threading.Lock()
        self._status = ModelStatus()
        self._listeners: list[StatusListener] = []

    # -- state ---------------------------------------------------------------- #

    @property
    def status(self) -> ModelStatus:
        with self._state_lock:
            return self._status

    def subscribe(self, listener: StatusListener) -> Callable[[], None]:
        """Call `listener(status)` on every change. Returns a function that unsubscribes."""
        with self._state_lock:
            self._listeners.append(listener)

        def unsubscribe():
            with self._state_lock:
                if listener in self._listeners:
                    self._listeners.remove(listener)
        return unsubscribe

    def _set_status(self, status: ModelStatus):
        with self._state_lock:
            self._status = status
            listeners = list(self._listeners)
        for listener in listeners:
            listener(status)

    # -- models --------------------------------------------------------------- #

    @property
    def device(self) -> str:
        """The torch device asked for last. Models loading on the previous one load again on this one."""
        with self._state_lock:
            return self._next_device or self._device

    @contextlib.contextmanager
    def _locked(self):
        """Hold the load lock; a device change asked for meanwhile is applied on the way in and out."""
        with self._load_lock:
            self._apply_next_device()
            try:
                yield
            finally:
                self._apply_next_device()

    def _apply_next_device(self):
        """Under the load lock: switch to the device asked for, dropping the models loaded on the old one."""
        with self._state_lock:
            device, self._next_device = self._next_device, None
            if device is None or device == self._device:
                return
            self._device = device
            self._embedders.clear()
        self._set_status(ModelStatus())

    def embedder(self, model_name: str) -> EmbedderLike:
        with self._locked():
            emb = self._embedders.get(model_name)
            if emb is not None:
                return emb
            self._set_status(ModelStatus(ModelState.LOADING, model_name, f"loading {model_name}"))
            loading = True

            def on_download(name: str):
                self._set_status(ModelStatus(ModelState.LOADING, name, f"downloading {name}", downloading=True))

            def on_download_done(name: str, err: BaseException | None):
                if loading:
                    return
                with self._state_lock:
                    if not (self._status.state is ModelState.LOADING and self._status.downloading
                            and self._status.model == name):
                        return
                    status = (ModelStatus(ModelState.READY, name) if err is None
                              else ModelStatus(ModelState.FAILED, name, f"{type(err).__name__}: {err}"))
                    self._status = status
                    listeners = list(self._listeners)
                for listener in listeners:
                    listener(status)

            try:
                if self._embedder_factory:
                    emb = self._embedder_factory(model_name, self._device)
                else:
                    emb = Embedder(model_name, self._device, on_download=on_download,
                                   on_download_done=on_download_done, download_progress=self._download_progress)
            except BaseException as e:
                self._set_status(ModelStatus(ModelState.FAILED, model_name, f"{type(e).__name__}: {e}"))
                raise
            finally:
                loading = False
            with self._state_lock:
                self._embedders[model_name] = emb
            self._set_status(ModelStatus(ModelState.READY, model_name))
            return emb

    def ocr(self, params: dict | None = None, threads: int | None = None) -> Callable:
        """An OCR engine for these settings; engines are kept per distinct settings."""
        key = repr((sorted((params or {}).items()), threads))
        with self._locked():
            engine = self._ocrs.get(key)
            if engine is None:
                engine = self._ocrs[key] = self._ocr_factory(params, threads=threads)
            return engine

    def is_loaded(self, model_name: str) -> bool:
        """Whether `model_name` is loaded right now. Never waits for a load in progress."""
        with self._state_lock:
            return model_name in self._embedders

    def set_device(self, device: str):
        """Use another torch device from now on. Loaded embedding models are dropped and load
        again, on the new device, when next needed. Does not wait for a model that is loading:
        that load finishes on the old device, and the change applies right after it."""
        with self._state_lock:
            self._next_device = device
        if self._load_lock.acquire(blocking=False):  # nothing is loading: apply it now
            try:
                self._apply_next_device()
            finally:
                self._load_lock.release()

    def unload(self, model_name: str):
        """Forget a loaded embedding model, e.g. after the index was switched to another one."""
        with self._locked():
            with self._state_lock:
                if self._embedders.pop(model_name, None) is None:
                    return
                remaining = next(iter(self._embedders), None)
            self._set_status(ModelStatus(ModelState.READY, remaining) if remaining else ModelStatus())


# --------------------------------------------------------------------------- #
# which OCR models there are
# --------------------------------------------------------------------------- #

def available_ocr_models() -> list[OcrModelChoice]:
    """The recognition models RapidOCR can use, read from its own model list (no heavy imports).

    Only the one RapidOCR ships with is on disk; it downloads any other on first use.
    Empty if RapidOCR or its model list cannot be found.
    """
    return [OcrModelChoice(version, size, langs)
            for version, tasks in _ocr_routes().items()
            for size, langs in _sizes(tasks.get("rec")).items()]


def ocr_model_params(version: str, model_type: str, lang: str) -> dict:
    """RapidOCR parameters that select this recognition model and a detection model to go with it."""
    params = {"Rec.ocr_version": version, "Rec.model_type": model_type, "Rec.lang_type": lang}
    det = _sizes(_ocr_routes().get(version, {}).get("det"))
    if det:
        # detection models come in fewer sizes and languages than recognition models
        size = model_type if model_type in det else next(iter(det))
        langs = det[size]
        det_lang = lang if lang in langs else "multi" if "multi" in langs else langs[0]
        params.update({"Det.ocr_version": version, "Det.model_type": size, "Det.lang_type": det_lang})
    return params


def _ocr_routes() -> dict:
    import importlib.util
    from pathlib import Path
    try:
        import yaml
        spec = importlib.util.find_spec("rapidocr")  # locates the package without importing it
        if spec is None or not spec.submodule_search_locations:
            return {}
        text = (Path(next(iter(spec.submodule_search_locations))) / "default_models.yaml").read_text(encoding="utf-8")
        routes = yaml.safe_load(text).get("model_routes") or {}
    except Exception:  # noqa: BLE001 - another RapidOCR layout: frontends then offer free-form params only
        return {}
    return {version: tasks for version, tasks in routes.items()
            if isinstance(tasks, dict) and not version.startswith("_")}


def _sizes(task) -> dict[str, tuple[str, ...]]:
    """{model size: languages} for one task ("det" or "rec") of one OCR version."""
    out: dict[str, tuple[str, ...]] = {}
    for size, entries in (task or {}).items():
        if not isinstance(entries, list):
            continue  # "aliases" and the like
        langs: list[str] = []
        for entry in entries:
            for lang in entry.get("supported_langs") or [entry.get("lang")]:
                if lang and str(lang) not in langs:
                    langs.append(str(lang))
        if langs:
            out[str(size)] = tuple(langs)
    return out
