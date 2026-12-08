"""Gradio application and UI-independent query engine."""
from __future__ import annotations

import hashlib
import os
from pathlib import Path
import subprocess
import tempfile
import threading
from dataclasses import dataclass
from typing import Any

import numpy as np

from .config import load_paths
from .framing import prepare_image
from .query import query_warnings, resolve_face_model
from .retrieval import Library, QueryObject, rank
from .retrieval_config import MATCH_MODES, load_retrieval_config, override_config


def cut_shot_clip(source, start_s: float, end_s: float, target, error_out=None) -> bool:
    """Cut and encode a shot clip atomically with ffmpeg."""
    source, target = Path(source), Path(target)
    target.parent.mkdir(parents=True, exist_ok=True)
    fd, temp_name = tempfile.mkstemp(prefix=target.stem + ".", suffix=".mp4", dir=target.parent)
    os.close(fd)
    temp = Path(temp_name)
    try:
        cmd = ["ffmpeg", "-y", "-ss", str(max(0.0, float(start_s))), "-i", str(source),
               "-t", str(max(0.01, float(end_s) - float(start_s))), "-vf",
               "scale=w='if(gt(iw,ih),min(640,iw),-2)':h='if(gt(iw,ih),-2,min(640,ih))'",
               "-c:v", "libx264", "-preset", "veryfast", "-pix_fmt", "yuv420p",
               "-c:a", "aac", "-movflags", "+faststart", str(temp)]
        proc = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, check=False)
        if proc.returncode != 0 or not temp.is_file() or temp.stat().st_size == 0:
            if error_out is not None:
                error_out.append(proc.stderr.decode(errors="replace")[-300:])
            return False
        os.replace(temp, target)
        return True
    finally:
        try:
            temp.unlink()
        except FileNotFoundError:
            pass


BUNDLE_MAX_AGE_S = 4 * 3600
# Gradio's cache holds both uploaded query images and copies of played source clips.
# Uploads must outlive a long-open page, so the cache sweep keeps files for a day, while
# the large clip copies are pruned separately after a few hours.
GRADIO_CACHE_MAX_AGE_S = 24 * 3600
VIDEO_CACHE_MAX_AGE_S = 4 * 3600
_VIDEO_SUFFIXES = {".mp4", ".webm", ".mov", ".mkv", ".m4v"}
EXPIRED_UPLOAD_MESSAGE = ("The uploaded image is no longer on the server (it expired or the app restarted). "
                          "Please upload it again.")


def prune_cached_videos(temp_dir: str | os.PathLike | None, max_age_s: float = VIDEO_CACHE_MAX_AGE_S) -> int:
    """Delete video copies in Gradio's cache (``<temp_dir>/<hash>/<file>``) older than ``max_age_s``."""
    import time

    if not temp_dir:
        return 0
    root = Path(temp_dir)
    if not root.is_dir():
        return 0
    cutoff = time.time() - max_age_s
    removed = 0
    for path in root.glob("*/*"):
        try:
            if path.suffix.lower() in _VIDEO_SUFFIXES and path.is_file() and path.stat().st_mtime < cutoff:
                path.unlink()
                removed += 1
                try:
                    path.parent.rmdir()
                except OSError:
                    pass
        except FileNotFoundError:
            pass
    return removed


def _query_image_component(gr, **kwargs):
    """``gr.Image`` that reports an expired upload clearly instead of a preprocessing traceback.

    The wrapper is set on the instance (not a subclass) so the frontend still renders the
    stock Image component. ``gr.Error`` is re-raised by Gradio as a user-facing toast.
    """
    component = gr.Image(**kwargs)
    original = component.preprocess

    def preprocess(payload):
        try:
            return original(payload)
        except FileNotFoundError as exc:
            raise gr.Error(EXPIRED_UPLOAD_MESSAGE) from exc

    component.preprocess = preprocess
    return component


def resize_mask(mask: np.ndarray, shape) -> np.ndarray:
    """Resize a boolean mask to ``shape`` (h, w) with smooth (bilinear, 0.5) edges."""
    import cv2
    height, width = int(shape[0]), int(shape[1])
    soft = cv2.resize(np.asarray(mask, dtype=np.float32), (width, height), interpolation=cv2.INTER_LINEAR)
    return soft >= 0.5


def mask_to_original(mask: np.ndarray, transform, original_shape) -> np.ndarray:
    """Map a mask on the prepared image back onto the uploaded image.

    ``prepare_image`` crops the black bars (``transform.crop``) and resizes the crop; the
    mask is resized back to the crop size and pasted at the crop's position, so pixels in
    the removed bars are 0.
    """
    height, width = int(original_shape[0]), int(original_shape[1])
    x0, y0, x1, y1 = (int(v) for v in transform.crop)
    full = np.zeros((height, width), dtype=bool)
    if x1 > x0 and y1 > y0:
        full[y0:y1, x0:x1] = resize_mask(mask, (y1 - y0, x1 - x0))
    return full


@dataclass(frozen=True)
class Candidate:
    """A SAM candidate in prepared-image coordinates."""
    mask: np.ndarray
    score: float
    area_frac: float

    def __getitem__(self, key: str):
        """Allow the small record to be used as either an object or mapping."""
        if key not in {"mask", "score", "area_frac"}:
            raise KeyError(key)
        return getattr(self, key)


class QueryEngine:
    """Thread-safe, lazy model wrapper used by the Gradio front end."""

    def __init__(self, library_root=None, config=None, retrieval_config=None,
                 device: str = "cpu", sam=None, clip=None, paths=None, preload: bool = False):
        self.device = device
        self._path_message: str | None = None
        self.paths = paths
        if self.paths is None:
            try:
                # Resolve machine paths even when a library root override is
                # supplied: video extraction and model caches still need them.
                self.paths = load_paths(config)
            except FileNotFoundError:
                # Synthetic/test deployments may intentionally omit the local
                # machine config. Keep the explicit library root usable.
                self._path_message = "machine paths are not configured; video clips and model cache paths are unavailable"
        if library_root is None:
            if self.paths is None:
                self.paths = load_paths(config)
            library_root = self.paths.library_root
        self.library_root = Path(library_root)
        self.library = Library.load(self.library_root, preload=preload)
        self.config = resolve_face_model(load_retrieval_config(retrieval_config), self.paths)
        self._sam = sam
        self._clip = clip
        self._lock = threading.RLock()
        self._clip_cache: dict[tuple[tuple[int, ...], str, str, tuple[int, ...], str, str], np.ndarray] = {}
        self.last_message: str | None = self._path_message

    @property
    def sam(self):
        with self._lock:
            if self._sam is None:
                from .models import SamPointSegmenter
                cache = self.paths.hf_cache if self.paths is not None else None
                self._sam = SamPointSegmenter(device=self.device, cache_dir=cache)
        return self._sam

    @property
    def clip(self):
        with self._lock:
            if self._clip is None:
                from .models import ClipEmbedder
                cache = self.paths.hf_cache if self.paths is not None else None
                self._clip = ClipEmbedder(device=self.device, cache_dir=cache)
        return self._clip

    def warm_up(self) -> None:
        """Load SAM and CLIP now; a cold load on the first click can take
        over 40 s on CPU and made the first request fail through the share link."""
        _ = self.sam
        _ = self.clip

    @staticmethod
    def _array(image) -> np.ndarray:
        if isinstance(image, (str, os.PathLike)):
            from PIL import Image
            return np.asarray(Image.open(image).convert("RGB"))
        if hasattr(image, "convert"):
            image = image.convert("RGB")
            return np.asarray(image)
        arr = np.asarray(image)
        if arr.ndim == 2:
            arr = np.repeat(arr[..., None], 3, axis=2)
        if arr.ndim != 3 or arr.shape[2] < 3:
            raise ValueError("image must be an RGB image")
        return np.asarray(arr[..., :3], dtype=np.uint8)

    def candidates(self, image, x: float, y: float, return_transform: bool = False):
        """Prepare *image*, map its pixel click, and run point-SAM.

        Returns ``(prepared_rgb, candidates)`` where each candidate exposes
        ``mask``, ``score`` and ``area_frac`` (and supports mapping-style
        access for UI callbacks). With ``return_transform`` it returns
        ``(prepared_rgb, candidates, transform, (orig_h, orig_w))`` so masks can be
        mapped back to the uploaded image.
        """
        arr = self._array(image)
        prepared, transform = prepare_image(arr, long_side=640)
        px, py = transform.to_prepared(float(x), float(y))
        with self._lock:
            detections = self.sam.masks_at_point(prepared, px, py)
        candidates = [
            Candidate(mask=np.asarray(det.mask, dtype=bool), score=float(det.score),
                      area_frac=float(np.asarray(det.mask, dtype=bool).mean()))
            for det in detections
        ]
        if return_transform:
            return np.asarray(prepared), candidates, transform, tuple(arr.shape[:2])
        return np.asarray(prepared), candidates

    def _clip_vector(self, image: np.ndarray, mask: np.ndarray) -> np.ndarray:
        image = np.asarray(image)
        mask = np.asarray(mask, dtype=bool)
        key = (
            tuple(image.shape), image.dtype.str, hashlib.sha1(image.tobytes()).hexdigest(),
            tuple(mask.shape), mask.dtype.str, hashlib.sha1(mask.tobytes()).hexdigest(),
        )
        with self._lock:
            value = self._clip_cache.get(key)
            if value is None:
                value = np.asarray(self.clip.embed_masked([image], [mask])[0], dtype=np.float32)
                self._clip_cache[key] = value
            return value

    def search(self, prepared, mask, mode=None, semantic=None, k=None,
               min_scale=None, max_scale=None, max_translate=None, max_rot=None,
               min_subject=None, language_only=None, structure_weight=None, face_weight=None):
        image = self._array(prepared)
        mask = np.asarray(mask, dtype=bool)
        mode = (mode or self.config.default_mode).lower()
        if mode not in MATCH_MODES:
            raise ValueError("mode must be one of soft, medium, hard, exact")
        weight = self.config.semantic_weight if semantic is None else float(semantic)
        clip_vector = self._clip_vector(image, mask) if weight != 0 else None
        languages = None if language_only is None else ((self.config.languages or ("en",)) if language_only else ())
        limits = (dict(min_scale=min_scale, max_scale=max_scale,
                       max_translate_frac=max_translate, max_rot_deg=max_rot)
                  if mode in {"medium", "hard"} else {})
        params = override_config(self.config, **limits,
                                 k=k, semantic_weight=weight,
                                 structure_weight=structure_weight, face_weight=face_weight,
                                 min_subject_score=min_subject, languages=languages)
        query = QueryObject.from_mask(image, mask, clip_vector)
        with self._lock:
            results = rank(self.library, query, mode, semantic_weight=weight,
                           k=params.k, params=params)
        warnings = query_warnings(mask, mode, params.limits_for(mode), len(results))
        return results, dict(getattr(results, "timings", {})), warnings

    @property
    def video_cache_dir(self) -> Path:
        """Where shot clips are cached; the Gradio app must list it in ``allowed_paths``."""
        return Path(self.library_root) / "cache" / "shot_clips"

    def shot_video(self, clip_id: str, shot_no: int):
        """Create/cache a small H.264 clip for a library shot."""
        self.last_message = None
        if self.paths is None:
            self.last_message = "video root is not configured"
            return None
        source = Path(self.paths.video_root) / f"{clip_id}.mp4"
        if not source.is_file():
            self.last_message = f"source video is missing: {source}"
            return None
        shot = self.library.shot(clip_id, shot_no)
        if shot is None:
            self.last_message = f"shot not found: {clip_id} shot {shot_no}"
            return None
        start = float(getattr(shot, "start_s"))
        end = float(getattr(shot, "end_s"))
        cache_dir = self.video_cache_dir
        cache_dir.mkdir(parents=True, exist_ok=True)
        target = cache_dir / f"{clip_id}_{int(shot_no)}.mp4"
        if target.is_file() and target.stat().st_size > 0:
            return str(target)
        errors = []
        if not cut_shot_clip(source, start, end, target, errors):
            detail = errors[0] if errors else ""
            self.last_message = f"ffmpeg failed for {clip_id} shot {shot_no}: {detail}".rstrip()
            return None
        return str(target)

    @property
    def clip_link_dir(self) -> Path:
        """Where named symlinks to full source clips live (see :meth:`clip_video`)."""
        return Path(self.library_root) / "cache" / "clip_links"

    def hit_frame(self, clip_id: str, keyframe_id: str | None, t_s: float | None) -> int | None:
        """0-based frame index of a result's keyframe in its source clip.

        Uses the frame index recorded at keyframe extraction; falls back to
        ``round(t_s * fps)`` with the video's actual frame rate.
        """
        row = self.library.keyframe(keyframe_id) if keyframe_id is not None else None
        value = getattr(row, "frame_idx", None) if row is not None else None
        if value is not None and not (isinstance(value, float) and np.isnan(value)):
            return int(value)
        if t_s is None or self.paths is None:
            return None
        import cv2
        capture = cv2.VideoCapture(str(Path(self.paths.video_root) / f"{clip_id}.mp4"))
        fps = float(capture.get(cv2.CAP_PROP_FPS) or 0.0)
        capture.release()
        return int(round(float(t_s) * fps)) if fps > 0 else None

    def clip_video(self, clip_id: str, keyframe_id: str | None = None, t_s: float | None = None):
        """Return ``(path, frame_idx)`` for the full, unmodified source clip of a result.

        The path is a symlink named ``<clip_id>_frame<N>.mp4`` (N = 0-based index of the
        retrieved keyframe), so the file the viewer plays or downloads carries the hit frame.
        Returns ``(None, frame_idx)`` and sets ``last_message`` when the source is unavailable.
        """
        self.last_message = None
        frame_idx = self.hit_frame(clip_id, keyframe_id, t_s)
        if self.paths is None:
            self.last_message = "video root is not configured"
            return None, frame_idx
        source = Path(self.paths.video_root) / f"{clip_id}.mp4"
        if not source.is_file():
            self.last_message = f"source video is missing: {source}"
            return None, frame_idx
        suffix = f"_frame{frame_idx}" if frame_idx is not None else ""
        link = self.clip_link_dir / f"{clip_id}{suffix}.mp4"
        link.parent.mkdir(parents=True, exist_ok=True)
        if not (link.is_symlink() and os.readlink(link) == str(source)):
            temp = link.with_name(f".{link.name}.{os.getpid()}.{threading.get_ident()}")
            try:
                temp.unlink()
            except FileNotFoundError:
                pass
            os.symlink(source, temp)
            os.replace(temp, link)
        # Gradio copies the served clip into its cache; keep those copies short-lived.
        prune_cached_videos(os.environ.get("GRADIO_TEMP_DIR"))
        return str(link), frame_idx

    @property
    def bundle_dir(self) -> Path:
        """Where match-cut bundles are written (one subdirectory per bundle).

        Inside Gradio's cache when the app runs, so serving a bundle does not copy it again.
        """
        base = os.environ.get("GRADIO_TEMP_DIR")
        return Path(base) / "matchcut_bundles" if base else Path(self.library_root) / "cache" / "bundles"

    def source_video(self, clip_id: str) -> tuple[Path | None, dict]:
        """Path and basic stream properties of a result's source clip (``None`` if missing)."""
        if self.paths is None:
            return None, {}
        source = Path(self.paths.video_root) / f"{clip_id}.mp4"
        if not source.is_file():
            return None, {}
        import cv2
        capture = cv2.VideoCapture(str(source))
        info = {"width": int(capture.get(cv2.CAP_PROP_FRAME_WIDTH) or 0),
                "height": int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0),
                "fps": float(capture.get(cv2.CAP_PROP_FPS) or 0.0),
                "frame_count": int(capture.get(cv2.CAP_PROP_FRAME_COUNT) or 0)}
        capture.release()
        return source, info

    def result_mask_full(self, object_id: int, video_size: tuple[int, int] | None) -> np.ndarray:
        """A result's object mask at the source video's resolution ``(h, w)``.

        Library masks are stored at keyframe resolution (long side ~640); keyframes cover
        the whole (bar-free) video frame, so the mask is resized to the video size. Without
        a video size it stays at keyframe resolution.
        """
        mask = np.asarray(self.library.mask(int(object_id)), dtype=bool)
        if video_size is not None and min(video_size) > 0 and tuple(video_size) != mask.shape:
            mask = resize_mask(mask, video_size)
        return mask

    def _prune_bundles(self) -> None:
        import shutil
        import time

        root = self.bundle_dir
        if not root.is_dir():
            return
        cutoff = time.time() - BUNDLE_MAX_AGE_S
        for old in root.iterdir():
            try:
                if old.is_dir() and old.stat().st_mtime < cutoff:
                    shutil.rmtree(old, ignore_errors=True)
            except FileNotFoundError:
                pass

    def discard_bundle(self, path: str | None) -> None:
        """Delete a bundle this engine wrote (e.g. when the viewer selects another result)."""
        import shutil

        if not path:
            return
        directory = Path(path).parent
        if directory.parent == self.bundle_dir:
            shutil.rmtree(directory, ignore_errors=True)

    def match_bundle(self, result, frame_idx: int | None, query: dict | None = None) -> str:
        """Write a ZIP with everything needed to cut a selected result into the query.

        Contents: the unmodified source clip ``<clip>_frame<N>.mp4``; the hit object's mask
        at video resolution ``<clip>_frame<N>_mask.png``; the uploaded query image and its
        subject mask at upload resolution; ``match.json`` with the hit frame, scores, search
        settings and a 2x3 affine mapping source-video pixels onto the query image.
        ``query`` holds ``mask`` (prepared-image mask), ``transform`` (prepare transform),
        ``orig_shape``, ``original`` (uploaded RGB image) and ``params``; all optional.
        """
        import cv2
        import json
        import uuid
        import zipfile
        from .appearance import alignment_matrix

        query = query or {}
        self._prune_bundles()
        source, video = self.source_video(result.clip_id)
        base = f"{result.clip_id}_frame{frame_idx}" if frame_idx is not None else f"{result.clip_id}_object{int(result.object_id)}"
        video_size = (video["height"], video["width"]) if video.get("width") and video.get("height") else None
        result_mask = self.result_mask_full(result.object_id, video_size)
        files = {}
        manifest = {
            "clip_id": result.clip_id, "hit_frame_idx": frame_idx, "hit_time_s": float(result.t_s),
            "shot": {"shot_no": int(result.shot_no), "start_s": result.start_s, "end_s": result.end_s},
            "video": ({"file": f"{base}.mp4", **video} if source is not None else {"file": None, "missing": True}),
            "result_mask": {"file": f"{base}_mask.png", "width": int(result_mask.shape[1]), "height": int(result_mask.shape[0])},
        }
        ok, encoded = cv2.imencode(".png", result_mask.astype(np.uint8) * 255)
        if not ok:
            raise RuntimeError("failed to encode the result mask")
        files[f"{base}_mask.png"] = encoded.tobytes()

        prepared_mask = query.get("mask")
        transform, orig_shape = query.get("transform"), query.get("orig_shape")
        if prepared_mask is not None:
            prepared_mask = np.asarray(prepared_mask, dtype=bool)
            ph, pw = prepared_mask.shape
            if transform is not None and orig_shape is not None:
                full = mask_to_original(prepared_mask, transform, orig_shape)
                x0, y0, x1, y1 = (float(v) for v in transform.crop)
                to_original = np.array([[(x1 - x0) / pw, 0, x0], [0, (y1 - y0) / ph, y0], [0, 0, 1]])
            else:
                full, to_original = prepared_mask, np.eye(3)
            qh, qw = full.shape
            ok, encoded = cv2.imencode(".png", full.astype(np.uint8) * 255)
            if not ok:
                raise RuntimeError("failed to encode the query mask")
            files[f"query_mask_{qw}x{qh}.png"] = encoded.tobytes()
            manifest["query"] = {"mask_file": f"query_mask_{qw}x{qh}.png", "width": int(qw), "height": int(qh)}
            # source video pixel -> keyframe pixel -> query analysis pixel -> uploaded image pixel
            kh, kw = np.asarray(self.library.mask(int(result.object_id))).shape
            vh, vw = video_size or (kh, kw)
            to_keyframe = np.diag([kw / vw, kh / vh, 1.0])
            align = np.vstack((alignment_matrix((kh, kw), (ph, pw), result.transform), [0, 0, 1]))
            manifest["video_to_query_affine"] = (to_original @ align @ to_keyframe)[:2].round(6).tolist()
        original = query.get("original")
        if original is not None:
            ok, encoded = cv2.imencode(".png", cv2.cvtColor(np.asarray(original, dtype=np.uint8), cv2.COLOR_RGB2BGR))
            if ok:
                files["query_image.png"] = encoded.tobytes()
                manifest.setdefault("query", {})["image_file"] = "query_image.png"
        manifest["search"] = dict(query.get("params") or {})
        manifest["result"] = result.to_dict()
        manifest["notes"] = [
            "hit_frame_idx is 0-based in the source clip; the result mask outlines the hit object in that frame.",
            "video_to_query_affine maps (x, y) pixels of the source video frame onto the uploaded query image "
            "(cover-fit plus the match transform), e.g. cv2.warpAffine(frame, M, (query width, query height)).",
            "result.transform is in the retriever's analysis resolution (long side 640); prefer the affine above.",
        ]
        files["match.json"] = json.dumps(manifest, indent=2, default=str).encode()

        directory = self.bundle_dir / uuid.uuid4().hex
        directory.mkdir(parents=True)
        target = directory / f"matchcut_{base}.zip"
        temp = directory / f".{target.name}.part"
        with zipfile.ZipFile(temp, "w") as archive:
            if source is not None:
                # Already compressed: store the clip as-is.
                archive.write(source, f"{base}.mp4", compress_type=zipfile.ZIP_STORED)
            for name, data in files.items():
                archive.writestr(name, data, compress_type=zipfile.ZIP_DEFLATED)
        os.replace(temp, target)
        return str(target)

    def allowed_paths(self) -> list[str]:
        """Directories Gradio must be allowed to serve files from.

        Gradio resolves symlinks before its allow-list check, so both the video root
        and the target directories of its video file links must be listed.
        """
        allowed = [str(self.video_cache_dir), str(self.clip_link_dir), str(self.bundle_dir)]
        if self.paths is not None:
            root = Path(self.paths.video_root)
            allowed.append(str(root))
            targets = set()
            if root.is_dir():
                with os.scandir(root) as entries:
                    for entry in entries:
                        try:
                            if entry.name.lower().endswith(".mp4") and entry.is_symlink() and entry.is_file():
                                targets.add(str(Path(entry.path).resolve(strict=True).parent))
                        except OSError:
                            # Ignore broken or concurrently removed links.
                            continue
            allowed.extend(path for path in sorted(targets) if path not in allowed)
        return allowed


__all__ = ["Candidate", "QueryEngine", "cut_shot_clip"]


def _result_gallery_item(engine, prepared, query_mask, result, rank: int):
    """Build a compact candidate/overlay panel for the Gradio gallery."""
    from .render import result_panel
    panel = result_panel(engine.library, prepared, query_mask, result)
    caption = f"#{rank} {result.clip_id[:12]}… shot {result.shot_no}"
    if result.start_s is not None and result.end_s is not None:
        caption += f" [{result.start_s:.2f}-{result.end_s:.2f}s]"
    caption += f" score={result.final_score:.3f} IoU={result.iou:.3f} cost={result.transform_cost:.3f}"
    if getattr(result, "subject_score", None) is not None:
        caption += f" subject={result.subject_score:.3f}"
    if getattr(result, "clip_lang", None):
        caption += f" lang={result.clip_lang}"
    if result.clip_cosine is not None:
        caption += f" CLIP={result.clip_cosine:.3f}"
    if getattr(result, "structure_sim", None) is not None:
        caption += f" struct={result.structure_sim:.2f}"
    if getattr(result, "face_term", None) is not None:
        caption += f" face={result.face_term:.2f}"
    return panel, caption


def _ensure_gradio_temp_dir() -> str:
    """Point Gradio's upload dir at a per-user folder unless GRADIO_TEMP_DIR is set.

    Gradio defaults to ``/tmp/gradio``; on a shared host another user may own it and every
    upload then fails with a permission error. Gradio reads the variable at import time, so
    this must run before ``import gradio``.
    """
    current = os.environ.get("GRADIO_TEMP_DIR")
    if current:
        return current
    try:
        user = str(os.getuid())
    except AttributeError:  # pragma: no cover - non-POSIX
        user = os.environ.get("USERNAME", "user")
    path = Path(tempfile.gettempdir()) / f"gradio-{user}"
    path.mkdir(mode=0o700, parents=True, exist_ok=True)
    os.environ["GRADIO_TEMP_DIR"] = str(path)
    return str(path)


def _limit_slider_values(cfg, mode: str) -> tuple[float, float, float, float]:
    """Transform-limit slider values shown for a match level (locked ones for soft/exact)."""
    if mode == "exact":
        return (1.0, 1.0, 0.0, 0.0)
    limits = cfg.limits_for(mode if mode in {"medium", "hard"} else "medium")
    return (limits.min_scale, limits.max_scale, limits.max_translate_frac, limits.max_rot_deg)


def build_app(engine: QueryEngine | None = None, **engine_kwargs):
    """Construct the Gradio Blocks application without launching a server."""
    _ensure_gradio_temp_dir()
    import gradio as gr
    if engine is None:
        engine = QueryEngine(**engine_kwargs)
    cfg = engine.config
    language_label = ("English-language clips only" if not cfg.languages or cfg.languages == ("en",)
                      else f"Only clips in: {', '.join(cfg.languages)}")
    # Gradio copies uploads and every served file into its cache. Sweep it every 30 min,
    # keeping files for a day so an upload survives a long-open page; the large source-clip
    # copies are pruned after VIDEO_CACHE_MAX_AGE_S by prune_cached_videos.
    with gr.Blocks(title="Match-Cut Retriever", delete_cache=(1800, GRADIO_CACHE_MAX_AGE_S)) as app:
        gr.Markdown("# CineDance Match-Cut Retriever\nUpload an image and click a subject to search matching shots.")
        with gr.Row():
            image = _query_image_component(gr, label="Query image", type="numpy")
            prepared_view = gr.Image(label="Prepared image / selected mask", type="numpy", interactive=False)
        candidates = gr.Radio(label="SAM candidates", choices=[], value=None)
        warnings = gr.Markdown()
        with gr.Row():
            mode = gr.Radio(list(MATCH_MODES), value=cfg.default_mode, label="Mode",
                            info="Soft allows any transform; medium and hard progressively limit it; exact matches in place.")
            semantic = gr.Slider(-1, 1, value=float(cfg.semantic_weight), step=0.05, label="Semantic preference (prefer different class ← ignore → prefer same class)")
            face_weight = gr.Slider(0, 1, value=float(cfg.face_weight), step=0.05, label="Face orientation weight")
            min_subject = gr.Slider(0, 1, value=float(getattr(cfg, "min_subject_score", 0.5)), step=0.05, label="Minimum subject score")
            language_only = gr.Checkbox(value=bool(cfg.languages), label=language_label,
                                        info="Curated uploads are always included, regardless of dialogue language.")
            k = gr.Slider(5, 100, value=min(100, max(5, cfg.k)), step=1, label="K (one result per source clip)" if cfg.dedupe == "clip" else "K (one result per shot)")
        initial_limits = cfg.limits_for("medium")
        initial_active = cfg.default_mode in {"medium", "hard"}
        initial_values = _limit_slider_values(cfg, cfg.default_mode)
        hard_limits = cfg.limits_for("hard")
        scale_min = min(0.1, initial_limits.min_scale, hard_limits.min_scale, 1.0)
        scale_max = max(2.0, initial_limits.max_scale, hard_limits.max_scale, 1.0,
                        initial_limits.min_scale, hard_limits.min_scale)
        scale_min = min(scale_min, initial_limits.max_scale, hard_limits.max_scale)
        translate_max = max(1.0, initial_limits.max_translate_frac, hard_limits.max_translate_frac)
        rotation_max = max(180.0, initial_limits.max_rot_deg, hard_limits.max_rot_deg)
        with gr.Accordion("Transform limits (medium / hard)", open=False):
            with gr.Row():
                min_scale = gr.Slider(scale_min, scale_max, value=initial_values[0], step=0.01, label="Minimum scale", interactive=initial_active)
                max_scale = gr.Slider(scale_min, scale_max, value=initial_values[1], step=0.01, label="Maximum scale", interactive=initial_active)
                max_translate = gr.Slider(0, translate_max, value=initial_values[2], step=0.01, label="Max translate (frame width fraction)", interactive=initial_active)
                max_rot = gr.Slider(0, rotation_max, value=initial_values[3], step=1, label="Max rotation (degrees)", interactive=initial_active)
        search_btn = gr.Button("Search", variant="primary")
        timings = gr.Markdown()
        gallery = gr.Gallery(label="Results (top: candidate shot, bottom: aligned overlay)", columns=4, height=900, object_fit="contain", show_label=True)
        breakdown = gr.JSON(label="Result breakdown")
        video_info = gr.Markdown()
        with gr.Row():
            bundle_btn = gr.DownloadButton("Download match-cut bundle (ZIP: source clip + masks + query)", value=None, interactive=False)
            bundle_status = gr.Markdown()
        video = gr.Video(label="Source clip (full, original)", interactive=False)
        state = gr.State({"prepared": None, "items": []})
        result_state = gr.State([])
        # Snapshot of the query behind the current results, so a bundle matches the
        # search even if the viewer picks another candidate mask afterwards.
        search_query = gr.State(None)
        selection = gr.State(None)
        bundle_path = gr.State(None)

        no_download = gr.update(value=None, interactive=False)

        def on_select(img, evt: gr.SelectData = None):
            empty = {"prepared": None, "items": []}
            if img is None or evt is None or evt.index is None:
                return gr.update(), gr.update(), "Upload an image and click a subject.", empty
            try:
                x, y = evt.index[:2]
                prepared, items, transform, orig_shape = engine.candidates(img, x, y, return_transform=True)
                st = {"prepared": prepared, "items": items, "transform": transform, "orig_shape": orig_shape, "original": img}
                if not items:
                    return prepared, gr.update(choices=[], value=None), "SAM returned no masks at this point.", st
                choices = [f"{i}: {item['area_frac']:.1%} (score {item['score']:.3f})" for i, item in enumerate(items)]
                # Show candidate zero by default.
                from .render import _outline
                preview = _outline(prepared, items[0]["mask"], (255, 70, 40))
                return preview, gr.update(choices=choices, value=choices[0]), "Select a candidate mask, then Search.", st
            except Exception as exc:
                return gr.update(), gr.update(), f"Error: {exc}", empty

        def on_candidate(choice, st):
            if not st or st.get("prepared") is None or not choice:
                return gr.update(), st
            idx = int(str(choice).split(":", 1)[0])
            item = st["items"][idx]
            from .render import _outline
            return _outline(st["prepared"], item["mask"], (255, 70, 40)), st

        def on_mode_change(mode_value):
            active = mode_value in {"medium", "hard"}
            values = _limit_slider_values(cfg, mode_value)
            return tuple(gr.update(value=value, interactive=active) for value in values)

        def do_search(choice, st, mode_value, semantic_value, min_subject_value, k_value, min_s, max_s, trans, rot, language_value=None, face_value=None):
            if not st or st.get("prepared") is None or not choice:
                return [], "Click the query image first.", {}, None, no_download, None, ""
            idx = int(str(choice).split(":", 1)[0]); item = st["items"][idx]
            results, t, warns = engine.search(st["prepared"], item["mask"], mode_value, semantic_value, int(k_value), min_s, max_s, trans, rot, min_subject_value, language_value, face_weight=face_value)
            gallery_items = [_result_gallery_item(engine, st["prepared"], item["mask"], r, rank)
                             for rank, r in enumerate(results, 1)]
            msg = "\n".join(f"⚠️ {w}" for w in warns) if warns else ""
            subject_filter = getattr(results, "subject_filter", None)
            if isinstance(subject_filter, str) and subject_filter.startswith("unavailable"):
                msg += ("\n" if msg else "") + f"⚠️ Subject filter unavailable: {subject_filter}"
            language_filter = getattr(results, "language_filter", "off")
            if language_filter.startswith("unavailable"):
                msg += ("\n" if msg else "") + f"⚠️ Language filter {language_filter}"
            if t:
                msg += ("\n" if msg else "") + "Timings: " + ", ".join(f"{key}={value:.3f}s" for key, value in t.items())
                msg += f" (coarse_method={getattr(results, 'coarse_method', 'exact')})"
            msg += ("\n" if msg else "") + f"Language filter: {language_filter}"
            msg += "\n" + f"Appearance: {getattr(results, 'appearance', 'off')}"
            query = {"mask": item["mask"], "transform": st.get("transform"), "orig_shape": st.get("orig_shape"),
                     "original": st.get("original"),
                     "params": {"mode": mode_value or cfg.default_mode, "candidate_mask": idx, "semantic": semantic_value,
                                "face_weight": face_value,
                                "min_subject_score": min_subject_value, "english_only": language_value, "k": int(k_value),
                                "limits": {"min_scale": min_s, "max_scale": max_s, "max_translate_frac": trans, "max_rot_deg": rot}
                                if mode_value in {"medium", "hard"} else None}}
            # A new result list invalidates the previous bundle.
            return gallery_items, msg, {"results": [r.to_dict() for r in results]}, results, no_download, query, ""

        def on_result(result_list, evt: gr.SelectData = None):
            if evt is None or evt.index is None or not result_list:
                return {}, "", None, no_download, None, ""
            idx = evt.index[0] if isinstance(evt.index, (tuple, list)) else evt.index
            try:
                result = result_list[int(idx)]
            except (IndexError, TypeError, ValueError):
                return {"error": "selected result is unavailable"}, "", None, no_download, None, ""
            breakdown = result.to_dict()
            frame_idx = None
            try:
                path, frame_idx = engine.clip_video(result.clip_id, result.keyframe_id, result.t_s)
            except Exception as exc:
                path = None
                breakdown["error"] = str(exc)
            breakdown["hit_frame_idx"] = frame_idx
            if path is None and "error" not in breakdown:
                breakdown["error"] = (
                    getattr(engine, "last_message", None)
                    or "unable to open the source clip"
                )
            info = f"**Clip** `{result.clip_id}`"
            if frame_idx is not None:
                info += f" · **hit frame {frame_idx}** (0-based)"
            if result.t_s is not None:
                info += f" at {float(result.t_s):.2f} s"
            if result.start_s is not None and result.end_s is not None:
                info += f" · shot {result.shot_no} spans {result.start_s:.2f}–{result.end_s:.2f} s"
            # The bundle is written by the chained `make_bundle` so the video shows first.
            return breakdown, info, path, no_download, {"result": result, "frame_idx": frame_idx}, "Preparing bundle…"

        def make_bundle(selected, query, previous):
            engine.discard_bundle(previous)
            if not selected:
                return no_download, None, ""
            try:
                path = engine.match_bundle(selected["result"], selected["frame_idx"], query)
            except Exception as exc:
                return no_download, None, f"⚠️ Bundle unavailable: {exc}"
            size_mb = Path(path).stat().st_size / 1e6
            note = f"Bundle ready: `{Path(path).name}` ({size_mb:.1f} MB)"
            if query is None:
                note += " — without the query mask (search again to include it)"
            return gr.update(value=path, interactive=True), path, note

        # This module uses postponed annotations, so `gr.SelectData` above is only a string that
        # Gradio cannot resolve (gr is a local import); without the real class it never injects
        # the event and every click looks like "no click".
        on_select.__annotations__["evt"] = gr.SelectData
        on_result.__annotations__["evt"] = gr.SelectData

        # Keep the click handler synchronous so Gradio preserves SelectData's
        # pixel index before the longer SAM call is queued.
        image.select(on_select, [image], [prepared_view, candidates, warnings, state], queue=False)
        candidates.change(on_candidate, [candidates, state], [prepared_view, state])
        mode.change(on_mode_change, [mode], [min_scale, max_scale, max_translate, max_rot], queue=False)
        search_btn.click(do_search, [candidates, state, mode, semantic, min_subject, k, min_scale, max_scale, max_translate, max_rot, language_only, face_weight], [gallery, timings, breakdown, result_state, bundle_btn, search_query, bundle_status])
        gallery.select(on_result, [result_state], [breakdown, video_info, video, bundle_btn, selection, bundle_status]).then(
            make_bundle, [selection, search_query, bundle_path], [bundle_btn, bundle_path, bundle_status])
    # Gradio only serves files from cwd/temp unless the directory is allowed at launch.
    allowed_paths = getattr(engine, "allowed_paths", None)
    app.matchcut_allowed_paths = allowed_paths() if callable(allowed_paths) else [str(engine.video_cache_dir)]
    app.matchcut_engine = engine
    return app


def main(argv=None):
    import argparse
    parser = argparse.ArgumentParser(description="Launch the Gradio match-cut query UI")
    parser.add_argument("--config")
    parser.add_argument("--library-root")
    parser.add_argument("--retrieval-config")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=7860)
    parser.add_argument("--share", action="store_true")
    parser.add_argument("--preload", action="store_true", help="load shape fingerprints and masks into RAM")
    parser.add_argument("--no-warmup", action="store_true", help="load SAM/CLIP lazily on the first request instead of at startup")
    args = parser.parse_args(argv)
    # `kill -USR1 <pid>` dumps every thread's stack to stderr (ptrace/py-spy is
    # unavailable on the shared server) for diagnosing a hung request.
    import faulthandler
    import signal
    if hasattr(signal, "SIGUSR1"):
        faulthandler.register(signal.SIGUSR1, all_threads=True)
    if not os.environ.get("GRADIO_TEMP_DIR"):
        # Gradio copies every served file (full source clips included) into its temp dir;
        # keep that on the library disk instead of the shared system /tmp.
        root = args.library_root
        if root is None:
            try:
                root = load_paths(args.config).library_root
            except FileNotFoundError:
                root = None
        if root is not None:
            temp_dir = Path(root) / "cache" / "gradio"
            temp_dir.mkdir(mode=0o700, parents=True, exist_ok=True)
            os.environ["GRADIO_TEMP_DIR"] = str(temp_dir)
    app = build_app(library_root=args.library_root, config=args.config, retrieval_config=args.retrieval_config, device=args.device, preload=args.preload)
    if not args.no_warmup:
        app.matchcut_engine.warm_up()
    launch_kwargs = {"server_name": args.host, "server_port": args.port, "share": args.share}
    allowed = getattr(app, "matchcut_allowed_paths", None)
    if allowed:
        launch_kwargs["allowed_paths"] = list(allowed)
    app.queue().launch(**launch_kwargs)
    return 0


__all__ = ["Candidate", "QueryEngine", "build_app", "cut_shot_clip", "main"]


if __name__ == "__main__":
    raise SystemExit(main())
