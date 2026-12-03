"""Configuration for query ranking and result rendering."""

from __future__ import annotations

import tomllib
import math
from dataclasses import dataclass, field, fields, replace
from pathlib import Path

from .shape import HardLimits, SoftParams


MATCH_MODES = ("soft", "medium", "hard", "exact")
_LIMIT_NAMES = ("min_scale", "max_scale", "max_translate_frac", "max_rot_deg")


@dataclass(frozen=True)
class LevelPreset:
    min_scale: float = 0.8
    max_scale: float = 1.25
    max_translate_frac: float = 0.10
    max_rot_deg: float = 6.0
    cost_weight: float = 0.1
    coarse_n: int = 500
    exact_max_area_ratio: float = 2.0
    exact_max_centroid_frac: float = 0.10


def _default_levels():
    return {
        "medium": LevelPreset(),
        "hard": LevelPreset(min_scale=0.9, max_scale=1.11, max_translate_frac=0.05,
                            max_rot_deg=3.0, coarse_n=1000),
        "exact": LevelPreset(min_scale=1.0, max_scale=1.0, max_translate_frac=0.0,
                             max_rot_deg=0.0, cost_weight=0.0, coarse_n=1000),
    }


@dataclass(frozen=True)
class RetrievalConfig:
    hard_limits: HardLimits | None = None
    levels: dict[str, LevelPreset] = field(default_factory=_default_levels)
    _hard_limit_overrides: dict[str, float] | None = field(default=None, repr=False)
    soft_params: SoftParams = SoftParams()
    coarse_n: int = 2000
    hard_coarse_n: int | None = None
    _medium_coarse_override: int | bool | None = field(default=None, repr=False)
    workers: int = 8
    k: int = 60
    semantic_weight: float = 0.0
    structure_weight: float = 0.3
    face_weight: float = 0.3
    pool_keys: int = 150
    rows_per_key: int = 3
    face_score_threshold: float = 0.6
    face_missing_score: float = 0.5
    face_model: str | None = None
    hard_axis_ecc_threshold: float = 0.8
    # Principal-axis estimates are noisy (several degrees under small edits),
    # so the axis exclusion only drops candidates beyond max_rot_deg + margin.
    hard_axis_margin_deg: float = 10.0
    coarse_method: str = "auto"
    pca_shortlist_factor: int = 20
    min_subject_score: float = 0.5
    languages: tuple[str, ...] = ("en",)
    keep_no_speech: bool = False
    # Result merging: keep only the best object per source clip ("clip") or per shot ("shot").
    dedupe: str = "clip"
    # Match level used when a front end (app radio, query CLI) is not told one.
    default_mode: str = "exact"

    def __post_init__(self):
        explicit = self._hard_limit_overrides
        if explicit is None:
            explicit = ({name: getattr(self.hard_limits, name) for name in _LIMIT_NAMES}
                        if self.hard_limits is not None else {})
        object.__setattr__(self, "_hard_limit_overrides", dict(explicit))
        if self.hard_limits is None:
            object.__setattr__(self, "hard_limits", HardLimits())
        coarse_override = self._medium_coarse_override
        if coarse_override is None:
            coarse_override = int(self.hard_coarse_n) if self.hard_coarse_n is not None else False
        object.__setattr__(self, "_medium_coarse_override", coarse_override)
        object.__setattr__(self, "hard_coarse_n", int(coarse_override) if coarse_override is not False
                           else self.levels["medium"].coarse_n)
        method = str(self.coarse_method).lower()
        if method not in {"auto", "exact", "pca"}:
            raise ValueError("coarse_method must be one of auto, exact, pca")
        if int(self.pca_shortlist_factor) < 1:
            raise ValueError("pca_shortlist_factor must be >= 1")
        dedupe = str(self.dedupe).strip().lower()
        if dedupe not in {"clip", "shot"}:
            raise ValueError("dedupe must be one of clip, shot")
        object.__setattr__(self, "dedupe", dedupe)
        default_mode = str(self.default_mode).strip().lower()
        if default_mode not in MATCH_MODES:
            raise ValueError("default_mode must be one of " + ", ".join(MATCH_MODES))
        object.__setattr__(self, "default_mode", default_mode)
        object.__setattr__(self, "coarse_method", method)
        object.__setattr__(self, "pca_shortlist_factor", int(self.pca_shortlist_factor))
        for name in ("pool_keys", "rows_per_key"):
            value = getattr(self, name)
            try:
                number = float(value)
            except (TypeError, ValueError):
                raise ValueError(f"{name} must be an integer >= 1") from None
            if isinstance(value, bool) or not math.isfinite(number) or not number.is_integer() or number < 1:
                raise ValueError(f"{name} must be an integer >= 1")
            object.__setattr__(self, name, int(number))
        for name in ("structure_weight", "face_weight", "face_score_threshold", "face_missing_score"):
            try:
                number = float(getattr(self, name))
            except (TypeError, ValueError):
                raise ValueError(f"{name} must be finite and nonnegative") from None
            if not math.isfinite(number) or number < 0 or (name.startswith("face_") and name not in ("face_weight",) and number > 1):
                raise ValueError(f"{name} must be finite and " + ("between 0 and 1" if name in ("face_score_threshold", "face_missing_score") else "nonnegative"))
            object.__setattr__(self, name, number)
        object.__setattr__(self, "min_subject_score", float(self.min_subject_score))
        languages = self.languages.split(",") if isinstance(self.languages, str) else self.languages
        object.__setattr__(self, "languages", tuple(str(lang).strip().lower() for lang in languages if str(lang).strip()))

    def level_for(self, mode: str) -> LevelPreset:
        if mode not in MATCH_MODES:
            raise ValueError("mode must be one of soft, medium, hard, exact")
        if mode == "soft":
            return LevelPreset(cost_weight=self.soft_params.cost_weight, coarse_n=self.coarse_n)
        preset = self.levels[mode]
        return replace(preset, coarse_n=int(self._medium_coarse_override)) if mode == "medium" and self._medium_coarse_override is not False else preset

    def coarse_n_for(self, mode: str) -> int:
        return int(self.level_for(mode).coarse_n)

    def limits_for(self, mode: str) -> HardLimits:
        preset = self.level_for(mode)
        if mode == "exact":
            return HardLimits(1.0, 1.0, 0.0, 0.0)
        limits = HardLimits(**{name: getattr(preset, name) for name in _LIMIT_NAMES})
        if mode in ("medium", "hard"):
            limits = replace(limits, **self._hard_limit_overrides)
        return limits

    @property
    def min_scale(self): return self.hard_limits.min_scale
    @property
    def max_scale(self): return self.hard_limits.max_scale
    @property
    def max_translate_frac(self): return self.hard_limits.max_translate_frac
    @property
    def max_rot_deg(self): return self.hard_limits.max_rot_deg


def load_retrieval_config(path: str | Path | None = None) -> RetrievalConfig:
    """Load TOML config, falling back to the tracked defaults."""

    target = Path(path) if path else Path(__file__).resolve().parents[2] / "configs" / "retrieval.toml"
    values: dict = {}
    if target.is_file():
        with target.open("rb") as handle:
            raw = tomllib.load(handle)
            values = raw.get("retrieval", raw)
    hard_values = dict(values.get("hard_limits", values.get("hard", {})))
    soft_values = dict(values.get("soft_params", values.get("soft", {})))
    hard_names = {field.name for field in fields(HardLimits)}
    soft_names = {field.name for field in fields(SoftParams)}
    hard = HardLimits(**{name: hard_values.get(name, values.get(name)) for name in hard_names if name in hard_values or name in values})
    soft = SoftParams(**{name: soft_values.get(name, values.get(name)) for name in soft_names if name in soft_values or name in values})
    levels = _default_levels()
    for name, preset in levels.items():
        level_values = values.get("levels", {}).get(name, {})
        allowed = ({"exact_max_area_ratio", "exact_max_centroid_frac", "coarse_n"}
                   if name == "exact" else {*_LIMIT_NAMES, "cost_weight", "coarse_n"})
        levels[name] = replace(preset, **{key: value for key, value in level_values.items() if key in allowed})
    explicit_limits = {name: hard_values.get(name, values.get(name))
                       for name in hard_names if name in hard_values or name in values}
    method = str(values.get("coarse_method", "auto")).lower()
    if method not in {"auto", "exact", "pca"}:
        raise ValueError("coarse_method must be one of auto, exact, pca")
    factor = int(values.get("pca_shortlist_factor", 20))
    if factor < 1:
        raise ValueError("pca_shortlist_factor must be >= 1")
    appearance = values.get("appearance", {})
    return RetrievalConfig(
        hard_limits=hard,
        _hard_limit_overrides=explicit_limits,
        levels=levels,
        soft_params=soft,
        coarse_n=max(1, int(values.get("coarse_n", 2000))),
        hard_coarse_n=max(1, int(values["hard_coarse_n"])) if "hard_coarse_n" in values else None,
        workers=max(1, int(values.get("workers", 8))),
        k=max(1, int(values.get("k", 60))),
        semantic_weight=float(values.get("semantic_weight", 0.0)),
        structure_weight=float(appearance.get("structure_weight", 0.3)),
        face_weight=float(appearance.get("face_weight", 0.3)),
        pool_keys=appearance.get("pool_keys", 150),
        rows_per_key=appearance.get("rows_per_key", 3),
        face_score_threshold=float(appearance.get("face_score_threshold", 0.6)),
        face_missing_score=float(appearance.get("face_missing_score", 0.5)),
        face_model=appearance.get("face_model"),
        hard_axis_ecc_threshold=float(values.get("hard_axis_ecc_threshold", 0.8)),
        hard_axis_margin_deg=max(0.0, float(values.get("hard_axis_margin_deg", 10.0))),
        coarse_method=method,
        pca_shortlist_factor=factor,
        min_subject_score=float(values.get("min_subject_score", 0.5)),
        languages=values.get("languages", RetrievalConfig.languages),
        keep_no_speech=bool(values.get("keep_no_speech", False)),
        dedupe=str(values.get("dedupe", "clip")),
        default_mode=str(values.get("default_mode", "exact")),
    )


def override_config(config: RetrievalConfig, **kwargs) -> RetrievalConfig:
    """Apply CLI style scalar overrides to a config."""
    hard = config.hard_limits
    soft = config.soft_params
    hard_updates = {name: kwargs[name] for name in ("min_scale", "max_scale", "max_translate_frac", "max_rot_deg") if kwargs.get(name) is not None}
    soft_updates = {name: kwargs[name] for name in ("allow_rotation", "ecc_threshold", "cost_weight", "scale_norm", "translate_norm", "rotation_norm_deg") if kwargs.get(name) is not None}
    if hard_updates:
        hard = replace(hard, **hard_updates)
    if soft_updates:
        soft = replace(soft, **soft_updates)
    updates = {name: kwargs[name] for name in ("coarse_n", "hard_coarse_n", "workers", "k", "semantic_weight", "hard_axis_ecc_threshold", "hard_axis_margin_deg", "coarse_method", "pca_shortlist_factor", "min_subject_score", "languages", "keep_no_speech", "dedupe", "structure_weight", "face_weight", "pool_keys", "rows_per_key", "face_score_threshold", "face_missing_score", "face_model") if kwargs.get(name) is not None}
    if "coarse_method" in updates:
        updates["coarse_method"] = str(updates["coarse_method"]).lower()
        if updates["coarse_method"] not in {"auto", "exact", "pca"}:
            raise ValueError("coarse_method must be one of auto, exact, pca")
    if "pca_shortlist_factor" in updates:
        updates["pca_shortlist_factor"] = int(updates["pca_shortlist_factor"])
        if updates["pca_shortlist_factor"] < 1:
            raise ValueError("pca_shortlist_factor must be >= 1")
    if "hard_coarse_n" in updates:
        updates["_medium_coarse_override"] = max(1, int(updates["hard_coarse_n"]))
    return replace(config, hard_limits=hard, _hard_limit_overrides={**config._hard_limit_overrides, **hard_updates}, soft_params=soft, **updates)


load_config = load_retrieval_config


__all__ = ["MATCH_MODES", "LevelPreset", "RetrievalConfig", "load_retrieval_config", "load_config", "override_config"]
