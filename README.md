# CineDance Match-Cut Retriever

Click a subject in any image; get back movie shots from CineDance whose objects have a similar
shape, so the two can be joined with a match cut. Part of the CS180 final project
*Berkeley and World Cinema Through Match Cuts* (see `docs/proposal.md`).

Status: stage 7 (Gradio UI) on the 500-clip development library. The design and roadmap are in
`CLAUDE.md`.

## Setup

```bash
uv sync                              # dev machine: core deps + pytest (unit tests only)
uv sync --extra gpu --extra app      # GPU server: models (SAM, CLIP, Mask2Former) + Gradio UI
cp configs/local.example.toml configs/local.toml   # then edit paths
uv run pytest
```

Model inference (library builds, queries, the UI) runs on the GPU server only; the dev machine
runs unit tests on synthetic data and views results. On the server, the UI and the query CLI can
use the CPU (`--device cpu`, the default for the UI) so they need no GPU; building the library does.

On a host that cannot reach GitHub, wrap network commands with the temporary proxy:
`python3 scripts/proxy_run.py -- git push`.

## Data

Uses CineDance-1M (gated, CC-BY-NC-SA). No video, frames, masks, annotations or features are
committed to this repository.

## Building a retrieval library

After object extraction, consolidate the parts and build the PCA shortlist index:

```bash
.venv/bin/python -m matchcut_retriever.library consolidate --config configs/local.toml
.venv/bin/python -m matchcut_retriever.library pca --config configs/local.toml
```

Every `consolidate` creates a new index generation, which makes an older PCA index stale. Re-run
the `pca` command after consolidating before using PCA coarse search.

For the full library, pass `--preload` to the query, app, or self-test command to keep fingerprints
and masks in RAM (about 29 GB, plus PCA projections).

### Subject filter

The subject filter uses BiRefNet saliency to keep library objects that are a main subject of their
frame. It is a hard candidate filter in all four ranking modes; the query mask is never
filtered. The default threshold is `min_subject_score = 0.5` (set it to `0` to disable filtering).

Run the GPU saliency pass, then publish the consolidated subject index:

```bash
.venv/bin/python -m matchcut_retriever.library saliency --config configs/local.toml --device cuda
.venv/bin/python -m matchcut_retriever.library subject-index --config configs/local.toml
```

The saliency pass writes each part's `saliency.npz` (uint8 maps downsampled to long side 160),
`saliency.json` (model and scoring metadata), and `subject.npy` (float16 per-object mask means).
`subject-index` writes `index/subject.npy` and `index/subject.json`, aligned to `object_id` and tied
to the current index generation. Use the CLI override `query --min-subject SCORE`, or adjust the
**Minimum subject score** slider in the app. If the subject index is absent or stale, retrieval
continues without filtering and reports that state in its results.

### Language filter

The language filter restricts retrieval at query time to clips whose spoken language is
configured; it deletes nothing from the library. Label every clip before searching:

```bash
PYTHONPATH=src .venv/bin/python -m matchcut_retriever.language --config configs/local.toml
```

This step needs the optional `lang` extra and must be rerun after ingesting new clips.
`configs/retrieval.toml` controls `languages` (default `["en"]`; an empty list disables
filtering) and `keep_no_speech` (default `false`). The app's **English-language clips only**
checkbox toggles the configured languages. The query and self-test CLIs also accept
`--languages en,fr` (`--languages ""` disables filtering) and `--keep-no-speech`.

## Match levels and query CLI

Candidates are cover-fitted to the query frame before applying the selected similarity transform.
Use `--mode soft|medium|hard|exact` (default: `default_mode` in `configs/retrieval.toml`, shipped as `exact`; the app preselects the same level):

| Level | Additional transform | Geometric score | Coarse shortlist |
|---|---|---|---:|
| soft | unrestricted | IoU minus transform cost | 2000 |
| medium | scale 0.8–1.25, translation ≤ 0.10 frame widths, rotation ≤ 6° | IoU minus transform cost | 500 |
| hard | scale 0.9–1.11, translation ≤ 0.05 frame widths, rotation ≤ 3° | IoU minus transform cost | 1000 |
| exact | identity | in-place IoU | 1000 |

Medium and hard prefilter on feasible area and centroid distance, then optimize the penalized
score inside the limits. Exact prefilters area ratio to 0.5–2.0 and centroid distance to 0.10
frame widths, then measures in-place IoU. All three use principal-axis exclusion; all levels
apply subject and language filters. The semantic term is added to the geometric score.

`configs/retrieval.toml` stores presets in `[retrieval.levels.medium]`,
`[retrieval.levels.hard]`, and `[retrieval.levels.exact]`. Medium and hard set `min_scale`,
`max_scale`, `max_translate_frac`, `max_rot_deg`, `cost_weight` (default 0.1), and `coarse_n`.
Exact sets `exact_max_area_ratio`, `exact_max_centroid_frac`, and `coarse_n`. Soft keeps
`coarse_n` and `soft_params`; legacy `hard_coarse_n` applies to medium. The query CLI flags
`--min-scale`, `--max-scale`, `--max-translate`, and `--max-rot` override medium or hard limits.

```bash
PYTHONPATH=src .venv/bin/python -m matchcut_retriever.query --image image.jpg --x 200 --y 150 --mode medium --out outputs/query
```

The self-test defaults to `--modes soft,medium` and accepts any of the four names.

## Appearance rerank

After geometric and semantic scoring, the optional appearance stage compares aligned
interior grayscale gradient-orientation histograms and, when the query subject contains
a face, the face's screen-space orientation. The structure descriptor resizes the masked
region to 64×64, builds magnitude-weighted unsigned gradient histograms with eight bins
in each of a 4×4 grid of cells, and L2-normalizes each cell. The weighted structure similarity and face
term are added to the existing score. `[retrieval.appearance]` in `configs/retrieval.toml`
sets the structure weight to 0 and the face weight to 0.6 by default
(calibration showed the structure term adds little for face orientation); the app has a slider for the face weight only; use the
query CLI flags `--structure-weight` and `--face-weight` (or the TOML) to change either. Setting both to zero disables
the stage and retains the original ranking without loading candidate keyframes.

When either weight is nonzero, the stage considers only the top `pool_keys` distinct
deduplication keys (default 150), retaining at most `rows_per_key` (default 3) rows per
key, selected by the existing score. Results outside this pool cannot be returned. The
pool is reranked, deduplicated and truncated to K. The face term uses OpenCV YuNet at
`<paths.hf_cache>/opencv_zoo/face_detection_yunet_2023mar.onnx`; set `face_model` in
the appearance table to override the path. If the detector or model is unavailable,
the face term is disabled and the structure term remains available. The score threshold
and missing-face score default to 0.6 and 0.5 respectively and are configurable there.
The self-test instead defaults both appearance weights to zero; its corresponding CLI
flags opt in and are recorded in the compatibility context for resume and merge.

The region is the union of the query and aligned candidate masks, dilated by 3%
of its bounding-box size. Histograms retain cell positions, and their cosine is
clamped to [0, 1]; flat images provide no gradient evidence. Results expose
`structure_sim`, `face_term`, both face yaws, an `appearance` status and
`timings.appearance_s`. No query face disables the face term; a candidate without
a face receives `face_missing_score` when the query has a face.

CPU-only synthetic benchmark: run
`PYTHONPATH=src .venv/bin/python scripts/benchmark_appearance.py`.
On a local AMD Ryzen AI 7 H 450 with eight spawned workers, 450 rows (150 keys × 3,
640×360 synthetic JPEGs) took 1.371 s including pool startup and a median 0.490 s
over three warm runs. This measures the structure stage only, excludes fixture
generation, and uses identical synthetic images at distinct paths. Real-image
quality, YuNet inference cost, and the server's ≤3 s combined-stage target remain
to be measured with real data and the model.

## Result merging

Results are sorted by final score and merged so that each source clip appears once (its
best-scoring shot, keyframe and object); `k = 60` results are returned by default.
`configs/retrieval.toml` sets `dedupe = "clip"` (or `"shot"` for one result per shot) and `k`;
the query CLI accepts `--dedupe clip|shot` and `--k`. The self-test always merges per shot,
because its recall is scored against the source shot.

## Gradio UI

Queries load SAM and CLIP, so run the UI on the GPU server with both extras installed
(`uv sync --extra gpu --extra app`). After building a retrieval library, launch it with:

```bash
.venv/bin/python -m matchcut_retriever.app --config configs/local.toml   # --device cuda:0 for a GPU
```

The interface opens at `http://127.0.0.1:7860`. Upload an image, click the subject, choose a
SAM mask, adjust ranking controls, and press **Search**. To expose a temporary public share link
from the server, run the proxy wrapper:

```bash
python3 scripts/proxy_run.py -- .venv/bin/python -m matchcut_retriever.app --config configs/local.toml --share
```

The proxy is temporary and stays up only while the wrapped app process is running; stop the app
to stop the proxy.

## Human evaluation

The human-evaluation tool compares selected ranking levels with a blind Gradio labeling
workflow. Write a TOML query spec containing one `[[query]]` entry per subject (image path, click
coordinates, optional `mask_index`, `group`, `exclude_clips`, and `note`), then run:

```bash
.venv/bin/python -m matchcut_retriever.human_eval prepare --spec queries.toml --out outputs/eval --config configs/local.toml --device cpu
.venv/bin/python -m matchcut_retriever.human_eval pool --out outputs/eval --config configs/local.toml --k 10 --modes soft,medium,hard,exact
.venv/bin/python -m matchcut_retriever.human_eval annotate --out outputs/eval --config configs/local.toml
.venv/bin/python -m matchcut_retriever.human_eval report --out outputs/eval --k 10
```

`prepare` stores the resized query image, selected mask, candidate preview, and `queries.json`.
`pool` writes mode-specific rankings to `rankings.json`, and a shuffled blind candidate list plus
rendered panels to `items.json` and `panels/`. The annotation page stores labels atomically in
`labels.json`; each query records `usable`, `judged`, `note`, and `saved_at`. `report` reads only
saved labels and writes `report.json` and `report.md`, including P@K, Hit@K, group breakdowns,
returned-count precision, per-query counts, mode overlap, and unjudged items.
