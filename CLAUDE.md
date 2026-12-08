# CineDance Match-Cut Retriever

这是 CS180 final project（*Berkeley and World Cinema Through Match Cuts*）里由我负责的**检索器**部分。项目背景见 `docs/proposal.md`，课程要求见 `docs/instruction.md`。`docs/retriever-dev-plan.md` 是早期计划，**和本文件冲突时以本文件为准**。

你的角色：不断提出实现方案、实现、跑出结果给我看，再根据反馈迭代。算法细节由你来提案，产品层面的决定（下面"已定决策"一节）不要擅自改；想改就先问我。

---

## 1. 检索器做什么

上传**任意一张图片**（主要是校园画面，也可以是电影帧或手机照片），**在图上点选一个主体**，系统从 CineDance 电影镜头库里返回 top-K 个镜头：这些镜头里有某个对象和被点选主体**形状相似**，可以和查询画面形成 match cut。

每条结果包含：clip id、镜头编号和起止时间、命中的关键帧时间、命中对象的 mask 和 bbox、对齐所需的变换（平移、缩放、旋转）、分数分解（形状分、变换代价、语义相似度）。

## 2. 已定决策（改动前先问我）

| 方面 | 决定 |
|---|---|
| 查询输入 | 任意图片；**必须点选主体**，用 SAM 单点出 mask（可在多个候选 mask 之间切换） |
| 匹配目标 | **主体之间的形状匹配**，再加**外观重排**（2026-12-02 用户定，"A + B 人脸朝向"，起因是组员反馈"只有形状相似，人脸朝向不一样"）：A = 对齐后 mask 内部的 HOG 结构相似度，B = 主体内人脸的左右朝向（YuNet）一致度。默认结构项 0、人脸项 0.6（2026-12-02 用户定，`[retrieval.appearance]`），界面上只有人脸朝向滑杆（结构项的滑杆 2026-12-04 按用户要求去掉，仍可在配置或命令行里设），两项都为 0 时与纯形状结果完全相同。不做构图/布局、运动通道 |
| 主体约束 | **库里的候选对象必须是所在画面的主体之一**（2026-11-27 定）：每张关键帧跑 BiRefNet 显著性，对象的 `subject_score` = mask 内平均显著性，两种模式都只检索 `subject_score ≥ 0.5` 的对象（在粗筛之前过滤）。阈值写在配置里，界面上可调；查询端不过滤 |
| 语种约束 | **只检索英语对白的 clip**（2026-12-01 定，"方案 A"）：查询时过滤，库里什么都不删。语种按官方 annotation 的 `transcript` 用 lingua 判定，写在 `<library>/clip_language.csv`；没有对白的 clip（`no_speech`）默认也排除，配置 `keep_no_speech = true` 可放回。配置 `languages = ["en"]`，界面上有复选框可关掉。**2026-12-03 用户批准删除非英语 clip**（见第 3.1 节），"库里什么都不删"不再成立 |
| 四个匹配等级 | 2026-12-01 用户改定（原来是 soft / hard 两种模式），目的是 match 时用尽量小的变换。**soft**：不限变换，分数 = IoU − λ·变换代价，不过滤。**medium**：缩放 0.8–1.25、平移 ≤ 画面宽度 10%、旋转 ≤ 6°（原 hard 的范围）。**hard**：缩放 0.9–1.11、平移 ≤ 5%、旋转 ≤ 3°。medium / hard 都只保留能在范围内对齐的候选，并在范围内搜索使 IoU − λ·变换代价最大的变换（λ = 0.1），所以变换越小越靠前。**exact**：不做任何变换，cover-fit 后原地算 IoU。各档参数写在 `configs/retrieval.toml` 的 `[retrieval.levels.*]`，界面上选 medium / hard 时范围滑杆自动填入预设值、可再微调。**默认等级是 exact**（2026-12-02 用户定，配置 `default_mode`，界面预选、命令行不加 `--mode` 时用它） |
| 语义滑杆 | 查询主体和候选对象各自用 mask 抠出来算 CLIP 向量，取余弦相似度。界面滑杆从"偏好不同类"（-1）经"不管语义"（0，默认）到"偏好同类"（+1） |
| 镜头切分 | 用官方 annotation 的 `start_sec` / `end_sec`，**但要先测边界准不准**（见第 7 节第 1 阶段）。**库里不对镜头去重** |
| 关键帧 | 每个镜头取 3 帧：镜头时长的 20% / 50% / 80% 处 |
| 库的单位 | **关键帧里的每个对象**都是一条独立索引（一个镜头可能有几十条） |
| 分割模型 | **Mask2Former 全景分割 + SAM2 自动分割，两者合并**（第 3 阶段 bake-off 后选定，2026-11-23）。同一帧里两者 IoU > 0.8 的 mask 只留一个（留 Mask2Former 的，带类别名）。Mask2Former 给完整物体剪影，SAM2 补小物体和部件 |
| 结果合并 | **同一个原始片段（clip）在结果里只出现一次**，保留得分最高的那条（镜头、帧、对象）；每次返回 60 条，按分数递减排序（2026-12-01 用户改定，原来是"同一镜头只出现一次、默认 20 条"）。配置 `dedupe = "clip"`（可改回 `"shot"`）、`k = 60`。自测仍按镜头合并（召回按原镜头计） |
| 规模推进 | 先用 500 个 clip 开发和调参 → 方法定了再跑全量 → 之后新下载的 clip 增量入库 |
| 界面 | 先做命令行（`--image --x --y`）加结果网格图，再做 **Gradio 界面并开公开 share 链接** |
| 评估 | 自动自测加人工标注（见第 6 节）。人工标注 2026-11-27 暂停（用户认为用处不大） |
| `auto_matchcut` | **不依赖、不导出 PairConfig**，检索器独立交付。它的代码可以参考，但不 import |
| 日程 | 不赶日程，按正常节奏开发 |

## 3. 数据

### 3.1 视频

- 位置：服务器 `/data0/lvanzhe/CineDance_01/video_live/<video_id>.mp4`。截至 2026-11-24 有 18,423 个真人电影 clip（约 250 小时、490 GB），来自 HF 分片 part0000–part0015。下载任务已于 2026-11-23 因 /data0 空间不足自动停止（剩约 115 GB），暂不继续。
- 这个目录**只读**：不要在 `CineDance_01/` 里写任何东西，也不要干预 `meta/download_more.sh` 和 `split_shard_server.py`。（唯一例外：2026-12-03 用户批准删掉了非英语视频，见下一条。）
- **非英语 clip 已删除（2026-12-03）**：按 `full/clip_language.csv` 删掉 lang 不是 en / unknown / 空（no_speech）的 8,706 个视频，释放 259 GB；`video_live/` 剩 9,717 个（en 7,970 + no_speech 1,732 + unknown 15），/data0 剩约 262 GB。名单在 `/data2/lvanzhe/matchcut_library/full/deleted_non_en_clips.txt`，脚本 `full/prune_non_en.py`。`manifest/*.tsv` 和 `labels_v5.csv` 没改，仍列着已删的 clip，增量入库判断新 clip 时要排除这份名单。下载脚本只会往后取新分片，不会重新下回已删的。dev500 库没有裁剪，其中非英语 clip 的视频也已不存在。
- **继续下载（2026-12-03 用户要求）**：从 part0016 往后逐个分片下载，直到 /data0 剩余不足 50 GiB。每个分片只解压**非动漫且英语对白**（`speech` / `short` 且 lang = en，不含 no_speech）的 clip，其余丢弃，tar 用完即删。工具是 `python -m matchcut_retriever.shard_fetch run`（调用 `~/.local/bin/download_cinedance_12.py` 下载；每写一个 clip 前检查剩余空间不低于 50 GiB；新 manifest 多一列 `lang`）。语种标签预先给全部 171,456 个非动漫 clip 算好，在 `/data2/lvanzhe/matchcut_library/raw/lang_all/clip_language.csv`（en 74,078 个；与 `full/clip_language.csv` 的 18,423 个逐条一致）。日志 `/data2/lvanzhe/shard_fetch/run.log`，PID 在同目录 `run.pid`。**2026-12-04 04:32 结束**：part0016–0027 完整处理，part0028 解压到一半触到 50 GiB 下限后停止（只有 `manifest/cinedance-video-part0028.tar.incomplete.tsv`，tar 已删，剩下的英语 clip 没解压）。共新增 6,191 个英语 clip、约 179 GB（其中约 20 个 mixed 进了 `video_review/`）；`video_live/` 现有 15,887 个，/data0 剩 87 GB。每个分片约 490–530 个英语 clip、14–15 GB；中途 curl 断流（status 18）几次，都由自动重试续传完成。这些新 clip 还没入库，入库按第 6.1 节增量流程另做。
- `video_review/`（mixed / uncertain，44 个）不入库。`*.part` 是正在写入的文件，跳过。
- `manifest/*.tsv` 和 `meta/labels_v5.csv` 记录了每个 clip 来自哪个 shard、属于哪个标签。增量入库时用它们判断哪些 clip 是新的。
- clip 格式：h264，23.976 / 24 / 25 fps，宽度多为 1920，**高度多为 436–982**，看起来黑边已经裁掉了。每个 clip 10–111 秒（中位数 44 秒），是**多镜头**的叙事片段。
- 数据集是 CineDance-1M 的第 1 部分（[HF](https://huggingface.co/datasets/CineDance/CineDance_01)，[论文 arXiv 2606.09639](https://arxiv.org/abs/2606.09639)），HF 上是门控访问，许可证 **CC-BY-NC-SA**。

### 3.2 官方标注

- HF 上的 `annotation/cinedance-annotation-part1.tar.gz`（1.07 GB），每个 clip 一个 `<video_id>.json`。下载解压到 `/data2/lvanzhe/matchcut_library/raw/annotations/`。
- 服务器上通过 `HF_ENDPOINT=https://hf-mirror.com` 加 `HF_TOKEN` 下载（两者都在 `~/.bashrc` 里）。**token 绝不写进仓库或日志。**
- 用到的字段：
  - `media`：`duration_sec`、`fps`、`width`、`height`、`num_shots`
  - `shots[]`：`shot_no`、`start_sec`、`end_sec`、`shot_type`（`scale` / `angle` / `movement` / …）、`shot_description`、`brief_caption`
- **已核对（第 1 阶段，2026-11-23）**：
  - annotation 的 `width`/`height`/`duration_sec` 和实际文件一致；时间都以秒为单位。
  - dev500 里有 13/500 个 clip 的 `media.fps` 和实际帧率不一致（时长一致），按秒换算帧号时**一律用视频的实际帧率**。
  - 30 个 clip、353 个官方边界：89.5% 与检出的切点同帧，99.4% 在 ±2 帧内，最多偏 3 帧（官方边界偶尔比实际晚 1–3 帧）。官方漏标的硬切约 4 处（约 1%），其中 2 处是 clip 结尾切黑。
  - 结论：官方镜头边界可以直接用；关键帧取在 20/50/80% 处，几帧的偏差没有影响。

### 3.3 检索库（我们生成的）

- **Drive 手选素材入库（2026-12-07 用户要求，12-08 UTC 执行）**：`drive-download-20261208T055829Z-1-001.zip` 的 21 段视频已上传并建库，合计 491.01 s。CPU 用 PySceneDetect AdaptiveDetector 检出 135 个镜头，按既有 ≥1 s 规则处理其中 108 个，抽出 324 帧（分割阶段跳过 1 张低质量帧）；Mask2Former + SAM2 生成 4,421 个对象，BiRefNet 后 1,204 个主体分 ≥0.5。5 段 VFR 素材先转换为 CFR H.264，其余重封装为 MP4，原件保留。
- **本次新整库代次**：`/data2/lvanzhe/matchcut_library/full_20261208/`，沿用原库 9,717 个 clip 的完成分块并加入 21 个手选 clip；共 5,417,237 个对象，PCA / subject / language 状态均 valid。`curated_clips.txt` 让这 21 段无条件通过语种过滤，仍受主体过滤。默认语种候选为 7,991 个 clip。21 段各抽一个主体 mask 做 exact 检索，均 rank 1、IoU 1（这是入库回归检查，不是泛化效果评估）。
- **导入产物**：`/data2/lvanzhe/matchcut_library/imports/drive_20261208/` 下保存 `source.zip`、原件 `raw/`、兼容视频 `videos/`、原文件名与内容哈希的 `manifest.json`、自动镜头 `annotations/`、独立批次库 `library/`、`validation.json` 及 `pipeline.log`。`video_union/`、`annotation_union/` 将原 CineDance 与新素材组合起来；不会在 CineDance 源目录写文件。
- **上线验收**：21 段逐一检索检查通过；经服务 HTTP 实测新、旧原视频范围请求均 206，完整素材包下载 200，ZIP CRC、视频字节及 PNG 尺寸验证通过；VPS 隧道配置检查确认新服务可达。服务命令的 Python 路径为绝对路径，维护时按模块名和配置路径识别进程，或读 `published.json`，不要再依赖仅匹配相对 `.venv/bin/python` 的旧 pgrep 表达式。
- **共享文件约束**：新库的 `parts/<clip_id>` 和 `keyframes/<clip_id>` 通过符号链接复用旧 `full/` 及本批 `library/` 的文件，**不能删除这些来源目录或本次 union 目录**。网页继续以 `full/local.toml` 为入口配置，已将它指向新库；之前的配置备份在导入目录的 `previous_live_config.toml`。服务 PID 和切换结果记录在 `published.json`，运行日志仍在 `full/app.log`。今后的维护须以入口配置里的实际 `library_root` 为准，不能假设仍是旧 `full/`。

根目录 `/data2/lvanzhe/matchcut_library/`（**不放在 /data0**，那里的空间留给下载任务）。`raw/annotations/` 放官方 JSON，所有库共用；每个检索库各有一个子目录，即 `configs/local.toml` 里的 `library_root`。开发集是 `dev500/`（从现有 clip 中按固定种子随机抽 500 个，名单在 `dev500/clips.txt`），早期全量库位于 `full/`，当前活跃代次见上。每个库目录的结构：

```
clips.txt                 本库包含的 video_id
shots.parquet             clip_id, shot_no, start_s, end_s, shot_type…, caption
keyframes/<clip_id>/<shot_no>_<k>.jpg   分析分辨率的关键帧（长边约 640）
objects.parquet           一行一个对象：object_id, clip_id, shot_no, k, t_s, bbox, centroid, area_frac, 主轴角, mask 的 RLE …
index/shape_fp.npy        形状指纹 (N_obj × D, float16)
index/clip_emb.npy        CLIP 向量 (N_obj × 512/768, float16)
processed_clips.txt       关键帧已抽完的 clip（data.py keyframes 写）
objects_processed.txt     对象已入库的 clip（library build 写），用于对象库增量入库
parts/<clip_id>/          每个 clip 的对象分块（library build 写，consolidate 合并成上面的整库文件）
bakeoff/、eval/           实验输出
```

磁盘预算：全量库稳态约 115 GB（关键帧 23 GB + parts 约 46 GB + index 约 46 GB），重新 consolidate 时峰值约 160 GB；预算上限 160 GB（2026-11-24 批准）。

## 4. 环境、资源与规则

### 4.1 机器

| | 本地（`/home/lazic/Desktop/cs180_final_project`） | 服务器（`ssh lvanzhe@172.18.33.12`，`/data0/lvanzhe/cinedance_matchcut_retriever`） |
|---|---|---|
| 用途 | 改代码，跑单元测试（合成数据）；查看服务器拉回来的帧、拼图等结果 | 改代码，跑真实数据：建库、实验、评估、Gradio |
| 硬件 | 无 GPU，16 核，30 GB 内存，磁盘仅剩约 39 GB | 8× A100 80GB（共享，大多被别人占满），256 线程，440 GB 内存 |
| 数据 | 可以放电影数据（帧、拼图、小样本等），前提是本地磁盘够用；重计算（建库、模型推理）仍在服务器上做 | 见第 3 节 |

- Python 环境：两边都用 `uv` 在仓库内建 **Python 3.11** 的 `.venv`，依赖写进 `pyproject.toml` 并锁版本（`uv.lock` 进 git）。服务器上 PyPI 可以直连。
- 模型权重：服务器连不上 huggingface.co，通过 `hf-mirror.com` 下载（`HF_ENDPOINT` 已在 `.bashrc` 里设置），缓存目录用 `/data2/lvanzhe/hf_cache`。
- 服务器连不上 github.com，git 的 fetch/push 和 Gradio share 都要走代理：`python3 scripts/proxy_run.py -- <命令>`。它会用 `~/clashctl` 订阅 2 里的一个节点，临时起一个只给这条命令用的 mihomo，命令结束就关掉。不要用其他用户的 mihomo 进程，也不要常驻开代理。（例外：访问界面用的 SSH 反向隧道经 `proxy_run.py` 常驻走代理，用户 2026-11-29 批准，见第 6.3 节"全量显著性"一条。）
  - 例：`python3 scripts/proxy_run.py -- git pull --ff-only`、`python3 scripts/proxy_run.py -- git push`
  - 服务器的 remote 是 SSH（`git@github.com:...`），服务器上的 `~/.ssh/id_ed25519` 已经能以 lazitech 身份认证，`proxy_run.py` 会把 ssh 也转进代理。
  - 服务器上的 `uv` 在 `~/.local/bin`；非交互 ssh 时先 `export PATH=$HOME/.local/bin:$PATH`。
- PyPI：`files.pythonhosted.org` 在两台机器上都很慢或连不上，`pyproject.toml` 已把默认 index 设为清华镜像，`uv.lock` 里记录的也是镜像地址，`uv sync` 直接用即可。

### 4.2 GPU

**每次占用 GPU 之前先问我**：说明用哪张卡（先看 `nvidia-smi`）、预计显存和时长。获批只对那一个任务有效。

### 4.3 磁盘

- `/data0` 只剩约 115 GB（使用率 99%），所以我们的输出一律放 `/data2/lvanzhe/`。
- 大任务开始前先估算输出大小。

## 5. Git 工作流

- 仓库：GitHub [`lazitech/cinedance_matchcut_retriever`](https://github.com/lazitech/cinedance_matchcut_retriever)，**公开仓库**，分支 `main`。本地目录和服务器目录都是这个仓库的工作副本，两边都可以改代码。
- **两边改代码前都先 `git pull`，改完、测完、提交后立刻 `git push`。** 不允许两边同时有未推送的修改。pull 出现冲突就停下来处理，不要用 force push。
- 由你自主提交和推送，不用逐次问我。一个可运行的步骤做完就提交，提交信息用英文、写清楚做了什么。
- **绝对不进 git**：电影帧、缩略图、mask、特征文件、annotation、任何数据集内容（门控数据加 NC-SA 许可证，而仓库是公开的），以及 HF token 和代理配置。`.gitignore` 里要排除 `.venv/`、`data*/`、`outputs/`、`*.npy`、`*.parquet`、`*.mp4`、`*.jpg`（`docs/figures/` 下的自制图除外）、`.playwright-mcp/`、`configs/local.toml`。
- 机器相关的路径（数据根目录、库根目录、缓存目录）写在 `configs/local.toml` 里，不进 git；仓库里提交一份 `configs/local.example.toml` 作模板。
- 文档放在 `docs/`（`proposal.md`、`retriever-dev-plan.md`、`instruction.md`），`CLAUDE.md` 放在仓库根目录。

## 6. 方法（当前方案，可以迭代）

### 6.1 建库

1. **镜头**：从 annotation 读出镜头，丢掉短于 1.0 秒的（阈值可调）。
2. **关键帧**：每个镜头在 20% / 50% / 80% 处各抽一帧（ffmpeg 精确 seek），缩放到长边约 640 px，作为分析分辨率。
3. **分割**：每帧跑 Mask2Former 全景分割和 SAM2 自动分割，合并去重（见第 2 节），得到每帧所有对象的 mask。只保留面积占画面 0.5%–60% 的对象，太碎的去掉；每帧最多保留 40 个（按面积从大到小）。
   - bake-off（dev500 的 1000 帧，A100）：Mask2Former 0.10 秒/帧、平均 5.2 个对象；SAM2 0.90 秒/帧、平均 12.4 个对象。合并后预计每帧约 15 个对象、约 1 秒/帧，全量（约 47 万帧）约 130 GPU·小时，需要分到多张卡上跑。
   - dev500 实测（2026-11-24，3 张共享 A100 各跑 1/3，每张 2.5–3.2 小时）：16,950 帧（约 1% 黑帧/纯色帧被跳过）、294,608 个对象（每帧 17.4 个）；约 9 GPU·小时，即约 1.9 秒/帧（GPU 被别人占用，比 bake-off 慢）。磁盘约 6 MB/clip：index 1.2 GB + parts 1.2 GB + 关键帧 0.6 GB。
   - 全量（`full/`，2026-11-24 开始）：18,423 个 clip、217,181 个可用镜头、651,543 张关键帧（CPU 抽帧 2.9 小时，23 GB）。dev500 的 500 个 clip 的 parts 硬链接复用（关键帧、镜头逐字节一致）。分割在 GPU 0、4 上跑：32 个 shard 由 `full/gpu_worker.sh` 按需领取，代码从独立 worktree `/data2/lvanzhe/mcr_build` 运行（不挡主仓库的部署）；每进程约 8 GB 显存。2026-11-27 完成：11,075,050 个对象，644,529 张关键帧有对象（每帧 17.2 个），215,950 个镜头有对象；index 43 GB、parts 44 GB、PCA 2.8 GB。
4. **对象特征**：
   - 几何：bbox、质心、面积占比、主轴角、偏心率（都按帧宽高归一化）。
   - 形状指纹：把 mask 平移到质心、按 √面积 归一化尺度，栅格化成固定大小（如 64×64），再编码成定长向量（候选：降采样的距离变换、或傅里叶/Zernike 描述子），L2 归一化。
   - 语义：用 mask 抠出对象（背景置灰）后算 CLIP 向量。
5. **增量**：关键帧阶段对照 `processed_clips.txt`、对象阶段对照 `objects_processed.txt` 只处理新 clip；对象阶段每个 clip 写一个 `parts/<clip_id>/`，再用 `consolidate` 重新合并出整库索引。

### 6.2 查询

**手选上传素材（2026-12-07 用户确认）**：本次 Drive ZIP 中的 21 个视频全部参与默认搜索，不受英语对白过滤限制。活跃库的 `curated_clips.txt` 保存显式纳入的 clip ID；不伪造英语标签，主体过滤照常生效。导入与合并约定见 `docs/curated-imports.md`。

1. 读入查询图，自动去掉黑边（自己实现，参考 `auto_matchcut` 的 `framing.detect_active_area`），缩放到分析分辨率。
2. 用 SAM2.1 在用户点击处出多个候选 mask，用户选一个。
3. 按第 6.1 节同样的方法算查询对象的几何、形状指纹和 CLIP 向量。

### 6.3 排序

- **软约束模式**：
  1. 用形状指纹的余弦相似度做向量化粗筛，取 top-N（如 2000）。
  2. 用闭式相似变换精排：质心对齐，缩放 = √面积比，偏心率都明显大于某阈值时再按主轴角旋转。在归一化形状空间里算 IoU，再减去 λ·变换代价。
- **medium / hard 模式**（原"硬约束模式"，2026-12-01 起分两档，范围见第 2 节）：
  1. 先按几何量预筛：质心距离 ≤ 平移上限，面积比在 [s_min², s_max²] 内；两者都明显细长时，主轴角差超过旋转上限 + 10° 的也排除。粗筛 N：medium 500、hard 1000。
  2. 再在允许的变换范围内搜索使 IoU − λ·变换代价最大的变换（λ = 0.1，代价的归一化参数和 soft 相同），**在画面坐标里算**。两张帧的画幅不一样时，把候选帧 cover-fit 到查询帧的画幅。λ = 0 时退化为原来的"范围内最佳 IoU"。
  3. 这是 Netflix 论文里"原地 IoU"的推广，见 Chen et al., *Match Cutting*, WACV 2023, [arXiv 2210.05766](https://arxiv.org/abs/2210.05766)。
- **exact 模式**：不做变换，cover-fit 后原地算 IoU（即 Netflix 的原地 IoU）。预筛：cover-fit 后面积比在 [1/2, 2] 内、质心距离 ≤ 画面宽度 10%；粗筛 N = 1000。
- **四档实测（2026-12-01，全量库，经域名，合成查询图，英语过滤开）**：四档都返回 60 条、60 个不同 clip、分数递减。IoU 中位数 / 变换代价中位数：soft 0.905 / 1.27，medium 0.887 / 0.41，hard 0.837 / 0.21，exact 0.657 / 0；服务器排序 `total_s` 分别约 2.5 / 4.3 / 6.0 / 2.0 s，网页端到端 7–11 s。自测默认跑 soft、medium（medium 就是原 hard 的范围，数字可与之前对比）；旧的自测输出目录不能续跑（记录里没有等级预设）。
- **语义项**：最终分 = 几何分 + w·cos(CLIP_q, CLIP_c)，w 由滑杆决定，默认为 0。
- **外观重排（2026-12-02，`appearance.py`）**：几何排序后，取前 `pool_keys = 150` 个 clip（每个最多 `rows_per_key = 3` 条）重新打分，最终分再加 `structure_weight·structure_sim + face_weight·face_term`。
  - 结构项：两帧 cover-fit 加匹配变换对齐后，在两个 mask 并集（膨胀）上算无符号 HOG（4×4 格 × 8 方向），余弦截到 [0, 1]。
  - 人脸项：OpenCV YuNet（`/data2/lvanzhe/hf_cache/opencv_zoo/face_detection_yunet_2023mar.onnx`，置信度 ≥ 0.6），只看落在主体 mask 内的最大人脸。朝向代理 yaw = clip((鼻尖 x − 两眼中点 x) / max(眼距, 0.25·脸宽) / 0.5, −1, 1)，正脸约 0，侧脸接近 ±1；`face_term = 1 − min(1, |Δyaw|/2)`；一方有脸一方没有时取 `face_missing_score = 0.5`；查询主体里没有脸时人脸项关掉。
  - 结果多了 `structure_sim`、`face_term`、`query_face_yaw`、`candidate_face_yaw` 字段；关键帧已被删的对象不参与检索（`Library.keyframe_present`）。
  - 标定（全量库，24 个英语 clip 里的真实人脸查询：12 个侧脸 |yaw| ≥ 0.5、12 个正脸；看其他 clip 的 top-20；yaw 一致 = |Δyaw| < 0.5）。脚本和结果在 `full/eval/appearance/`：

    | 等级 | 设置 | 有脸/20 | 朝向一致/20（侧脸查询） | 平均 IoU |
    |---|---|---|---|---|
    | exact | 纯形状 | 16.7 | 10.3（8.5） | 0.775 |
    | exact | 结构 0.3 | 16.7 | 10.6（8.6） | 0.773 |
    | exact | 人脸 0.3 | 19.8 | 18.0（17.1） | 0.754 |
    | exact | 两者 0.3 | 19.7 | 18.0（17.2） | 0.753 |
    | exact | 两者 0.6 | 20.0 | 19.4（18.9） | 0.738 |
    | soft | 纯形状 | 17.7 | 12.2（11.0） | 0.841 |
    | soft | 两者 0.3 | 19.9 | 19.1（18.8） | 0.838 |
    | soft | 两者 0.6 | 20.0 | 19.8（19.5） | 0.836 |

    收益几乎全来自人脸项；结构项对朝向帮助很小（对非人脸主体的姿态可能有用，没测）。打分和测量用的是同一个检测器，数字偏乐观。对比拼图（3 个侧脸查询）里，纯形状结果中的后脑勺、正脸被换成了同向侧脸；但侧脸程度不强（yaw −0.6）的查询仍主要返回正脸，YuNet 偶尔在背影上误检出脸。用户看过后定默认为结构 0、人脸 0.6（结构项基本没用，还多花约 1 s；人脸 0.6 的效果接近表中“两者 0.6”）。
  - 延迟：`appearance_s` 约 0.3 s（只有人脸项，即默认）到 1.5 s（含结构项），排序总耗时 2.3–3.8 s。
  - 部署：dd455b5 是手动部署到 `mcr_build` 的（当时服务器被 shard_fetch 占用，ship 的预检过不了，跳过了整合审查；卡片本身审过，测试两边都过了）。
- **结果合并**：同一个 clip 只保留最高分的那条（`dedupe = "clip"`；`"shot"` 为按镜头合并），然后按分数递减取 top-K（默认 60）。
- 粗筛用 numpy 或 torch 暴力矩阵乘法即可；对象数到了千万级、延迟不够时再考虑 FAISS。
- **全量库的粗筛（2026-11-27）**：`library pca` 建 128 维 PCA 投影（`index/shape_pca.json` 指向带 token 的数组文件，原子发布、建库加锁）。查询时先用 PCA 点积取 20×N 的短名单，再用原始指纹精确余弦重打分取 top-N（`coarse_method = auto|exact|pca`，auto 在 PCA 有效时用 PCA）。全量自测（gt mask，n=200）：PCA 与暴力精确的命中**逐条完全一致**，排序耗时中位数 soft 2.3 s / hard 3.8 s（暴力 9.2 s / 10.9 s）。Recall@1/10/50：soft 0.540/0.650/0.680，hard 0.535/0.635/0.705，明显低于 dev500（hard 0.765/0.910/0.960）。不是粗筛截断造成的：同一组 200 个查询把粗筛 N 加到 10000/2500，只升到 soft 0.520/0.645/0.700、hard 0.555/0.660/0.725，耗时却变成 4.3 s / 6.2 s，而且有些原本命中的查询反被新进来的相似对象挤掉。所以默认 N 保持 2000/500。主要原因是库大了 22 倍，形状相近、对齐后 IoU 比扰动后原对象更高的对象多了；这些对象做 match cut 可能同样可用，要靠第 9 阶段人工评估判断。
- **全量库的加载与延迟**：`--preload` 把指纹和 masks.bin 读进内存（约 41 GB、约 2 分钟）。服务器开了 THP madvise 且内存碎片严重，`Library.load` 会先 `prctl(PR_SET_THP_DISABLE)`，否则两个进程同时加载会卡在内核内存规整里。精排用常驻的 spawn 进程池并只传 RLE 字节（之前每次查询 fork 一个 40 GB 进程，要多花 5–6 s）。界面端到端（CPU，经 share 链接）：SAM 点选约 6 s，搜索约 6–8 s。
- **主体过滤（2026-11-27）**：人工评估候选池（20 个查询 × soft/hard top-10，379 个不同对象）里，59%（224/379）的命中 mask 内平均显著性 < 0.1，基本是门框、墙条、天花板、背景人群碎片；其余几乎都 > 0.7（人物、人头、灯、车）。分布两极，阈值 0.3–0.7 结果几乎一样。按类别名过滤不可行：75% 的命中来自 SAM2，没有类别。建筑类校园查询受害最重（tower_sunset、kiosk 的 soft/hard 几乎全是非主体）。BiRefNet 在 CPU 上 12.8 s/帧，全量必须用 GPU。已知局限：没有明显主体的远景整帧可能都被过滤；主体的部件（如人头）会保留。
  - dev500 实测（2026-11-28，GPU 7 共享，batch 4，约 9 GB 显存）：16,950 帧约 45 分钟（约 6 帧/秒）；294,608 个对象中 26%（76,635）主体分 ≥ 0.5；显著性图共 21 MB。20 个人工评估查询在 dev500 上：不过滤时 top-10 里主体对象 soft 平均 4.4/10、hard 4.1/10（sproul、kiosk 为 0），过滤后全部 10/10，hard 模式每个查询仍能返回 10 条。塔类查询从门框、墙条变成站立的人、领带等竖长主体；Doe 从天花板、墙面变成后视镜、招牌、报纸等横长主体。自测（gt mask，n=200，只从主体对象中抽查询）：Recall@1/10/50 soft 0.915/0.975/0.975，hard 0.945/0.980/0.985，排序耗时中位数 soft 1.5 s / hard 2.1 s。和之前（从全部对象抽查询，hard 0.765/0.910/0.960）不是同一组查询，不能直接比，但说明候选池缩到 26% 后干扰少了很多。
  - 全量显著性（2026-11-29，GPU 0–3，`library saliency --shard i/4 --batch-size 4`，每进程约 9 GB 显存，合计约 34 帧/秒，约 5.5 小时，无错误；dev500 的 500 个 clip 硬链接复用）：11,075,050 个对象中 26.7%（2,961,787）主体分 ≥ 0.5；显著性图 786 MB，`index/subject.npy` 22 MB，`subject-index` 约 5 分钟。20 个查询在全量库上：不过滤时 top-10 主体对象 soft 平均 4.0/10、hard 4.5/10，过滤后全部 10/10；排序耗时中位数 soft 2.2 s（不过滤 2.4 s）、hard 4.0 s（不过滤 4.0 s）。界面已用新代码重启（第一次搜索冷启动约 34 s，之后 soft/hard 各约 4 s）。2026-11-29 Gradio 公共隧道 gradio-live.com 的服务器证书过期（2026-11-28 09:01 UTC），新的 share 链接建不起来。改为用自己的域名（2026-11-29 起）：**https://retriever.anzhelyu.com**，用户名 `cs180`，密码不进仓库（问用户）。链路：服务器上的 `/data2/lvanzhe/retriever_tunnel/tunnel.sh`（`setsid nohup` 常驻，断线 10 秒后自动重连，日志 `tunnel.log`、PID `tunnel.pid`；停止用 `kill -- -$(cat tunnel.pid)`，会连同 ssh 和 mihomo 一起停）用专用密钥 `~/.ssh/retriever_tunnel_ed25519` 开 SSH 反向隧道，把界面 127.0.0.1:7860 映射到 VPS（`ssh oracle-arm`）的 127.0.0.1:17860；VPS 上的 Caddy 负责 HTTPS（Let's Encrypt）和 basic auth，站点块在 `/etc/caddy/Caddyfile` 末尾，改之前的备份是 `Caddyfile.bak-before-retriever-*`。VPS 的 `authorized_keys` 里这把密钥限制为只能监听 127.0.0.1:17860。这条隧道**经 `proxy_run.py` 走代理**（2026-11-29 用户批准的常驻代理例外）：直连 VPS 的跨境链路丢包严重，实测只有约 14 KB/s，走代理节点后隧道约 2.3 MB/s；连接 2 分钟内断开就换下一个节点（profile 2 共 34 个）。本机（用户这台电脑）到 VPS 实测约 4 Mbps，原始 clip 码率中位数 3.8 Mbps、p90 7.4 Mbps，所以高码率 clip 在线播放仍可能卡。服务器重启后要手动重新起隧道和界面。界面现在不加 `--share`、不经 `proxy_run` 启动，因此**必须设 `HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1`**（模型都已缓存），否则启动时会卡在连 huggingface.co 的重试上；启动命令（在 `/data2/lvanzhe/mcr_build`）：`HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONPATH=$PWD/src CUDA_VISIBLE_DEVICES= setsid nohup .venv/bin/python -m matchcut_retriever.app --config /data2/lvanzhe/matchcut_library/full/local.toml --device cpu --port 7860 --preload > /data2/lvanzhe/matchcut_library/full/app.log 2>&1 &`，约 1.5 分钟就绪。Gradio 的临时目录自动放在 `full/cache/gradio`：上传的查询图保留 24 小时（2026-12-03 起；原来 4 小时，页面开久了再点选会因图片已被清掉而失败），复制的原始 clip 超过 4 小时由 `prune_cached_videos` 删掉；图片失效时界面提示重新上传。界面重启也会让已打开页面里的上传图片失效。经域名实测：长时间空闲后的前一两次搜索要 35–110 s（预热），之后 soft 约 4 s、hard 约 8 s。
- **语种过滤（2026-12-01）**：`python -m matchcut_retriever.language --config <library>/local.toml`（需要 `lang` extra，纯 CPU；全量 18,423 个 clip 约 1.5 分钟）为每个 clip 打标签，写 `clip_language.csv`。增量入库后要重跑一遍，否则 `Library.load` 判定为 `stale`、不过滤并在界面报警。规则：transcript 各段去空白后拼起来，字母数为 0 → `no_speech`；否则用 lingua 判语种，字母数 < 20 时为 `short`，且含谚文 / 假名 / 汉字的直接按文字定 ko / ja / zh（lingua 对短文本不可靠）。全量结果：en 7,970（7,860 speech + 110 short），ko 3,587，zh 2,459，ja 1,221，es 306，no_speech 1,732；通过默认配置的是 7,970 个 clip（43%），仅其中 7,860 个 speech clip 就有约 484 万个对象、约 130 万个主体对象。dev500 通过 215/500。过滤和主体过滤在同一处（粗筛之前）做交集，两种模式、两种粗筛方式都生效。经域名实测（合成查询图）：soft / hard 20 条结果全部 `lang=en`，`total_s` 约 3.9 / 3.7 s，端到端约 8 s；取消勾选后 20 条里英语只有 8 条（其余为 ko、ja、zh、es、ru 和无对白）。
- **全量库裁剪（2026-12-03，部分完成）**：删掉非英语 clip 后，`full/` 的 `clips.txt`、`processed_clips.txt`、`objects_processed.txt`（18,423 → 9,717）、`shots.parquet`（230,514 → 116,541 行）、`keyframes.parquet`（651,543 → 330,852 行）已裁剪，`parts/` 和 `keyframes/` 下这些 clip 的目录已删（裁剪前的小文件备份在 `full/prune_backup_20261203_082503/`）。**整库索引（`objects.parquet`、`index/*`、PCA、subject）按用户要求暂未重建**，仍含已删 clip 的对象：开着英语过滤时查不到它们；取消勾选时它们可能出现在结果里，但关键帧和视频已不存在。要彻底裁掉就跑 `library consolidate` + `library pca`（会重建 subject 索引），预计 /data2 再省约 25 GB。

### 6.4 输出与界面

- **命令行**：`query --image IMG --x X --y Y --mode hard|soft --semantic W --k K`。输出：
  - 结果网格图：查询图、候选关键帧、对象轮廓叠加、对齐后的叠加图、分数
  - `results.json`：完整的分数分解和变换参数
- **Gradio**：
  - 上传图片、点选主体、在候选 mask 之间切换
  - 切换模式、调硬约束参数、调语义滑杆
  - 结果网格；点开某条结果播放**完整的原始 clip**（不重新编码，2026-11-29 用户决定，原来只播命中镜头），文件名为 `<clip_id>_frame<N>.mp4`，N 是命中关键帧在 clip 里的帧号（从 0 开始，取自 `keyframes.parquet` 的 `frame_idx`），界面上同时显示帧号、秒数和镜头起止时间
  - 一键下载素材包（2026-12-02 用户要求，取代 2026-12-01 的两个 mask 下载按钮）：选中结果后，视频先显示，链式的 `make_bundle` 再写 `matchcut_<clip_id>_frame<N>.zip`，内容：原始 clip（ZIP_STORED，不重新编码）；对象 mask（库里 640 宽的 mask 双线性放大到原始视频分辨率后取 0.5 阈值，`<clip_id>_frame<N>_mask.png`）；上传原图 `query_image.png` 和查询主体 mask（PNG 0/255，上传原图分辨率，裁掉的黑边处为 0，`query_mask_<W>x<H>.png`，取**搜索时**的候选 mask）；`match.json`（帧号、时间、分数、搜索参数，以及把原视频像素映射到上传原图像素的 2×3 仿射 `video_to_query_affine` = 原图←分析分辨率 · cover-fit 加匹配变换 · 关键帧←视频）。包写在 Gradio 缓存里的 `matchcut_bundles/<uuid>/`（避免 Gradio 再复制一份），同一页面选下一条结果时删掉上一个包，超过 4 小时自动删
  - 用 `share=True` 开公开链接（走代理）

### 6.5 评估

- **自动自测**：从库里随机抽对象，对它的关键帧做轻微扰动（平移、缩放、色彩、JPEG 压缩），在 mask 内部取一个点模拟点击，走完整的查询流程，统计原镜头在结果里的 Recall@1/10/50。硬约束和软约束分别统计。
- **人工标注**（2026-11-27 暂停；工具 `human_eval` 已完成，可随时恢复）：15–20 个查询 × top-10。我做一个标注页（Gradio 或 HTML），你标"能否做成 match cut"。计算 P@10 和"top-10 至少有 1 个可用"的比例；对比硬约束和软约束模式。
- **消融**：
  - 有无变换代价项
  - 不同的形状指纹
  - 不同的分割模型
  - 语义 w 的影响

## 7. 开发阶段（按顺序；每个阶段做完把结果给我看，再进下一个）

| 阶段 | 内容 | 验收 |
|---|---|---|
| 0 仓库与环境 | 文档移进 `docs/`；加 `.gitignore`、`pyproject.toml`、`configs/local.example.toml`；服务器上的空仓库换成 GitHub 的 clone；跑通代理下的 push；两边建 `.venv` | 两边都能 pull、push；本地 `pytest` 能跑 |
| 1 数据核对 | 下载 annotation；抽约 30 个 clip，把官方镜头边界和 ffmpeg / TransNetV2 检出的切点对比，并人工看边界前后 ±2 帧；核对分辨率和时间轴 | 一份边界准确率报告。如果不准，给出替代方案让我选 |
| 2 抽帧 | 500 个 clip 的镜头和关键帧 | 镜头数、耗时、磁盘占用 |
| 3 分割 bake-off | 约 1000 帧上对比 Mask2Former 全景分割和 SAM2 自动分割（**用 GPU 前先问**） | 对比拼图、每帧对象数、速度，交给我选 |
| 4 特征与索引 | 500 个 clip 的对象特征和索引 | 抽查形状指纹的近邻是否合理 |
| 5 查询与排序 | 命令行加两种模式加语义项 | 几个真实查询的结果网格；单元测试覆盖变换范围和合并逻辑 |
| 6 自动自测 | Recall@K 脚本 | 一张数字表 |
| 7 Gradio | 界面加 share 链接 | 我能在浏览器里完成一次查询 |
| 8 全量与增量 | 全量建库，之后增量入库 | 全量统计；一次查询的延迟 |
| 9 人工评估 | 标注页、P@10、消融表 | 评估报告 |

## 8. 明确不做

- 和 `auto_matchcut` 对接、导出 PairConfig、渲染转场
- 构图/布局通道、运动/光流通道
- 库内镜头去重
- 本地重计算：建库、模型推理只在服务器上做（本地只用来看结果、做轻量调试）

## 8.5 后续可尝试（第一版不做）

- **DINOv2 剪影向量**：把对象 mask 画成黑白剪影交给 DINOv2 取向量，作为手工形状指纹之外的第二种粗筛描述子，用自动自测的召回率和人工查看对比。不直接用 RGB 的 DINOv2 向量，因为它按类别组织（钟 → 月亮会离得很远），而且对位置、大小不敏感。
- ~~BiRefNet 显著性加分~~：已改为第 2 节的主体硬过滤。
- **圆形专用匹配**：参考 `auto_matchcut` 的 `detect_circle`，圆心对圆心、按半径缩放；只在评估发现圆形物体对不准时再做。

## 9. 沟通约定

- 和我说中文；代码、注释、提交信息用英文。
- 每个阶段结束时汇报：做了什么、结果（附图或数字）、遇到的问题、下一步建议。负面结果照实说。
- 碰到不在第 2 节决策范围内、又会影响结果的取舍：给出推荐方案，并说明理由。
