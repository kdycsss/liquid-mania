# Liquid-Mania: Hybrid Liquid Neural Network osu!mania Beatmap Generator

基于 **混合液态神经网络（Hybrid Liquid Neural Network, LNN）** 的端到端 **osu!mania** 谱面生成器。集成 LFM2 线性声学编码 + 宏观双向 `BiCfC`、**V2 连续时间 `LiquidHawkesTimeHead` 神经霍克斯时间点过程**、双时间尺度 `Event-CfC`、段落结构与 4-Stem 踩音一致性建模、Protocol v1.1 全可选条件控制、硬状态机 0 坏谱约束，以及本地 **Web Studio** 与 **Colab 一键推理笔记本**。

---

## V1 → V2 → V3 架构演进

- **V3（Grid-Anchored 48-tick Metrical LNN + Sunny Rebirth 物理驱动：`configs/model_4k_stems_v3.yaml` + `configs/train_colab_ultra_v3.yaml`）**：
  - **第一性原理物理引擎**：内置纯 Python/NumPy 矢量化 **Sunny Star Rating Rebirth** 五轴（`J / X / P / A / R` + `S / T / D`）+ **Interlude 双半衰期疲劳**（`1.575s Burst / 60s Stamina`）与 `±750ms Variety`，与 MMA JS 参考误差 `MAE = 0.000006*`（`~20ms/谱`）。
  - **数据纯净、跨包倍速去重与双段位标尺**：4 层联合 **Vibro 100% 清除**（Etterna MinaCalc 0.72.3 WASM + MMA Longjack + 豁免词元数据 + 物理防线）+ **倍速/镜像无关精确键位指纹 (`pattern_fp`)** 跨包去重（含跨合集包单倍速拷贝与 0.0% 零泄漏 `train/val` 切分）；分离独立 **RC 段位（2–Theta-）** 与原生 1.0× **LN 段位（1–16.5，主力聚焦 `LN 10–13` 占 HB 38%、LN 35%，收紧 `14.5–16.5` 至 4%–5%）**，统一 `RC 45% : HB 45% : LN 10%` 倒 U 重采样（`≤ 3.5×` 上限）及零重跑 Demucs 的 `v3_sidecar.pt` + 增量补包 `pack_v3_supplement_*.tar`。
  - **48-tick 网格锚定液态时间头与因果四指生理状态**：58 类 **`LiquidMetricalTimeHead`**（56 细分槽 + `BREAK_JUMP` + `EOS`，支持槽位级硬掩码无损保留 `1/6` 与 `1/12` 细分）取代无界 Hawkes 积分；`AcousticEnricher (+12D)` + 12 通道多谐波节拍相位 + `74D` 动态 3D 条件（含 `[70:74]` 4 轨采音重心控制 `Drums/Bass/Vocals/Other`、原子条件组独立 Dropout 与零污染实证先验）+ `Anticipatory cond(t+2b/4b)` 前瞻 + 因果四指生理追踪器 + 时间门控动作感知 `CausalMotifAttention (≥3.5s)`。
  - **三阶段 Ultra 训练、反作弊 GRPO 与 3 步人类谱师工作台**：首推 **Colab Ultra RTX PRO 6000 (96GB GDDR7, `batch_size=32`, ~10 CU/h)**（兼容 H100 / A100-80G），全曲 360s/7500 事件无截断，`Tuning A (S-23M / M_BAL-29M / M-36M)` → Stage 1 (35ep) → Stage 2 Core+Clean (13ep) → **Stage 3 Critic-Free GRPO (6ep)**；Web Studio 升级为 **3 步人类谱师工作台**：Step 1 红线/节拍器预审与自动段落切分 → Step 2 分层意图（单选主难度标尺、4 轨采音、相对 Sunny 五轴、硬禁忌约束、3D 段落编排与实时防冲突校验）→ Step 3 **Dual 双引导（Quality Autoguidance + Style CFG）**、全维度 Best-of-N 重排、BPM/连发自适应防子弹、`smart_multi` 恒速多 BPM 补偿、一键**「清除模型产出的 SV 效果」**及 **Minimap 框选因果区间局部重绘（Section Inpainting）**。
- **V2（M 档连续时间架构：`configs/model_4k_stems_v2.yaml`, `30.15M` 参数）**：`LiquidHawkesTimeHead` 连续时间点过程 + `BiCfC` + 4-Stem 一致性。
- **V1（离散两阶段：`configs/model_4k_stems.yaml`, `11.85M` 参数）**：Stage A 100Hz Onset 切点 → Stage B Event-CfC 列自回归。

---

## 核心架构 (`Hybrid Liquid-ManiaNet v2`)

```mermaid
flowchart TD
    A["100Hz 声学特征 (192维含Demucs四音轨 / 128维混合) + timing_in (Beat/Downbeat)"] --> B["Encoder Stem + 6层双向门控短卷积 LFM2-LIV"]
    C["57维 v1.1 条件向量 (7组可留空条件 + Keycount)"] -->|"Zero-Init FiLM"| B
    B --> D["16x 降采样 -> 宏观 BiCfC -> 4层稀疏 RoPE-GQA -> 门控融合"]
    D --> E["段落能量/边界头 + Beat/Downbeat 亚帧细化 + 局部难度/SV 辅助头"]
    D -->|"物理+拍子连续前瞻 & 段落上下文"| G["连续时间 Decoder: CfC_0 (dt_sec) -> 2×CausalEventGQA -> CfC_1 (dt_beats)"]
    G --> H["4头 CausalMotifAttention + 4-Stem Focus 头 + 列分解 AR 头 + 硬状态机 Mask"]
    G --> T["LiquidHawkesTimeHead (连续强度积分 NLL / 向量化 CDF 逆变换采样 + CFG)"]
    T -->|"连续事件流 t_1..t_N (亚毫秒自由时值 / 容差红线吸附)"| G
    H --> I["100% 合法 .osu v14 / .osz 谱面 (Tap / LN / 多红线 / SV)"]
```

### 模型预设配置

| 配置 | 架构版本 | 输入特征 | `D_model` / `D_cfc` | 编码器 & 解码器主干 | 总参数量 |
| :--- | :---: | :---: | :---: | :--- | :---: |
| [`configs/model_4k_stems_v3.yaml`](configs/model_4k_stems_v3.yaml) | **V3 (M_BAL / M)** | `192` + `12D` 增强 | `384` / `384` | `4 Conv + BeatBiCfC + 4/6 GQA` / `2 CfC + 4 CausalGQA + 58-cls Metrical` | **`29.4M / 36.1M`** |
| [`configs/model_4k_stems_v2.yaml`](configs/model_4k_stems_v2.yaml) | **V2 (M 档)** | `192`（混合 + 4-Stem） | `384` / `384` | `6 Conv + BiCfC + 4 GQA` / `2 CfC + 2 CausalGQA + Hawkes` | **`30,152,162`** |
| [`configs/model_4k_stems.yaml`](configs/model_4k_stems.yaml) | V1 | `192`（混合 + 4-Stem） | `288` / `288` | `6 Conv + 2 GQA` / `2 CfC + 1 CausalGQA + 4H Motif` | **`11,850,394`** |
| [`configs/model_4k_base.yaml`](configs/model_4k_base.yaml) | V1 | `128`（混合音频） | `288` / `288` | `6 Conv + 2 GQA` / `2 CfC + 1 CausalGQA + 4H Motif` | **`11,831,962`** |
| [`configs/model_7k_base.yaml`](configs/model_7k_base.yaml) | V1 (7K) | `128`（混合音频） | `384` / `352` | `6 Conv + 2 GQA` / `2 CfC + 1 CausalGQA + 4H Motif` | **`19,548,490`** |

---

## 特征工程、条件控制与自动 Timing (Protocol v1.1)

### 1. 100Hz 声学特征与可选 4-Stem 分音轨
所有音频统一重采样至 `24000 Hz`、`hop_length=240`（`10.0 ms / frame`），支持无损 `fp16` 与逐通道 `int8` 量化存储：
- **基础混合特征（`128` 维）**：`80` 维 Log-Mel 频谱（`20 Hz – 11 kHz`） + `24` 维 12-TET 半音谐波带 + `24` 维正向一阶瞬态通量。
- **4-Stem 分音轨特征（`+64` 维 → 共 `192` 维）**：通过 Demucs `htdemucs` 分离 `drums`、`bass`、`vocals`、`other` 四个音轨，每轨提取 `8` 维 Log-Mel + `8` 维正向瞬态通量；V2 无需重洗分片即可在 `Dataset` 中在线派生分段能量、边界和每步主乐器分布。

### 2. 57 维全可选条件向量与 MMA 段位对齐
条件向量拆分为 **7 个独立条件组**，每组末尾带有 `has_*` 存在标志位；训练期启用 `Condition Dropout (p=0.2)`，支持推理时任意留空 `auto` 或配合 CFG (`cfg_scale`) 放大控制力：

| 维度区间 | 条件组 | 含义与对齐来源 |
| :--- | :--- | :--- |
| `[0:2]` | `sr` | 目标星级（`star_rating / 10.0`）+ `has_sr` |
| `[2:5]` | `dan` | 连续段位（`dan_numeric / 20.0`，与 MMA `Intro=0 / Reform 1~10 / Alpha=11 .. Theta=18 .. Kappa=20` 及 `low/mid/high` 对齐）+ `has_dan` |
| `[5:11]` | `ln` | `ln_ratio`、4 维模式独热（`RC` / `HB` / `Mix` / `LN`）+ `has_ln` |
| `[11:46]` | `pattern` | 与 `osumania_map_analyser` 1:1 对齐的 6 大类 + 28 细分键型分布 + `has_pattern` |
| `[46:50]` | `sv` | 变速强度 3 分类（`none` / `subtle` / `dynamic`）+ `has_sv` |
| `[50:53]` | `density` | 平均每秒物量（`nps / 30.0`）、多押密集度 `chord_density` + `has_density` |
| `[53:57]` | `trait` | 特殊风格标记（`tournament`、`ln_practice`、`vibro_or_sv`）+ `has_trait` |

### 3. 自动 Timing 与亚帧节拍细化
推理支持 `--timing-mode {auto, beat_this, native, manual}`：
- `auto`（默认）：当未手动指定 `--bpm` 时，优先调用 **`Beat This!`**（`beat_this.inference.File2Beats`）推导动态红线与拍号 `meter`，在 V2 中还会通过 `timing_in` 直接注入编码器上下文；若 `beat_this` 不可用，无缝回退至带有 3 点抛物线亚帧细化的原生 **`beat_logits` / `downbeat_logits`**。
- 输出时间戳可配合层次分拍网格容差吸附（默认 `snap_divisor=24`：`1/4` 优先 + `1/3` + `1/8`），或设 `0` 保留纯连续时间输出。

---

## 训练目标、增强与高效调度 (`configs/train_colab_l4_v2.yaml`)

| 监督信号 | 损失函数 | V2 默认权重 | 说明 |
| :--- | :--- | :---: | :--- |
| `tpp` | `LiquidHawkesTimeHead` 连续 NLL（分层 MC / Gauss-Legendre 积分） | `1.0` | 直接优化连续事件时间分布（总 loss 可自然为负） |
| `lane` | 合法性掩码标签平滑 CE (`ls=0.04`) | `1.0` | 状态机掩码后交叉熵（`EMPTY=0.90, TAP=1.0, LN_HEAD=1.05, LN_TAIL=1.05`） |
| `onset` / `onset_count` | Soft Binary Focal ($\gamma=2.0, \alpha=0.55$, $\sigma=0.6$) / 2s 滑窗 | `1.0` / `0.2` | 锐化声学踩点与中尺度密度辅助监督 |
| `density` / `sv` / `local_diff` | Masked Smooth L1 | `0.4` / `0.2` / `0.5` | 100Hz 押数、对数 SV 与 MMA 局部难度曲线 |
| `beat` / `downbeat` | 仅在 `timing_in` 丢弃样本 (`p=0.30`) 上计算 Focal Loss | `0.5` / `0.5` | 强制内部节拍感知不退化 |
| `section_energy` / `section_boundary` | Smooth L1 / Soft Focal Loss | `0.6` / `0.5` | 在线派生的宏观段落能量与分段边界 |
| `stem_focus` / `stem_consistency` | KL 散度 / 边界门控对称 KL | `0.4` / `0.3` | 引导段落内 4-Stem 踩音一致性，段界处放行切换 |

---

## 快速开始：Web Studio、Colab 推理与 CLI

### 1. 环境安装与单元测试
支持 **Python `>= 3.10`**（本地推荐 `uv` + Python `3.12`，兼容 Colab Python `3.13`）：

```bash
uv venv --python 3.12
# Windows PowerShell: .venv\Scripts\activate
# Linux / macOS:     source .venv/bin/activate
uv pip install -e ".[dev]"
pytest -v
```

### 2. 本地 Web Studio 可视化制谱台（推荐）
提供 FastAPI + HiDPI 4K 实时下落预览前端，支持同时挂载多个权重目录（自动区分 `V2` / `V1` 权重及 MMA 段位名输入）、同曲 Demucs/BeatThis 缓存复用、会话内多轮对比、可选 MMA 独立评测与 `.osz` 一键下载：

```bash
liquid-mania-web \
  --checkpoint-dir path/to/checkpoints_v2 \
  --checkpoint-dir path/to/checkpoints \
  --output-dir path/to/outputs \
  --host 127.0.0.1 --port 7860
```
打开 `http://127.0.0.1:7860` 即可使用（若无内置环境可直接运行 `python scripts/run_web_ui.py`）。

### 3. Google Colab 一键推理 & Ultra v3 训练笔记本
- **Ultra v3 训练（推荐）**：使用 [`notebooks/train_colab_ultra_v3.ipynb`](notebooks/train_colab_ultra_v3.ipynb)（面向 RTX PRO 6000 96GB / H100 / A100-80G，零重跑 Demucs 复用已有分片 + `v3_sidecar.pt`，完整包含 `Tuning A` → `Stage 1 (35ep)` → `Stage 2 Core (13ep)` → `Stage 3 Critic-Free GRPO (6ep)` → `Tuning B` → `Gate 3`）。
- **云端推理**：直接使用 [`notebooks/inference_colab.ipynb`](notebooks/inference_colab.ipynb)（自动扫描 `checkpoints_v3`/`checkpoints_v2`/`checkpoints`，支持双段位 `RC_DAN`/`LN_DAN`、`STRIP_MODEL_SV`、`smart_multi`、`Quality Autoguidance`、`Best-of-N Sunny 重排` 与 Sunny $D(s)$ 呼吸曲线可视化）。
- **旧版 L4 训练**：[`notebooks/pipeline_colab_l4.ipynb`](notebooks/pipeline_colab_l4.ipynb)（兼容 V2/V1）。

### 4. CLI 命令行推理

```bash
# V2 自动/段位控制生成 .osu（支持段位名如 "Delta" / "Delta high" 与 CFG 引导）
liquid-mania-gen \
  --audio path/to/song.mp3 \
  --checkpoint checkpoints_v2/best.pt \
  --output generated_4k.osu \
  --keycount 4 \
  --star-rating 6.0 \
  --dan "Delta" \
  --patterns Jumpstream=0.6 Chordjacks=0.4 \
  --cfg-scale 1.5 \
  --time-temperature 0.5 \
  --temperature 0.9 \
  --snap-divisor 24
```

<details>
<summary>常用推理参数速查（除 --audio 与 --keycount 外均可省略）</summary>

| 参数 | 说明 | 默认值 |
| :--- | :--- | :--- |
| `--star-rating` | 目标星级 | `None`（自动） |
| `--dan` / `--dan-track {rc,ln}` | 段位（数字 `0~20` 或 `Reform 5` / `Delta` / `Delta high` / `δ`）与轨道 | `None`（自动） |
| `--ln-ratio` / `--mode {rc,hb,mix,ln}` | 长条比例 `[0,1]` 与模式标签 | `None`（自动） |
| `--patterns` | 6 大类或 28 细分键型及权重（如 `Jumpstream=0.7`） | `None`（自动） |
| `--sv-mode {none,subtle,dynamic}` | 绿线变速强度 | `None`（自动） |
| `--nps` / `--chord-density` | 目标每秒物量与多押率 | `None`（自动） |
| `--trait {tournament,ln_practice,vibro_or_sv}` | 特殊风格标签（可多选） | `None`（自动） |
| `--timing-mode {auto,beat_this,native,manual}` | 红线估计策略（指定 `--bpm` 时自动切换 `manual`） | `auto` |
| `--bpm` / `--offset-ms` / `--snap-divisor` | 手动 BPM、首拍偏移与节拍细分吸附（`0` 保留连续时间戳） | `None` / `0.0` / `24` |
| `--cfg-scale` / `--time-temperature` | V2 CFG 引导强度（`1.0` 关闭）与 Hawkes 时距温度（`0` 确定性中位） | `1.5` / `0.5` |
| `--temperature` / `--onset-threshold` | 键位采样温度与 V1 Stage A 踩点阈值 | `0.9` / `0.35` |

</details>

---

## 项目结构

```text
liquid-mania/
├── configs/
│   ├── model_4k_stems_v2.yaml           # V2 M档 192维 4-Stem 连续时间配置 (~30.15M 参数)
│   ├── train_colab_l4_v2.yaml           # V2 bf16 / EMA / 13项损失权重 & 类别校准配置
│   ├── model_4k_stems.yaml              # V1 192维 4-Stem 配置 (~11.85M 参数)
│   ├── model_4k_base.yaml               # V1 128维混合音频 4K 配置 (~11.83M 参数)
│   ├── model_7k_base.yaml               # V1 7K 扩展配置 (~19.55M 参数)
│   └── train_colab_l4.yaml              # V1 训练配置
├── docs/
│   ├── PROTOCOL.md                      # Protocol v1.1 张量格式、状态机与 .osu 规范
│   └── ARCHITECTURE.md                  # Hybrid Liquid-ManiaNet 数学设计与模块维度流
├── notebooks/
│   ├── pipeline_colab_l4.ipynb          # 一键串行 Colab L4（预处理 → v2/v1 训练 → 自动释放）
│   ├── inference_colab.ipynb            # Colab 一键推理 / 制谱（表单 + 可视化 + Web Studio）
│   ├── preprocess_stems_colab_l4.ipynb  # 仅 Stage 1 断点分轨提特征
│   └── train_colab_l4.ipynb             # 仅 Stage 2 训练
├── scripts/
│   ├── run_web_ui.py                    # Web Studio 启动入口
│   ├── clean_lazer_4k.py                # 本地直接清洗建分片脚本
│   ├── pack_for_colab.py                # 本地筛选、MMA打标并打 core-first .tar 上传包
│   ├── upload_packs_drive.py            # 多线程可断点续传 .tar 上传工具
│   └── build_shards_colab.py            # 从 .tar 包断点生成 4-Stem/int8 分片
├── tools/
│   ├── lazer_index/                     # .NET 8 只读 osu!lazer client.realm 索引器
│   └── mma_bridge/                      # Node.js 多线程 LeoBlackMT/osumania_map_analyser 桥接
├── src/liquid_mania/
│   ├── config.py                        # YAML 与 Dataclass 配置加载
│   ├── protocol/                        # .osu 解析、状态机、v1.1 条件、音频/Stem、亚帧 Timing
│   ├── data/                            # int8/fp16 分片读写、在线分段/Stem目标、分桶增强 DataLoader
│   ├── model/                           # FiLM、LFM2+BiCfC 编码器、段落/Onset 头、CfC+GQA+Hawkes 解码器
│   ├── training/                        # V1/V2 联合损失与 bf16/EMA 训练器
│   └── inference/                       # Timing 解析、CLI (`generate.py`)、推理引擎 (`service.py`) 与 Web Studio (`web_app.py`, `static/index.html`)
└── tests/                               # 协议、状态机、V1/V2 前反向、Hawkes 连续采样、Web 推理等 52+ 单测
```

## 参考、集成与借鉴

### 直接集成与桥接项目
- [mlech26l/ncps](https://github.com/mlech26l/ncps) — Closed-form Continuous-time Neural Networks (`CfC`)
- [LeoBlackMT/osumania_map_analyser](https://github.com/LeoBlackMT/osumania_map_analyser) — 4K 段位估计（Mixed 算法）、6+28 细分键型分布与 1Hz 难度图谱
- [facebookresearch/demucs](https://github.com/facebookresearch/demucs) — `htdemucs` 4 音轨音频分离
- [CPJKU/beat_this](https://github.com/CPJKU/beat_this) — 高精度音乐节拍与重拍跟踪（自动动态红线生成）

### 架构与训练设计借鉴
- **Liquid AI `LFM2`** — 双向门控短卷积 + 稀疏 RoPE-GQA 的混合线性序列编码主干设计
- [OliBomby/Mapperatorinator](https://github.com/OliBomby/Mapperatorinator) & [gyataro/osuT5](https://github.com/gyataro/osuT5) — Classifier-Free Guidance (CFG)、独立 Timing 预测/吸附联动、可留空条件 Dropout 与速率拉伸增强思路
- [Keytoyze/Mug-Diffusion](https://github.com/Keytoyze/Mug-Diffusion) & [OliBomby/osu-diffusion](https://github.com/OliBomby/osu-diffusion) — Mania 连续时间/多轨表征与窗口密度对齐参考
- [chrisdonahue/ddc](https://github.com/chrisdonahue/ddc) — 两阶段 Onset 检测与排键解耦，以及高斯软核 Onset 监督范式
- [ppy/osu](https://github.com/ppy/osu) — `.osu v14` 谱面标准及 `osu!lazer` `client.realm` 只读数据模型规范
