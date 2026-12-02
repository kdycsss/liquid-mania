# Liquid-Mania v3: Grid-Anchored Hybrid Liquid Neural Network osu!mania Beatmap Generator

基于 **混合液态神经网络（Hybrid Liquid Neural Network, LNN）** 与第一性原理 **Sunny Star Rating Rebirth** 物理引擎的端到端 **osu!mania 4K** 谱面生成器。

Liquid-Mania v3 全面升级为 **48-tick 网格锚定液态时间头（`LiquidMetricalTimeHead`）**、**74 维动态 3D 条件协议（含双段位 RC + 原速 LN 1–16.5 与 4 轨采音重心控制 `[70:74]`）**、**因果四指生理追踪器**、**零泄漏 9,231 谱纯净训练语料**、**三阶段 Colab Ultra 预训练 + 反作弊 Critic-Free GRPO**，并配备面向人类谱师的 **3 步交互式 Web Studio 工作台**（支持红线/节拍器预审、分层意图控制、Dual 双引导与 Minimap 框选 **因果区间局部重绘**）。

---

## 核心特性（V3 亮点）

- **第一性原理物理内核**：内置纯 Python/NumPy 矢量化 **Sunny Star Rating Rebirth** 五轴（`J` 纵连 / `X` 交互 / `P` 密度压力 / `A` 技术错位 / `R` 放条吃手 + `S / T / D`）+ **Interlude 双半衰期疲劳模型**（`1.575s Burst / 60s Stamina`）与 `±750ms Variety`，与 MMA JS 参考实现误差 `MAE = 0.000006*`（约 `20ms / 谱`）。
- **纯净零泄漏数据集（9,231 张唯一 4K 谱）**：
  - **4 层联合 100% Vibro 清除**：Etterna MinaCalc 0.72.3 WASM + MMA Longjack + 豁免词元数据 + 物理防线。
  - **倍速/镜像无关精确指纹 (`pattern_fp`) 跨包去重**：自动识别并消除 3,104 张倍速克隆（含跨合集包单倍速拷贝），基于 Song-Cluster 实现 **0.0% 切分泄漏**（`Train 8,769 / Val 462`）。
  - **独立双段位与倒 U 均衡采样**：分离 **RC 段位（Reform 2 – Theta-）** 与原生 1.0× **LN 段位（1 – 16.5）**，以 `RC 45% : HB 45% : LN 10%` 倒 U 曲线（主力聚焦 `LN 10–13` 占 HB 38% / LN 35%，收紧 `14.5–16.5` 至 4%–5%，单谱过采样硬上限 `≤ 3.5×`）动态重采样；通过 `v3_sidecar.pt` + 增量补包 `pack_v3_supplement_*.tar` 实现零重跑 Demucs。
- **Grid-Anchored 48-tick Metrical LNN 架构**：
  - **58 类 `LiquidMetricalTimeHead`**（56 个 48-tick 未来节奏槽 + `BREAK_JUMP` + `EOS`）取代无界 Hawkes 数值积分，槽位级硬掩码无损保留 `1/4 · 1/3 · 1/6 · 1/8 · 1/12 · 1/16` 细分，彻底消除旧版后处理对三连音与切分音的破坏。
  - **统一 3D 条件全链路注入**：74D 动态条件序列 `(1, S, 74)` 同时输入 Encoder、Stage A 与 Decoder，辅以 `Anticipatory cond(t+2b / t+4b)` 乐句前瞻，消除“采音与排键割裂”，支持段落级 `Mode / ±SR / 4轨采音 / 键型` 平滑切换。
  - **因果四指生理状态 + 动作感知 Motif**：解码每步追踪 3 尺度指压冷却（`80ms / 150ms / 500ms`）、LN 持按区、同手/异手邻轨压迫与双半衰期手部疲劳；`CausalMotifAttention (≥ 3.5s)` 结合历史已放置键型回忆乐句呼应，防止局部循环塌缩。
- **推理控制与 3 步人类谱师工作台**：
  - **Dual 双因素引导（Quality Autoguidance + Style CFG）**：3 路并行 logits 融合，兼顾 Core 级谱面质量与严格风格/星数服从。
  - **BPM & 连发感知自适应防子弹**：高 BPM 允许干净的 `1/4` 拍单下小纵连（2-jack），同时硬拦截 `< 55ms` Vibro 与 `3+` 误触连打；支持 `forbid_triplets`、`max_chord_size`、`forbid_ln` 列自回归级硬禁忌。
  - **3 步 Web Studio（含因果区间局部重绘）**：Step 1 音频体检与节拍器对轴 → Step 2 互斥主难度标尺、4 轨采音重心、实证零污染先验、实时防冲突校验与可视化分段编排 → Step 3 全维度 Best-of-N 重排、一键清除模型 SV（保留 `smart_multi` 恒速多 BPM 补偿）及 Minimap `Shift+拖拽` 因果前缀回放局部重绘（`/api/inpaint`，无需重训）。

---

## 核心架构（`Hybrid Liquid-ManiaNet v3`）

```mermaid
flowchart TD
    A["100Hz 声学特征 (192D 含 Demucs 4-Stem) + AcousticEnricher (+12D) + 12ch 多谐波节拍相位"] --> B["Encoder Stem + 6层双向门控短卷积 LFM2-LIV"]
    C["74D 动态 3D 条件序列 (1, S, 74): 双段位 / Mode / 10D+20D键型 / Sunny物理 / 质量PR / 4轨采音 [70:74]"] -->|"Zero-Init FiLM"| B
    B --> D["8x 降采样 -> 节拍驱动宏观 Beat-BiCfC -> 4或6层稀疏 RoPE-GQA -> 门控融合"]
    D --> E["Stage A 辅助头: Onset / Beat / Downbeat / 段落能量与边界 / Sunny 6ch 物理曲线 / 局部难度 / SV"]
    D -->|"物理+拍子前瞻 & 段落上下文"| G["Stage B Decoder: CfC_0 (dt_sec) + CfC_1 (dt_beats) 交错 4×CausalEventGQA"]
    C -->|"当前条件 + Anticipatory (t+2b, t+4b) 前瞻"| G
    P["因果四指生理追踪器 (26D Sunny+Interlude 冷却与疲劳)"] --> G
    G --> H["时间门控动作感知 Motif (>=3.5s) + 4-Stem Focus 头 + 列分解 AR 头 + 硬状态机与谱师禁忌掩码"]
    G --> T["58类 LiquidMetricalTimeHead (48-tick 槽位硬掩码 + BREAK_JUMP + EOS + Dual Guidance)"]
    T -->|"精确 48-tick 网格锚定事件流 t_1..t_N (含因果前缀回放局部重绘)"| G
    H --> I["100% 合法 .osu v14 / .osz 谱面 (Tap / LN / smart_multi 恒速红线 / 无冗余 SV)"]
```

### 版本演进与模型配置

| 配置 / 档位 | 架构版本 | 输入特征 | `D_model` / `D_cfc` | 编码器 & 解码器主干 | 精确参数量 |
| :--- | :---: | :---: | :---: | :--- | :---: |
| [`configs/model_4k_stems_v3.yaml`](configs/model_4k_stems_v3.yaml) (`S`) | **V3 (S 档)** | `192` + `12D` + `12ch` | `320` / `320` | `6 Conv + BeatBiCfC + 4 GQA` / `2 CfC + 4 CausalGQA + 58-cls Metrical` | **`23,110,976`** |
| [`configs/model_4k_stems_v3.yaml`](configs/model_4k_stems_v3.yaml) (`M_BAL`, 推荐) | **V3 (M_BAL)** | `192` + `12D` + `12ch` | `384` / `384` | `6 Conv + BeatBiCfC + 4 GQA` / `2 CfC + 4 CausalGQA + 58-cls Metrical` | **`33,050,576`** |
| [`configs/model_4k_stems_v3.yaml`](configs/model_4k_stems_v3.yaml) (`M`) | **V3 (M 档)** | `192` + `12D` + `12ch` | `384` / `384` | `6 Conv + BeatBiCfC + 6 GQA` / `2 CfC + 4 CausalGQA + 58-cls Metrical` | **`36,148,688`** |
| [`configs/model_4k_stems_v3.yaml`](configs/model_4k_stems_v3.yaml) (`L`) | **V3 (L 档)** | `192` + `12D` + `12ch` | `512` / `512` | `6 Conv + BeatBiCfC + 6 GQA` / `2 CfC + 4 CausalGQA + 58-cls Metrical` | **`63,269,312`** |
| [`configs/model_4k_stems_v2.yaml`](configs/model_4k_stems_v2.yaml) | V2 (Hawkes) | `192`（混合 + 4-Stem） | `384` / `384` | `6 Conv + BiCfC + 4 GQA` / `2 CfC + 2 CausalGQA + Hawkes` | `30,152,162` |
| [`configs/model_4k_stems.yaml`](configs/model_4k_stems.yaml) | V1 (4K) | `192`（混合 + 4-Stem） | `288` / `288` | `6 Conv + 2 GQA` / `2 CfC + 1 CausalGQA + 4H Motif` | `11,850,394` |
| [`configs/model_7k_base.yaml`](configs/model_7k_base.yaml) | V1 (7K) | `128`（混合音频） | `384` / `352` | `6 Conv + 2 GQA` / `2 CfC + 1 CausalGQA + 4H Motif` | `19,548,490` |

---

## Protocol v3 特征工程与 74 维动态条件协议

### 1. 100Hz 声学、物理增强与多谐波节拍输入
音频统一重采样至 `24000 Hz`、`hop_length=240`（`10.0 ms / frame`），支持 `fp16` 与逐通道 `int8` 量化分片：
- **基础混合特征（`128D`）**：`80D` Log-Mel（`20 Hz – 11 kHz`）+ `24D` 12-TET 半音色度带 + `24D` 正向瞬态通量。
- **4-Stem 分音轨特征（`+64D` → `192D`）**：通过 Demucs `htdemucs` 分离 `drums / bass / vocals / other`，每轨提取 `8D` Log-Mel + `8D` 瞬态通量。
- **在线 `AcousticEnricher`（`+12D`）**：无参数实时派生频谱质心、音高一阶导数（服务 Pitch Relevance）、带宽、总能量及其一阶导、音调锐度、全局瞬态与 4 轨实时能量占比。
- **12 通道多谐波节拍相位（`timing_in`, `12D`）**：`1/1 · 1/2 · 1/3 · 1/4` 拍与小节周期的 `sin/cos` 谐波、相对曲速 `log(bpm/120)` 以及重拍高斯邻近度；训练期以 `p=0.25` 丢弃以保持无红线泛化。

### 2. 74 维全可选动态条件向量（`COND_GROUPS_V3`）
拆分为 **10 个原子条件组**，支持多尺度动态训练（60% 2s 细粒度 / 25% 8–16s 段落平滑 / 15% 全曲常量）与原子分组独立 Dropout（`stem_focus` 独立丢弃约 50%，`difficulty` 组内额外执行 15% SR-only / Dan-only 子丢弃，并由 [`priors_v3.py`](src/liquid_mania/protocol/priors_v3.py) 提供基于 9,231 谱拟合的零污染实证先验）：

| 维度区间 | 原子条件组 | 字段定义与归一化 |
| :--- | :--- | :--- |
| `[0:8]` | `difficulty` | `[osu_sr/10, sunny_sr/10, has_sr, rc_dan/20, has_rc_dan, ln_dan/18, has_ln_dan, local_diff_delta/3]` |
| `[8:14]` | `mode_ln` | `[ln_ratio, hb_row_ratio, RC, HB, LN, has_mode]`（选模式留空比例时自动按中位先验补全） |
| `[14:25]` | `skill_10d` | 10 维 4K 社区核心技能（`rc_jack / rc_tech / rc_speed / rc_stamina / hb_coordination / hb_wildcard / hb_density / ln_release / ln_wall / ln_inverse`）+ `has_skill` |
| `[25:46]` | `sub_20d` | 20 维有效 4K 细分键型（剔除 8 维 7K 无效维度）+ `has_sub` |
| `[46:54]` | `sunny_phys` | `[log1p(J), log1p(X), log1p(P), A, log1p(R), T, D/10, has_sunny]`（UI 支持相对当前难度/模式的 ± 偏移滑条） |
| `[54:57]` | `density` | `[nps/30, chord_density, has_density]` |
| `[57:61]` | `sv` | `[sv_none, sv_subtle, sv_dynamic, has_sv]`（基于有效视觉滚速 `BPM × SV` 判定） |
| `[61:65]` | `trait` | `[tournament, ln_practice, is_multi_bpm, has_trait]` |
| `[65:70]` | `quality_pr` | `[quality_score, is_core, hand_bal_target, pr_polarity (+1/-1 随镜像翻转), has_quality]`（支撑 Quality Autoguidance） |
| `[70:74]` | `stem_focus` | `[drums, bass, vocals, other]` 单纯形和为 1（全 0 表示自动采音，在线从 4-Stem 瞬态聚合，0 重建成本） |

---

## 三阶段 Ultra 训练与反作弊 GRPO（[`configs/train_colab_ultra_v3.yaml`](configs/train_colab_ultra_v3.yaml)）

首推 **Google Colab Ultra（RTX PRO 6000 96GB GDDR7, `batch_size=32`, ~10 CU/h）**，兼容 H100 / A100-80G：全曲上下文 **`max_frames=36000`（360s）/ `max_events=7500`**、整库 `preload_all_shards=True`、`bf16` + `EMA (0.999)`、零编码器重算。

1. **Tuning A（2ep 架构消融）**：在相同零泄漏验证集上对比 `S (23.1M)` / `M_BAL (33.1M)` / `M (36.1M)` × `gqa_only / bicfc / beat_bicfc`。
2. **Stage 1（35ep 倒 U 全量纯净预训练）**：`RC 45% : HB 45% : LN 10%`、`max_oversample_cap=3.5`、中性类别权重（`1.0 / 1.0 / 1.0` 零推理 logit 畸变）、`label_smoothing=0.03`、`scheduled_sampling=0.15`。
3. **Stage 2（13ep Core+Clean 退火精调）**：精选 4,389 张 Core 高质量谱面（Ranked / Loved / Qualified / 4K 赛事 / 白名单 LN 包），`lr: 1e-4 → 1e-5`，`scheduled_sampling=0.20`。
4. **Stage 3（6ep Critic-Free GRPO 物理对齐）**：遵循 ChartGenEval（arXiv:2607.12857）反作弊原则（严禁优化原始困惑度/自相似以防模板化塌缩），仅基于第一性原理 Sunny SR / LN 占比 / Mode 贴合度、4-gram 熵 / 2 小节呼应 / Interlude Variety 的 10–90% 人类典型带、左右手平衡、防子弹与防循环塌缩奖励更新策略，并以 token 级 KL 散度（`β=0.04`）锚定 Stage 2 权重。
5. **Tuning B & Gate 3 验收**：按 `RC / HB / LN` 分模式自动网格搜索最优推理参数（含 `dual` 双引导）并输出 [`inference_presets_v3.json`](scripts/tune_inference_params.py)。

<details>
<summary>V3 多任务训练损失权重明细（configs/train_colab_ultra_v3.yaml）</summary>

| 监督信号 | 损失函数 | V3 权重 | 说明 |
| :--- | :--- | :---: | :--- |
| `metrical_time` | 58 类 48-tick 槽位 CE（`ls=0.02`） | `1.00` | 网格锚定精确节奏时值 + `BREAK_JUMP` + `EOS`（`tpp=0.0`） |
| `lane` | 合法性掩码标签平滑 CE（`ls=0.03`） | `1.00` | 全中性类别权重 `1.0`，消除采样先验偏置 |
| `onset` / `onset_count` | Soft Binary Focal（$\sigma=0.6, \alpha=0.55$）/ 2s 滑窗 | `1.00` / `0.15` | 声学踩点定位与中尺度密度对齐 |
| `section_energy` / `section_boundary` | Smooth L1 / Soft Focal | `0.50` / `0.40` | 宏观段落能量起伏与分段边界检测 |
| `beat` / `downbeat` | 仅在 `timing_in` 丢弃样本（`p=0.25`）上计算 Focal | `0.45` / `0.45` | 保持模型内部原生节拍追踪能力 |
| `local_diff` / `sunny_phys` | Masked Smooth L1 | `0.40` / `0.40` | 100Hz 局部难度曲线与 6 通道 Sunny 物理曲线 |
| `stem_focus` / `stem_consistency` | KL 散度 / 段界门控对称 KL | `0.35` / `0.25` | 4 轨采音重心监督与段落内连贯性 |
| `density` / `sv` | Masked Smooth L1（SV 仅在有效 SV 谱加权） | `0.30` / `0.25` | 瞬时押数与有效视觉对数 SV |
| `anti_bullet` / `chord_size` / `hand_balance` | 可微物理正则项 | `0.25` / `0.15` / `0.15` | 非纵连 `<85ms` 子弹抑制、多押校准与左右手平衡 |

</details>

---

## 快速开始：Web Studio、Colab 与 CLI

### 1. 环境安装与测试（91 项自动化单测）
支持 **Python `>= 3.10`**（本地推荐 `uv` + Python `3.12`，兼容 Colab Python `3.13`）：

```bash
uv venv --python 3.12
# Windows PowerShell: .venv\Scripts\activate
# Linux / macOS:     source .venv/bin/activate
uv pip install -e ".[dev]"
pytest -v
```

### 2. 本地 3 步人类谱师 Web Studio（推荐）
默认加载 `configs/model_4k_stems_v3.yaml`，兼容同时挂载 `V3 / V2 / V1` 权重目录：

```bash
liquid-mania-web \
  --checkpoint-dir path/to/checkpoints_v3 \
  --checkpoint-dir path/to/checkpoints_v2 \
  --output-dir path/to/outputs \
  --host 127.0.0.1 --port 7860
```
打开 `http://127.0.0.1:7860`（或运行 `python scripts/run_web_ui.py`）：
- **Step 1 音频体检与对轴**（`POST /api/analyze_audio`）：上传即检测 BPM / Offset / 多 BPM 红线、1Hz 能量带与自动段落，支持 Web Audio 节拍器听审及 `÷2` / `×2` / `±5ms` 微调。
- **Step 2 分层意图与防冲突**（`POST /api/validate_params`）：主难度标尺互斥切换（Sunny SR / osu! SR / RC 段位 / 原速 LN 段位）、模式与 4 轨采音选择、实证零污染先验、硬禁忌约束、可视化 3D 段落编辑器与相对 Sunny 五轴微调。
- **Step 3 试听与因果区间局部重绘**（`POST /api/generate`、`POST /api/inpaint`）：HiDPI 4K 实时下落预览 + Sunny / ChartGenEval 红线诊断 + MMA 段位评测；在 Minimap 按住 `Shift + 拖拽` 框选任意时间区间即可保留前后段、仅重写选定片段并自动保证 100% 长条闭合合法。

### 3. Google Colab 笔记本
- **Colab Ultra v3 全流程训练（推荐）**：[`notebooks/train_colab_ultra_v3.ipynb`](notebooks/train_colab_ultra_v3.ipynb)（RTX PRO 6000 96GB / H100 / A100-80G，自动同步 `v3_sidecar.pt` + 增量补包 `pack_v3_supplement_*.tar` → Tuning A → Stage 1 → Stage 2 Core → Stage 3 GRPO → Tuning B）。
- **Colab 一键推理制谱**：[`notebooks/inference_colab.ipynb`](notebooks/inference_colab.ipynb)。
- **旧版 Colab L4 管线（V2 / V1 兼容）**：[`notebooks/pipeline_colab_l4.ipynb`](notebooks/pipeline_colab_l4.ipynb)。

### 4. CLI 命令行推理（`liquid-mania-gen`）

```bash
# V3 双引导 + 4 轨采音 + 原速 LN 段位 + 48-tick 网格 + Best-of-2 重排
liquid-mania-gen \
  --audio path/to/song.mp3 \
  --checkpoint checkpoints_v3/best_v3_final.pt \
  --output generated_4k_hb.osu \
  --mode hb \
  --ln-dan 12 \
  --patterns hb_coordination ln_release \
  --stem-focus drums \
  --guidance-mode dual \
  --cfg-scale 1.5 \
  --style-cfg-scale 1.25 \
  --anti-bullet-mode adaptive \
  --snap-divisor 48 \
  --rerank-n 2

# V3 纯单 RC（Sunny 星数 + 禁三连音 + 禁 4K 墙 + 纯单零长条硬保证）
liquid-mania-gen \
  --audio path/to/song.mp3 \
  --checkpoint checkpoints_v3/best_v3_final.pt \
  --output generated_4k_rc.osu \
  --mode rc \
  --star-rating 6.5 \
  --sr-scale sunny \
  --patterns rc_stamina Jumpstream \
  --forbid-triplets \
  --max-chord-size 3 \
  --forbid-ln
```

<details>
<summary>常用 V3 CLI 参数速查（除 --audio 外均可省略，自动从权重读取 project_config）</summary>

| 参数 | 说明 | 默认值 |
| :--- | :--- | :--- |
| `--star-rating` / `--sr-scale {sunny,osu}` | 目标星数及标尺（自动按模式实证回归换算另一标尺） | `None` / `sunny` |
| `--rc-dan` / `--ln-dan` | v3 独立 RC 段位（`2–Theta-`，如 `Delta`）与原速 LN 段位（`1–16.5`） | `None`（自动） |
| `--mode {rc,hb,ln}` / `--ln-ratio` | 4K 模式与长条占比（留空占比按 9,231 谱先验补全） | `None`（自动） |
| `--stem-focus` | 4 轨采音重心预设（`drums / bass / vocals / melody / rhythm / balanced`） | `None`（自动） |
| `--patterns` | 10D 技能 / 20D 细分键型及权重（如 `rc_jack Chordjacks=0.6`） | `None`（自动） |
| `--forbid-triplets` / `--max-chord-size` / `--forbid-ln` | 谱师硬禁忌：禁三连音、限制最大同时押数、纯单零长条保证 | 关闭 |
| `--guidance-mode {auto,dual,autoguidance,cfg}` | 引导策略（V3 `auto` 默认启用 `dual` 质量+风格双引导） | `auto` |
| `--cfg-scale` / `--style-cfg-scale` | 质量锐化强度与风格服从强度 | `1.5` / `1.25` |
| `--anti-bullet-mode {adaptive,strict}` / `--min-same-lane-gap-ms` | 自适应/严格防子弹策略与同轨基准冷却 | `adaptive` / `90.0` |
| `--timing-mode {smart_multi,auto,beat_this,native,manual}` | 红线策略（`smart_multi` 自动保持真实变 BPM 等速滚屏） | `smart_multi` |
| `--snap-divisor` / `--min-event-gap-ms` | 48-tick 节拍网格细分与最小事件间隔 | `48` / `25.0` |
| `--temperature` / `--time-temperature` / `--rerank-n` | 键位温度、时距温度与第一性原理 Best-of-N 重排（`1/2/4`） | `0.9` / `0.5` / `1` |

</details>

---

## 项目结构

```text
liquid-mania/
├── configs/
│   ├── model_4k_stems_v3.yaml           # V3 48-tick Metrical LNN 模型配置 (S/M_BAL/M/L)
│   ├── train_colab_ultra_v3.yaml        # V3 Colab Ultra 96GB 全曲上下文与 18 项损失权重配置
│   ├── human_baseline_bands_v3.json     # 2,412 张人类 Core 谱面 10-90% 典型分布带基线
│   ├── model_4k_stems_v2.yaml           # V2 Hawkes 连续时间配置 (~30.15M)
│   ├── train_colab_l4_v2.yaml           # V2 L4 训练配置
│   └── model_4k_stems.yaml / model_4k_base.yaml / model_7k_base.yaml  # V1 兼容配置
├── docs/
│   ├── PROTOCOL.md                      # 张量协议、状态机与 .osu 规范
│   └── ARCHITECTURE.md                  # 混合液态网络数学设计与维度流
├── notebooks/
│   ├── train_colab_ultra_v3.ipynb       # V3 Colab Ultra 全流程训练 (Tuning A → Stage 1-3 → Tuning B)
│   ├── inference_colab.ipynb            # Colab 云端一键推理与可视化
│   └── pipeline_colab_l4.ipynb / preprocess_stems_colab_l4.ipynb / train_colab_l4.ipynb
├── scripts/
│   ├── run_web_ui.py                    # 本地 Web Studio 启动入口
│   ├── curate_v3_dataset.py             # 4 层 Vibro 清除 + 倍速/镜像无关指纹去重 + 零泄漏切分
│   ├── build_v3_sidecar.py              # 构建零重跑 Demucs 的 v3_sidecar.pt (Sunny + 10D/20D + 多红线)
│   ├── audit_dataset_v3.py              # Gate 1 数据分布、泄漏与采样缺口审计
│   ├── crawl_hb_ln_supplement.py        # osu! API v2 增量补充高难 HB / LN 谱面抓取与过滤
│   ├── pack_supplement_balanced.py      # 增量补包均衡筛选与 .tar 打包
│   ├── build_shards_colab.py            # Colab 断点续跑 Demucs 4-Stem / int8 分片构建
│   ├── eval_playability.py              # ChartGenEval 非坍缩红线 + 人类典型带 + ACS 评测器
│   ├── tune_inference_params.py         # Tuning Stage B 分模式 RC/HB/LN 推理超参网格搜索
│   └── clean_lazer_4k.py / pack_for_colab.py / upload_packs_drive.py
├── tools/
│   ├── lazer_index/                     # .NET 8 只读 osu!lazer client.realm 索引器
│   └── mma_bridge/                      # Node.js 多线程 osumania_map_analyser + Etterna MinaCalc 桥接
├── src/liquid_mania/
│   ├── config.py                        # YAML 与 Dataclass 配置加载
│   ├── protocol/
│   │   ├── schema.py / events.py        # 74D Protocol v3、12ch 节拍相位、48-tick 量化与因果生理追踪器
│   │   ├── sunny_rebirth.py             # 矢量化 Sunny Star Rating Rebirth + Interlude 疲劳引擎
│   │   ├── priors_v3.py                 # 9,231 谱实证回归先验、冲突校验、相对 Sunny 5 轴与 3D 分段编译
│   │   ├── state_machine.py             # 4 状态合法性掩码与硬状态机转移
│   │   ├── audio_features.py / osu_parser.py / timing.py
│   ├── data/
│   │   ├── dataset.py / shard_io.py     # int8/fp16 分片、3D 时轴严格对齐、在线分段/4轨采音目标
│   │   ├── sampler_v3.py                # RC 45% : HB 45% : LN 10% 倒 U 双段位封顶采样器
│   │   └── colab_builder.py / lazer_cleaner.py
│   ├── model/
│   │   ├── conditioning.py              # 2D/3D ConditionEncoder 与 Zero-Init FiLM
│   │   ├── encoder.py                   # AcousticEnricher + LFM2 短卷积 + 节拍驱动 Beat-BiCfC + RoPE-GQA
│   │   ├── onset_head.py                # Stage A 密集多任务头（含段落与 6ch Sunny 物理曲线）
│   │   ├── cfc_decoder.py / fast_cfc.py # 双时间尺度 Event-CfC、动作感知 Motif、列 AR、58 类 Metrical 头与局部重绘
│   │   └── liquid_mania_net.py          # 端到端 HybridLiquidManiaNet（统一 3D 条件、Dual 引导与区间重绘）
│   ├── training/
│   │   ├── losses.py / trainer.py       # 18 项 V3 联合损失与 bf16 / EMA / Scheduled Sampling 训练器
│   │   └── grpo_v3.py                   # Stage 3 Critic-Free GRPO 与全维度 Best-of-N 可玩性奖励
│   └── inference/
│       ├── timing.py                    # Beat This! + smart_multi 恒速多 BPM 补偿与模型 SV 清除
│       ├── generate.py                  # V3/V2/V1 统一 CLI 推理入口
│       ├── service.py / web_app.py      # 音频预分析、先验校验、生成与因果局部重绘 API
│       └── static/index.html            # 3 步人类谱师 Web Studio 前端（HiDPI 4K 预览 + Minimap 框选重绘）
└── tests/                               # 91 项端到端与模块级自动化测试（含物理误差、状态机、GRPO、Studio API）
```

---

## 参考、集成与借鉴

### 直接集成与算法基线
- [mlech26l/ncps](https://github.com/mlech26l/ncps) — Closed-form Continuous-time Neural Networks (`CfC`)
- **Sunny Star Rating Rebirth** & [LeoBlackMT/osumania_map_analyser](https://github.com/LeoBlackMT/osumania_map_analyser) — 4K 第一性原理难度模型、社区双段位与键型分析基准
- **Interlude (YAVSRG)** — 双半衰期手部疲劳（`1.575s Burst / 60s Stamina`）与 `±750ms Variety` 多样性度量
- **Etterna MinaCalc (0.72.3 WASM)** — 8 维技能评估与高精度 Vibro / Jack 检测
- [facebookresearch/demucs](https://github.com/facebookresearch/demucs) — `htdemucs` 4 音轨音频分离
- [CPJKU/beat_this](https://github.com/CPJKU/beat_this) — 高精度音乐节拍与重拍跟踪

### 架构、引导与对齐方法借鉴
- **Liquid AI `LFM2`** — 双向门控短卷积 + 稀疏 RoPE-GQA 的混合线性序列编码主干
- **ChartGenEval (arXiv:2607.12857)** — 非坍缩可玩性红线、3 级网格相移检测、10–90% 人类典型分布带与反作弊强化学习奖励设计
- **Autoguidance (Karras et al.) & CFG** — 质量自引导与风格条件引导融合（V3 Dual Guidance）
- **DeepSeekMath GRPO** — 无 Critic 组相对策略优化（Stage 3 Critic-Free GRPO）
- [OliBomby/Mapperatorinator](https://github.com/OliBomby/Mapperatorinator) & [gyataro/osuT5](https://github.com/gyataro/osuT5) — 条件 Dropout、Timing 联动与速率拉伸增强思路
- [Keytoyze/Mug-Diffusion](https://github.com/Keytoyze/Mug-Diffusion) & [OliBomby/osu-diffusion](https://github.com/OliBomby/osu-diffusion) — Mania 连续时间/多轨表征与窗口密度对齐
- [chrisdonahue/ddc](https://github.com/chrisdonahue/ddc) — Onset 软核监督与音游制谱两阶段基线
- [ppy/osu](https://github.com/ppy/osu) — `.osu v14` 谱面格式与 `osu!lazer` `client.realm` 数据规范
