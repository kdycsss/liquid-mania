# Liquid-Mania v4.3: Continuous-Time Cochlear-Async Liquid Pointer Beatmap Generator

面向 **osu!mania 4K**（专注 `pure_rice` 与 `deco_ln_only` RC 制谱）的端到端连续时间神经制谱引擎。

Liquid-Mania v4 彻底重构了底层建模范式：用**严格因果耳蜗异步事件前端（48 kHz Gammatone ERB + Demucs 4-Stem + SongFormer 12D 宏观乐段）**、**无条件双向双时间尺度液态扫描编码器**与**前缀条件液态指针解码器（78-token 层级风格协议 + 分段式 Section Director + K=1 小节级 Audio-SSM 回忆）**取代定帧网格分类，并结合 **34 通道 13 类腐败家族 CraftCritic** 与 **v4.3.1 均衡 GRPO（25 ms 同轨不应期硬掩码 + 4K 软人体工学护栏）**，在 200 首未见测试集上将 OMSC V2 综合分推至 **`0.6994`**（人类真实谱面基线 `0.7186`，100% 严格 `.osu` 导出合规）。

---

## 核心特性（v4.3.1）

- **连续时间耳蜗异步架构（`19.34M` 参数）**：
  - **Stage 1 确定性 CPU DSP 前端（`D1 v4.3 = 366D` / `D0 v4.3 = 232D`）**：48 kHz overlap-save 64 频带 Gammatone ERB + 24 频带半音 Chroma + Demucs `htdemucs` 4 音轨（`mix / drums / bass / vocals / other`）+ 12 维 SongFormer 段落特征，以能量/音高触发器与 60 ms 心跳生成无网格约束的异步声学事件流（`A3` 上限 42,000 事件）。
  - **Stage 2 无条件双向液态编码器**：6 层 `d_model=384` 双时间尺度（`dt_sec` + `dt_beat`）可结合并行液态扫描（支持 Triton 融合内核），**即使开启 CFG 每首歌也仅编码 1 次**。
  - **Stage 3 液态指针解码器 + Audio-SSM 回忆**：3 层液态解码器、预计算 Prefix K/V 交叉注意力、`float64` 双射子区间时间插值（`MLP_alpha`）、`<SKIP_BREAK>` / `<EOS>` 指针动作、K=1 小节级 Audio-SSM 乐句呼应，以及消除 Windows WDDM 启动开销的静态 **CUDA Graph** 单步解码。
- **层级 MMA 键型协议与分乐段导演（Section Director）**：
  - 78-token 统一前缀词表：难度（`dan:1st..tachyon` / `sunny:2.00..12.00` 步进 `0.25★`）、长条模式（`pure_rice` / `deco_ln_only`）、3 个互斥大类（`stream / chordstream / jacks`）→ 8 个子键型（`rolls / minitrills / jumpstream / handstream / jumptrill / chordjacks / minijacks / longjacks`）+ 正交 `tech` 开关。
  - 独立 3 通道分段风格注入，支持直接点击 SongFormer 检测出的 `intro / verse / pre-chorus / chorus / bridge / inst / outro / silence` 乐段指定 **`Auto` / `REST` / 局部风格**，且空洞修复器严格避让用户指定的 `REST` 与静音段。
- **25 ms 同轨不应期硬掩码 & 100% 严格导出不变量**：
  - `generate()`、GRPO rollout 与 PPO 重评估三端完全一致的 **25 ms 同轨不应期合法性掩码**；严格保证无同轨重叠、无 `< 1.0 beat` 碎条、`pure_rice` 零长条，并由 `build_generation_request` 在 v4.3+ 移除旧 200+ BPM 叠键硬截断、在 `_maybe_reroll_for_quality` 中启用 **闭环 SR 难度补偿重抽**。
- **低显存 SongFormer 宏观结构分析**：
  - [structure_songformer.py](src/liquid_mania/v4/structure_songformer.py) 采用旋转位置编码 Conformer SDPA、步幅对齐重叠分块 `Conv2dSubsampling`、三阶段顺序 GPU 驻留卸载与 `bf16` 自动混合精度，6 分钟完整音频峰值显存从 **`11.8 GB` 压降至 `2.18 GB`**（推理结束后残留 `~9 MB`），12 GB 消费级显卡可全程本地运行。
- **零外部 CDN 本地 3 步 Web Studio + 长混音流式生成 CLI**：
  - 内置纯 DSP **ArrowVortex 级精准测速/偏置引擎** + `.osu` 红线导入与 MP3 编码延迟漂移提示；单滑块实时 `★ + Dan±` 难度选择；60 fps 4K 下落预览（Downscroll/Upscroll + Bar/Circle/Arrow 皮肤 + 节拍器）、交互式波形/FFT/密度热力图、真实后验 Sunny SR / `rosu-pp` 官方星数 + 8 维 Layer-A 雷达图、Slot A/B 对比与一键 `.osz` 导出。

---

## 架构总览（`LiquidManiaV4Net v4.3`）

```mermaid
flowchart TD
    A["48 kHz 音频 + Demucs 4-Stem (5ch) + ArrowVortex BeatGrid"] --> B["Stage 1: 确定性因果耳蜗异步 DSP (64 ERB + 24 Chroma)"]
    S["Low-VRAM SongFormer (旋转 SDPA + 分块 Conv2d)"] -->|"12D 宏观乐段特征"| B
    A --> M["Bar-Grouped Audio-SSM (小节自相似与新奇度)"]
    B -->|"366D 异步事件流 (D1 v4.3)"| E["Stage 2: 6层无条件双向双时间尺度液态编码器 (1x/song)"]
    P["78-Token 层级前缀: Difficulty / RC Mode / Major -> Subtype + Tech"] -->|"Cached Prefix K/V"| D["Stage 3: 3层液态指针解码器 + 静态 CUDA Graph"]
    O["Section Director 分段覆盖 (Auto / REST / Custom Style)"] -->|"Additive Section Channel"| D
    E -->|"Encoder Keys + Anchor"| D
    M -->|"K=1 小节 Motif 回忆 + 乐段新奇度门控"| D
    D --> L["25 ms 同轨不应期 + DECO_LN 合法性掩码 + 闭环 SR 质量门控"]
    L --> Z["100% 合规 .osu v14 / .osz + Keysound WAV + 4K 预览 JSON"]
```

### 生产检查点规格（`v4_3_1_grpo_best.pt`）

| 项目 | 规格 |
| :--- | :--- |
| 精确参数量 | **`19,336,261`**（`~19.34M`，EMA `0.999`） |
| 声学前端 | `frontend_version="v4.3"`，`demucs_variant="D1"`（`366D`），`trigger_variant="A3"`（`m_max=42,000`，`theta_trig=0.15`） |
| 编码器 / 解码器 | `d_model=384`，`enc_layers=6`，`dec_layers=3`，`d_ff=1024`，`n_heads=6`，`d_ptr=128`，`d_z=64` |
| 前缀与分段通道 | `78-token` 层级词表 + `use_section_channel=True` + 12D SongFormer 结构特征 |
| 合法性与导出保证 | `25 ms` 同轨不应期掩码、`≥ 1.0 beat` 装饰长条约束、零重叠整数 ms `.osu v14` 导出 |

---

## 200 首未见验证集基准（OMSC V2 + Layer-A）

在相同 200 首未见 `val` 曲目上，用外部 4K 谱面评估器 **OMSC V2** 与内部 **Layer-A / CraftCritic** 联合评测（`v4_3_1_grpo_best` 在 `v4_3_sft` 上完成 120 步 1:1:1 均衡 GRPO）：

| 模型 / 基线 | OMSC Total (↑) | Ergo (↑) | Read (↑) | Mus (↑) | Coh (↑) | Anomaly Flags (↓) | Strict Export |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Human GT（人类真实谱面）** | `0.7186` | `0.901` | `0.963` | `0.752` | `0.566` | `0.96` | `100%` |
| `v4_2_best` | `0.6717` | `0.870` | `0.969` | `0.743` | `0.549` | `1.19` | `100%` |
| `v4_3_sft`（20k 步 SFT） | `0.6771` | `0.861` | `0.964` | `0.744` | `0.555` | `1.16` | `100%` |
| `v4_3_grpo`（旧版 GRPO） | `0.6776` | `0.873` | `0.968` | `0.744` | `0.550` | `1.15` | `100%` |
| **`v4_3_1_grpo_best`（step 120）** | **`0.6994`** | **`0.882`** | **`0.972`** | **`0.747`** | **`0.568`** | **`0.97`** | **`100%`** |

- 相比 `v4_3_grpo`，`v4_3_1_grpo_best` 将 OMSC 总分提升 **`+0.0218`**，一次性收窄了与人类真实谱面剩余差距的 **53%**，四项子轴全部创下新高，异常告警数从 `1.15` 降至 `0.97`（与人类 `0.96` 持平）。

---

## 训练流水线（v4.3 SFT → CraftCritic → v4.3.1 GRPO）

1. **纯净无泄漏数据集（`src/liquid_mania/v4/dataset/`）**：
   - 共整理 12,763 张 4K 谱面（`sidecar_v4_3.parquet`），筛出 **7,874 张**合格 `PURE_RC` / `DECO_LN` 谱面（`3.0★–9.5★`、剔除 Vibro 与倍速克隆、按 Song-Cluster 严格零泄漏划分），配合 6 锚点多相变速增强（`p_varispeed=0.30`）与 SongFormer 段落缓存打包为 WebDataset。
2. **Stage 1：洁净重训 SFT（[`configs/v4/train_v4_3_sft.yaml`](configs/v4/train_v4_3_sft.yaml)）**：
   - 20,000 步全曲上下文训练（`EMA 0.999`），启用层级风格 Dropout（大类 / 子键型 / 非对称独立 `tech` 丢弃）与分段风格通道监督。
3. **Stage 2：34 通道 13 腐败家族 CraftCritic（[`configs/v4/critic_v4_3.yaml`](configs/v4/critic_v4_3.yaml)）**：
   - 基于人类真实谱面与 13 类合成腐败（含严格锚定 MMA 原始特征的 `condition_mismatch`、节拍偏置、空洞、机械循环与人体工学缺陷）训练离线鉴赏打分器。
4. **Stage 3：v4.3.1 均衡 GRPO 对齐（[`configs/v4/train_v4_3_1_grpo.yaml`](configs/v4/train_v4_3_1_grpo.yaml)）**：
   - `stream : chordstream : jacks = 1:1:1` 均衡提示采样 + 25 ms 不应期 rollout/PPO 精确一致 + 宽死区 4K 软人体工学护栏 + 非对称欠标难度惩罚 + 未饱和 `r_tech` 奖励，在 120 步内稳定收敛至 `v4_3_1_grpo_best.pt`。

---

## 快速开始

### 1. 环境安装与测试

支持 **Python `>= 3.10`**（推荐 `uv` + Python `3.12`，本地 GPU 需安装对应 CUDA 版本的 PyTorch，并确保 `ffmpeg` / `ffprobe` 在 `PATH` 中）：

```bash
uv venv --python 3.12
# Windows PowerShell: .venv\Scripts\activate
# Linux / macOS:     source .venv/bin/activate
uv pip install -e ".[web,eval,dev]"

# 运行全部 192 项 v4 自动化测试
pytest tests/v4 -q
```

### 2. 启动本地 Web Studio（推荐）

```bash
liquid-mania-v4-studio \
  --checkpoint path/to/v4_3_1_grpo_best.pt \
  --checkpoint-dir path/to/checkpoints \
  --calibration path/to/calibration_v4_3.json \
  --songformer-dir path/to/songformer \
  --work-dir path/to/studio_work \
  --torch-home path/to/torch_cache \
  --device cuda \
  --host 127.0.0.1 \
  --port 7860
```

也可以直接运行模块入口：`python -m liquid_mania.v4.inference.web_app ...`。
打开浏览器访问 `http://127.0.0.1:7860`：

- **Step 01 · 音频上传与对轴**：支持 `.mp3 / .ogg / .wav / .flac`（10–360 s，最大 50 MB），自动执行 ArrowVortex 测速与 SongFormer 段落分割，支持 Top-5 候选 BPM 一键切换和 `.osu` 红线导入（带 MP3 编码器延迟漂移校准建议）。
- **Step 02 · 难度、层级风格与分段导演**：
  - **单滑块难度选择**：`2.00★–12.00★`（步进 `0.05★`），实时同步显示星数与对应 4K 段位（`1st Dan-` 至 `Tachyon+`）。
  - **层级键型与 CFG**：`Auto / Stream / Chordstream / Jacks` → 对应子键型 + 独立 `Tech` 开关（Auto 模式自动锁定 CFG 避免无效开销）。
  - **Section Director**：点击乐段色条即可对任意乐段指定 `Auto`、`REST`（强制留白）或局部键型；支持 `Deco LN Only` 与 `Pure Rice` 两种长条策略。
- **Step 03 · 60 fps 4K 试听与真值诊断**：实时下落预览、波形/FFT/密度热力图拖拽跳转、`Keysound Only / Stereo A/B` 音轨切换、真实后验 Sunny SR / `rosu-pp` 官方星数、8 维 Layer-A 雷达图、Slot A/B 对比与 `.osz` 下载。

### 3. Google Colab 云端 Web Studio（带 4K 预览界面）

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/kdycsss/liquid-mania/blob/main/notebooks/inference_colab.ipynb)

直接打开 [`notebooks/inference_colab.ipynb`](notebooks/inference_colab.ipynb)（支持 T4 / L4 / G4 / A100 / H100），依次运行 Cell 1–3 即可挂载 Google Drive 中的 `v4_3_1_grpo_best.pt` 与 `calibration_v4_3.json`，自动拉起完整的 **v4.3.1 Web Studio**（支持 Colab 原生认证代理新标签页、单元格内嵌 iframe 及可选 Cloudflare 全屏临时链接），并附带一键 `.osz` 备份到 Drive 与无界面 / Long-Mix 单元格。

### 4. 长混音流式生成与空洞修补 CLI（`liquid-mania-v4-longmix`）

适用于 5 分钟以上的长混音 / 串烧曲目（支持 SongFormer 乐段标签感知切分、变速/相移自动切段与自适应重抽）：

```bash
# 按 SongFormer 乐段流式生成长混音 4K 谱面
liquid-mania-v4-longmix \
  --audio path/to/longmix.mp3 \
  --checkpoint path/to/v4_3_1_grpo_best.pt \
  --out-dir path/to/out_longmix \
  --diff sunny:7.50 \
  --style-major chordstream \
  --style-subtype jumpstream \
  --style-tech \
  --rc-mode deco_ln_only \
  --max-fast-jack-streak 0 \
  --structure-json path/to/songformer_segments.json \
  --device cuda

# 对已有 .osu 谱面的活跃音乐空洞进行局部修补
liquid-mania-v4-longmix \
  --audio path/to/song.mp3 \
  --checkpoint path/to/v4_3_1_grpo_best.pt \
  --out-dir path/to/out_healed \
  --heal-osu path/to/existing.osu \
  --diff sunny:7.25 \
  --max-fast-jack-streak 0
```

> **提示**：对于 `v4.3+` 检查点，在 `liquid-mania-v4-longmix` 中传入 `--max-fast-jack-streak 0` 可关闭旧版 95 ms 叠键硬截断，与 Web Studio 行为保持一致。

---

## 项目结构

```text
liquid-mania/
├── configs/
│   ├── v4/                                   # v4.0 ~ v4.3.1 SFT / Critic / GRPO / Benchmark 配置
│   │   ├── train_v4_3_sft.yaml               # v4.3 20k 步全曲 SFT 配置
│   │   ├── critic_v4_3.yaml                  # 34 通道 13 腐败家族 CraftCritic 配置
│   │   └── train_v4_3_1_grpo.yaml            # v4.3.1 均衡 GRPO + 25 ms 不应期 + 软护栏配置
│   └── *.yaml                                # v1 ~ v3 历史兼容配置
├── src/liquid_mania/
│   ├── v4/                                   # Liquid-Mania v4 核心引擎（完全隔离旧版依赖）
│   │   ├── audio_ssm.py                      # 小节级 Audio-SSM 乐句自相似与新奇度计算
│   │   ├── structure.py                      # 12D 宏观结构特征与事件流对齐
│   │   ├── structure_songformer.py           # 低显存 SongFormer（旋转 SDPA + 分块 Conv2d + 顺序卸载）
│   │   ├── timing/                           # ArrowVortex 级纯 DSP 精确测速/偏置与 Flux 引擎
│   │   ├── dataset/                          # 无损 .osu 解析、去重、Sidecar、分段标注与 WebDataset 打包
│   │   ├── model/                            # 耳蜗异步前端、Triton/PyTorch 液态扫描、编解码器、78-tok 前缀与 CUDA Graph
│   │   ├── eval/                             # Layer-A 诊断、34ch CraftCritic、GRPO 奖励、Keysound 渲染与标定
│   │   ├── training/                         # 6 锚点变速数据集、SFT 训练器与 GRPO-PPO 训练器
│   │   └── inference/                        # 纯 ASGI FastAPI Studio、闭环 SR 重抽、Long-Mix 与零 CDN 前端
│   │       └── static/                       # index_v4.html / studio.js / studio.css / playfield.js / shader.js
│   ├── protocol/                             # 矢量化 Sunny Star Rating Rebirth 物理引擎与 v3 兼容协议
│   └── {data,model,training,inference}/      # v1 ~ v3 历史归档模块
├── tests/v4/                                 # 192 项 v4 自动化测试（数据集/测速/模型/GRPO/SongFormer/Studio）
└── docs/                                     # 架构与协议参考文档
```

---

## 参考与致谢

- **Sunny Star Rating Rebirth** & [LeoBlackMT/osumania_map_analyser](https://github.com/LeoBlackMT/osumania_map_analyser) — 4K 第一性原理难度模型、段位体系与键型分析基线
- **SongFormer**（MuQ + MusicFM + Rotary Conformer）— 音乐宏观段落分割与边界检测
- [facebookresearch/demucs](https://github.com/facebookresearch/demucs) — `htdemucs` 4 音轨分离
- **ArrowVortex** — 高精度 BPM / Offset 节奏分析设计参考
- **rosu-pp-py** — osu!mania 官方星数实时计算
- **DeepSeekMath GRPO** & **Classifier-Free Guidance** — 无 Critic 组相对策略优化与条件引导机制
- [ppy/osu](https://github.com/ppy/osu) — `.osu v14` 谱面格式与 `osu!lazer` 规范
