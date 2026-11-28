# Liquid-Mania: Hybrid Liquid Neural Network osu!mania Beatmap Generator

基于 **混合液态神经网络（Hybrid Liquid Neural Network）** 的端到端 **osu!mania** 谱面生成器。融合 LFM2 式线性音频编码、物理连续时间 `CfC` 与交错因果 Attention 解码、Protocol v1.1 全可选条件控制、自动 Timing 红线推导，以及硬状态机 100% 合法性约束。

---

## 核心架构 (`Hybrid Liquid-ManiaNet`)

```mermaid
flowchart TD
    A["100Hz 声学特征 (128维混合 / 192维含Demucs四音轨, int8或fp16)"] --> B["Stage A: 6层双向门控短卷积 LFM2-LIV (O(L))"]
    C["57维 v1.1 条件向量 (7组可留空条件 + Keycount)"] -->|"Zero-Init FiLM"| B
    C -->|"Zero-Init FiLM"| E["Stage A 密集预测头: Onset / Density / SV / Beat&Downbeat / Local Diff"]
    B --> D["16x 降采样 -> 2层稀疏 RoPE-GQA 全局注意力 -> 门控融合"]
    D --> E
    E -->|"Beat This! 或原生节拍头推导红线 + 多红线吸附"| F["稀疏事件流 t_1..t_N (物理间隔 dt_sec & 拍间隔 dt_beats)"]
    D -->|"多尺度前瞻窗口 (0, +50ms, +150ms, +400ms)"| G["Stage B: CfC_0 -> CausalEventGQA (RoPE+KV-Cache) -> CfC_1"]
    F --> G
    G --> H["4头 CausalMotifAttention + 跨键位列分解 AR 头 + 硬状态机 Mask"]
    H --> I["100% 合法 .osu v14 谱面 (Tap / LN / 多红线 / SV)"]
```

### 架构设计要点
1. **连续时间手部动力学（`ncps.torch.CfC` + `timespans`）**：与固定步长的离散序列模型不同，Stage B 沿着稀疏事件时间轴推进，直接向 `CfC(mixed_memory=True)` 传入真实物理间隔 $\Delta t_i$（`dt_sec`）与拍数间隔 `dt_beats`，显式建模交互/连打下的手指衰减与恢复节奏。
2. **线性复杂度音频编码 + 全局段落注意力（LFM2 混合范式）**：3–6 分钟歌曲在 100Hz 下可达 $18{,}000\text{–}36{,}000$ 帧，Stage A 先以 6 层膨胀率 `[1, 2, 4, 8, 16, 32]` 的双向门控深度可分离卷积覆盖 $\pm 3.5\text{s}$ 局部上下文，再经 `16×` 池化用 2 层稀疏 RoPE-GQA 获取整曲段落结构，无需任何自定义 CUDA 扩展。
3. **Stage B 交错因果 Attention + 多头母题检索**：
   - **近距对称对齐**：在两层 `CfC` 之间插入 1 层带 RoPE 与增量 KV-Cache 的 `CausalEventGQABlock`，补足近 `1～32` 步内的对称阶梯、折返与长条起止呼应；
   - **跨段落母题复用**：之后通过 4 头 `CausalMotifAttention`（`top_k=8, min_gap=16`）检索历史上声学相似段落的排键模板。
4. **跨键数统一 + 硬状态机保证 0 坏谱**：`IntraStepLaneARHead` 结合可学习列嵌入与相对列坐标顺序生成同一时刻的 $K$ 列动作，并在 logits 输出与采样前强制施加确定性 LN 状态机 Mask（`[EMPTY, TAP, LN_HEAD, LN_TAIL]`），从数学上杜绝同列重叠、悬空尾判或未闭合长条。

### 模型预设配置

| 配置 | 输入特征维度 | `D_model` / `D_cfc` | Stage A | Stage B | 总参数量 |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `configs/model_4k_base.yaml` | `128`（混合音频） | `288` / `288` | 6 Conv + 2 GQA | 2 CfC + 1 CausalGQA + 4H Motif | **`11,831,962`** |
| `configs/model_4k_stems.yaml` | `192`（混合 + 4-Stem） | `288` / `288` | 6 Conv + 2 GQA | 2 CfC + 1 CausalGQA + 4H Motif | **`11,850,394`** |
| `configs/model_7k_base.yaml` | `128`（混合音频） | `384` / `352` | 6 Conv + 2 GQA | 2 CfC + 1 CausalGQA + 4H Motif | **`19,548,490`** |

---

## 特征工程、条件控制与自动 Timing (Protocol v1.1)

### 1. 100Hz 声学特征与可选 4-Stem 分音轨
所有音频统一重采样至 `24000 Hz`、`hop_length=240`（精确对齐 `10.0 ms / frame`），支持无损 `fp16` 与逐通道 `int8` 量化存储：
- **基础混合特征（`128` 维）**：`80` 维 Log-Mel 频谱（`20 Hz – 11 kHz`） + `24` 维 12-TET 半音谐波带 + `24` 维正向一阶瞬态通量。
- **可选 4-Stem 分音轨特征（`+64` 维 → 共 `192` 维）**：通过 Demucs `htdemucs` 分离 `drums`、`bass`、`vocals`、`other` 四个音轨，每轨提取 `8` 维 Log-Mel + `8` 维正向瞬态通量，辅助模型区分鼓点踩音与人声/贝斯旋律线。

### 2. 57 维全可选条件向量（支持任意留空 `auto`）
条件向量拆分为 **7 个独立条件组**，每组末尾带有 `has_*` 存在标志位；训练期启用 `Condition Dropout (p=0.2)`，使推理时除音频与 `--keycount` 外所有风格参数均可留空自动推断：

| 维度区间 | 条件组 | 含义与对齐来源 |
| :--- | :--- | :--- |
| `[0:2]` | `sr` | 目标星级（`star_rating / 10.0`）+ `has_sr` |
| `[2:5]` | `dan` | 连续段位滑条（`dan_numeric / 20.0`）、`dan_is_ln`（基于 `osumania_map_analyser` Mixed 估计）+ `has_dan` |
| `[5:11]` | `ln` | `ln_ratio`、4 维模式独热（`RC` / `HB` / `Mix` / `LN`）+ `has_ln` |
| `[11:46]` | `pattern` | 与 `osumania_map_analyser` 1:1 对齐的 6 大类 + 28 细分键型分布 + `has_pattern` |
| `[46:50]` | `sv` | 变速强度 3 分类（`none` / `subtle` / `dynamic`）+ `has_sv` |
| `[50:53]` | `density` | 平均每秒物量（`nps / 30.0`）、多押密集度 `chord_density` + `has_density` |
| `[53:57]` | `trait` | 特殊风格标记（`tournament`、`ln_practice`、`vibro_or_sv`）+ `has_trait` |

### 3. 自动 Timing 与多红线吸附
推理支持 `--timing-mode {auto, beat_this, native, manual}`：
- `auto`（默认）：当未手动指定 `--bpm` 时，优先调用 **`Beat This!`**（`beat_this.inference.File2Beats`）推导完整动态红线与拍号 `meter`；若未安装 `beat_this`，无缝回退至 Stage A 原生预测的 **`beat_logits` / `downbeat_logits`**。
- 生成的音符时间戳支持按局部有效红线分拍网格吸附（`snap_timestamps_to_timing_points`），并据此精确计算跨变速段落的 `dt_beats` 喂入 Stage B 解码器。

---

## 训练目标、增强与高效调度

### 多任务联合损失 (`configs/train_colab_l4.yaml`)

| 监督信号 | 损失函数 | 默认权重 | 说明 |
| :--- | :--- | :---: | :--- |
| `onset` | Soft Binary Focal Loss ($\gamma=2.0, \alpha=0.75$) | `1.5` | 100Hz 帧级踩点概率预测 |
| `onset_count` | Smooth L1（2 秒滑窗均值） | `0.3` | 约束中尺度物量节奏总密度 |
| `density` | Masked Smooth L1 | `0.5` | 100Hz 同时押密度曲线 |
| `sv` | Masked Smooth L1 | `0.25` | 100Hz 连续对数变速曲线 $\log(\text{SV})$ |
| `beat` / `downbeat` | Soft Binary Focal Loss | `0.5` / `0.5` | 100Hz 节拍与小节重拍原生对齐 |
| `local_diff` | Masked Smooth L1 | `0.3` | 对齐 `osumania_map_analyser` 1Hz 难度曲线 (`diff / 20.0`) |
| `lane` | 合法性掩码标签平滑 CE (`ls=0.08`) | `1.0` | 状态机掩码后交叉熵（`EMPTY=0.35, TAP=1.0, LN_HEAD=1.15, LN_TAIL=1.35`） |

### 关键训练机制
- **长度分桶动态批采样（`LengthBucketBatchSampler`）**：每轮对序列长度施加 $\pm 15\%$ 随机抖动后分桶，并在全局彻底打乱 batch 顺序，大幅降低长短歌混排导致的无效 padding 与计算开销。
- **数据增强**：左右对称镜像翻转（`p=0.5`）、速率拉伸（`0.90×–1.15×`，自动重算星级/NPS 并清零非线性段位标签）、帧级时间微抖动（`±1` 帧）、SpecAugment 频带遮罩、Condition Dropout。
- **稳定性与断点续训**：`bf16` 混合精度下自动保持 `CfC` `fp32` 数值稳定，搭配 `ModelEMA (0.999)`、Scheduled Sampling 线性斜坡，以及基于 `.tmp` 原子替换的 `last.pt` / `best.pt` 每轮断点保存。

---

## 数据清洗与预设管线

仓库提供从本地 `osu!lazer` 库直连清洗到云端协同训练的完整工具链：
- **只读索引（`tools/lazer_index`）**：基于 .NET 8 直接读取 `osu!lazer` 的 `client.realm` 并映射至散列音频/谱面文件（不破坏本地库）。
- **多线程谱面打标（`tools/mma_bridge/analyze_batch.mjs`）**：通过 Node.js `worker_threads` 并发调用 `LeoBlackMT/osumania_map_analyser`，一次性提取段位、6+28 细分键型、SV 量与 `withGraph: true` 1Hz 难度曲线。
- **默认 4K 筛选规则**：
  - 状态包含 `Ranked` / `Approved` / `Qualified` / `Loved` / `Graveyard` / `Unsubmitted`（`Status == -3`）；
  - 自动排除 Dan 考核包与非目标练习包，白名单保留 **Beajek LN 练习包** 与识别出的 **赛图（`tournament`）** 标签；
  - 星级 `2.5–9.5`（当 `ln_ratio > 0.5` 时放宽上限至 `< 11.0`），时长 `30–360s`，有效音符 `>= 50`。

### 两种数据准备方式
1. **本地直接构建训练分片**：
   ```bash
   python scripts/clean_lazer_4k.py --lazer-dir <osu_lazer_dir> --out-dir <shards_dir> --with-stems
   ```
2. **本地筛选打包 + 云端 GPU 断点分轨与训练**：
   ```bash
   # 本地筛选、MMA 打标并按 core 优先策略打包为 ~2GB .tar
   python scripts/pack_for_colab.py --lazer-dir <osu_lazer_dir> --out-dir <pack_dir> --max-pack-gb 2.0

   # 云端断线续传解包 + Demucs 4-Stem + int8 分片落盘（也可直接运行 notebooks/pipeline_colab_l4.ipynb）
   python scripts/build_shards_colab.py --packs-dir <pack_dir> --out-dir <shards_dir> --with-stems --audio-storage int8
   ```

---

## 快速开始

### 1. 环境安装与单元测试
支持 **Python `>= 3.10`**（本地推荐 `uv` + Python `3.12`，兼容 Colab Python `3.13`）：

```bash
uv venv --python 3.12
# Windows PowerShell: .venv\Scripts\activate
# Linux / macOS:     source .venv/bin/activate
uv pip install -e ".[dev]"
pytest -v
```

### 2. 谱面推理生成

```bash
# 全自动模式：自动提取特征，仅指定 4K 与目标星级（BPM/Timing、风格与键型全部自动推导）
liquid-mania-gen \
  --audio path/to/song.mp3 \
  --checkpoint checkpoints/best.pt \
  --output generated_4k.osu \
  --keycount 4 \
  --star-rating 5.2
```

```bash
# 精细控制模式：指定模型配置、段位滑条、细分键型混合权重与 Timing 模式
liquid-mania-gen \
  --audio path/to/song.ogg \
  --config configs/model_4k_stems.yaml \
  --checkpoint checkpoints/best.pt \
  --output generated_js_cj.osu \
  --keycount 4 \
  --dan 7.5 \
  --dan-track rc \
  --ln-ratio 0.15 \
  --patterns Jumpstream=0.6 Chordjacks=0.4 \
  --sv-mode subtle \
  --timing-mode auto \
  --temperature 0.85
```

<details>
<summary>常用推理参数速查（除 --audio 与 --keycount 外均可省略）</summary>

| 参数 | 说明 | 默认值 |
| :--- | :--- | :--- |
| `--star-rating` | 目标星级 | `None`（自动） |
| `--dan` / `--dan-track {rc,ln}` | 连续段位值及常规/LN 赛道 | `None`（自动） |
| `--ln-ratio` / `--mode {rc,hb,mix,ln}` | 长条比例 `[0,1]` 与模式标签 | `None`（自动） |
| `--patterns` | 6 大类或 28 细分键型及权重（如 `Jumpstream=0.7`） | `None`（自动） |
| `--sv-mode {none,subtle,dynamic}` | 绿线变速强度 | `None`（自动） |
| `--nps` / `--chord-density` | 目标每秒物量与多押率 | `None`（自动） |
| `--trait {tournament,ln_practice,vibro_or_sv}` | 特殊风格标签（可多选） | `None`（自动） |
| `--timing-mode {auto,beat_this,native,manual}` | 红线估计策略（指定 `--bpm` 时自动切换 `manual`） | `auto` |
| `--bpm` / `--offset-ms` / `--snap-divisor` | 手动 BPM、首拍偏移与节拍细分吸附（`0` 禁用吸附） | `None` / `0.0` / `4` |
| `--onset-threshold` / `--temperature` | Stage A 踩点阈值与 Stage B 采样温度（`0` 贪心） | `0.35` / `0.9` |

</details>

---

## 项目结构

```text
liquid-mania/
├── configs/
│   ├── model_4k_base.yaml               # 128维混合音频 4K 配置 (~11.83M 参数)
│   ├── model_4k_stems.yaml              # 192维 4-Stem 分音轨 4K 配置 (~11.85M 参数)
│   ├── model_7k_base.yaml               # 7K 扩展配置 (~19.55M 参数)
│   └── train_colab_l4.yaml              # bf16 / EMA / Scheduled Sampling / 8项损失权重配置
├── docs/
│   ├── PROTOCOL.md                      # Protocol v1.1 张量格式、状态机与 .osu 规范
│   └── ARCHITECTURE.md                  # Hybrid Liquid-ManiaNet 数学设计与模块维度流
├── notebooks/
│   ├── pipeline_colab_l4.ipynb          # 一键串行 Colab L4（预处理 → 训练 → 自动注销释放）
│   ├── preprocess_stems_colab_l4.ipynb  # 仅 Stage 1 断点分轨提特征
│   └── train_colab_l4.ipynb             # 仅 Stage 2 训练
├── scripts/
│   ├── clean_lazer_4k.py                # 本地直接清洗建分片脚本
│   ├── pack_for_colab.py                # 本地筛选、MMA打标并打 core-first .tar 上传包
│   ├── upload_packs_drive.py            # 多线程可断点续传 .tar 上传工具
│   └── build_shards_colab.py            # 从 .tar 包断点生成 4-Stem/int8 分片
├── tools/
│   ├── lazer_index/                     # .NET 8 只读 osu!lazer client.realm 索引器
│   └── mma_bridge/                      # Node.js 多线程 LeoBlackMT/osumania_map_analyser 桥接
├── src/liquid_mania/
│   ├── config.py                        # YAML 与 Dataclass 配置加载
│   ├── protocol/                        # .osu 解析序列化、状态机、v1.1 条件、音频/Stem、Timing 原语
│   ├── data/                            # int8/fp16 分片读写、长度分桶采样与增强 DataLoader
│   ├── model/                           # FiLM、LFM2 编码器、Stage A 头、CfC+GQA+Motif 解码器
│   ├── training/                        # 联合损失与 bf16/EMA 训练器
│   └── inference/                       # Timing 策略解析与 liquid-mania-gen CLI
└── tests/                               # 协议、状态机、前反向、KV-Cache等价性、分桶与Timing单测 (27项)
```

## 参考、集成与借鉴

### 直接集成与桥接项目
- [mlech26l/ncps](https://github.com/mlech26l/ncps) — Closed-form Continuous-time Neural Networks (`CfC`)
- [LeoBlackMT/osumania_map_analyser](https://github.com/LeoBlackMT/osumania_map_analyser) — 4K 段位估计（Mixed 算法）、6+28 细分键型分布与 1Hz 难度图谱
- [facebookresearch/demucs](https://github.com/facebookresearch/demucs) — `htdemucs` 4 音轨音频分离
- [CPJKU/beat_this](https://github.com/CPJKU/beat_this) — 高精度音乐节拍与重拍跟踪（自动动态红线生成）

### 架构与训练设计借鉴
- **Liquid AI `LFM2`** — 双向门控短卷积 + 稀疏 RoPE-GQA 的混合线性序列编码主干设计
- [OliBomby/Mapperatorinator](https://github.com/OliBomby/Mapperatorinator) & [gyataro/osuT5](https://github.com/gyataro/osuT5) — 独立 Timing 预测/吸附联动、可留空条件 Dropout 与速率拉伸增强思路
- [Keytoyze/Mug-Diffusion](https://github.com/Keytoyze/Mug-Diffusion) & [OliBomby/osu-diffusion](https://github.com/OliBomby/osu-diffusion) — Mania 连续时间/多轨表征与窗口密度对齐参考
- [chrisdonahue/ddc](https://github.com/chrisdonahue/ddc) — 两阶段 Onset 检测与排键解耦，以及高斯软核 Onset 监督范式
- [ppy/osu](https://github.com/ppy/osu) — `.osu v14` 谱面标准及 `osu!lazer` `client.realm` 只读数据模型规范
