# Liquid-Mania: Hybrid Liquid Neural Network osu!mania Beatmap Generator

基于 **混合液态神经网络 (Hybrid Liquid Neural Network)** 的端到端 **osu!mania** 谱面生成器，针对 **本地数据清洗 + Google Colab Pro L4 (24GB, 200 CU/月)** 工作流深度优化。

## 核心架构 (`Hybrid Liquid-ManiaNet`)

```mermaid
flowchart TD
    A["100Hz 声学特征 (fp16, 128维: 80 Log-Mel + 24 半音谐波 + 24 瞬态通量)"] --> B["LFM2 风格门控深度卷积编码块 (Bi-Directional, O(L))"]
    C["全局条件 (Keycount / SR / NPS / LN比例 / 6维风格)"] -->|"FiLM 零增量调制"| B
    B --> D["16x 降采样 -> 2层稀疏 RoPE-GQA 全局注意力 -> 上采样融合"]
    D --> E["Stage A 密集预测头: 100Hz Onset 概率 + 密度 + 连续 SV 曲线"]
    E -->|"峰值提取 + 可选 BPM 网格对齐"| F["稀疏事件时间轴 t_1..t_N 与真实间隔 dt_sec"]
    D -->|"多尺度前瞻窗口特征 (0, +50ms, +150ms, +400ms)"| G["Stage B 核心 LNN: 堆叠 ncps.CfC (mixed_memory=True, 显式输入 timespans=dt_sec)"]
    F --> G
    G --> H["因果母题检索 Cross-Attention + 跨键位列分解 AR 头 + 硬状态机 Mask"]
    H --> I["100% 合法 .osu v14 谱面 (Notes + LNs + SV)"]
```

### 为什么选择 Hybrid LNN？
1. **显式连续时间动力学 (`CfC` + `timespans`)**：与固定离散步长（$\Delta t = 1$）的 LSTM/Transformer 不同，Stage B 的 `ncps.CfC` 直接接收相邻音符的真实物理时间差 $\Delta t_i$（秒）与拍数差 $\Delta b_i$，天然建模“手指冷却与恢复动力学”，在高速交互、变速 BPM、三连音/多连音下无需硬套固定帧网格。
2. **整曲线性复杂度编码 + 稀疏全局注意力**：借鉴 Liquid AI `LFM2` 混合范式，底层用纯 PyTorch 可并行的**门控短卷积（Gated Short Conv / LIV Block）**线性扫描整首 3–5 分钟曲目，高层降采样 16× 后仅用 2 层 **RoPE-GQA** 捕捉副歌/主歌跨段落呼应，无需编译任何冷门 CUDA 扩展。
3. **跨键数统一 + 硬状态机保证 0 坏谱**：通过列分解自回归输出头（Intra-Step Column AR）+ 确定性 LN 状态机 Mask，保证生成的 `.osu` 绝无同列重叠、悬空尾判或未闭合长条，天然支持 4K/6K/7K/9K+ 扩展。

---

## 项目结构

```text
liquid-mania/
├── configs/
│   ├── model_4k_base.yaml       # ~11M 参数 4K 甜点配置 (128维混合音频, 57维v1.1条件)
│   ├── model_4k_stems.yaml      # 可选 4-Stem 分音轨配置 (192维: 128混合 + 64分轨)
│   ├── model_7k_base.yaml       # 7K 扩展配置
│   └── train_colab_l4.yaml      # Colab Pro L4 bf16/EMA/Scheduled-Sampling 训练配置
├── docs/
│   ├── PROTOCOL.md              # Protocol v1.1: 100Hz int8/fp16特征、57维可留空条件与合法性协议
│   └── ARCHITECTURE.md          # Hybrid Liquid-ManiaNet v1.0 数学原理与张量维度规范
├── notebooks/
│   ├── preprocess_stems_colab_l4.ipynb  # Colab Pro L4 断线续传 4-Stem 分音轨提特征笔记本
│   └── train_colab_l4.ipynb             # Google Colab Pro L4 一键挂载/拷贝分片/bf16 训练笔记本
├── scripts/
│   ├── pack_for_colab.py        # 本地筛选、MMA打标并打包成 core 优先的 ~2GB .tar 上传包
│   ├── build_shards_colab.py    # Colab 端断线续传解包 + Demucs 4-Stem + int8 分片生成脚本
│   └── clean_lazer_4k.py        # 本地直接清洗打包 4K int8/fp16 分片脚本
├── tools/
│   ├── lazer_index/             # .NET 8 只读 client.realm 索引器
│   └── mma_bridge/              # Node.js 无头桥接 LeoBlackMT/osumania_map_analyser (段位+28键型)
├── src/liquid_mania/
│   ├── config.py                # YAML & Dataclass 配置系统
│   ├── protocol/                # .osu v14 解析/序列化、状态机 Mask、v1.1 条件向量、100Hz 音频/Stem 特征
│   ├── data/                    # 按曲目分组的 int8/fp16 分片读写与时间拉伸/SpecAugment DataLoader
│   ├── model/                   # FiLM、LFM2 风格编码器、Onset/SV 头、CfC 解码器与主模型
│   ├── training/                # 合法性掩码平滑CE、窗口计数对齐、EMA 与 Scheduled Sampling Trainer
│   └── inference/               # CLI 推理脚本 (`liquid-mania-gen`, 所有风格/段位参数支持留空 auto)
└── tests/                       # 协议往返、状态机、前反向梯度、清洗管线与 EMA/增强测试
```

---

## 本地环境安装（推荐 `uv` + Python 3.12）

> PyTorch 与 `ncps` 需要 Python `>=3.10,<3.13`（请勿使用 Python 3.14）。

```powershell
uv venv --python 3.12
.venv\Scripts\activate
uv pip install -e ".[dev]"
pytest -v
```

---

## 推理生成示例

```bash
liquid-mania-gen \
  --audio path/to/song.mp3 \
  --checkpoint checkpoints/best.pt \
  --output generated_4k.osu \
  --keycount 4 \
  --star-rating 4.8 \
  --ln-ratio 0.25
```

---

## 开发路线图

- [x] **Phase 1：Protocol v1.1 与 Hybrid Liquid-ManiaNet 架构定稿 + 单元测试通过**
- [x] **Phase 2：本地 `pack_for_colab.py`（核心筛选 + MMA 打标 + 2GB `.tar` 打包）与 Colab L4 断线续传 4-Stem 管线就绪**
- [ ] **Phase 3：上传 `.tar` 至 Google Drive → Colab L4 运行 `preprocess_stems_colab_l4.ipynb` → `train_colab_l4.ipynb` 预训练**
