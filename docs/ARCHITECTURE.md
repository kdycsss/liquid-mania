# Hybrid Liquid-ManiaNet v1.0 Architecture Specification

本文档阐述 `Hybrid Liquid-ManiaNet` 的数学动机、每一层的张量维度流转、训练损失设计及 Google Colab Pro L4 (24GB, `bf16`) 上的工程优化策略。

---

## 1. 为什么采用「混合液态架构」而非纯 LTC 或纯 Transformer？

1. **纯 LTC（ODE 求解器）不能用于谱面训练**：需要多步数值积分，GPU 无法跨时间步并行，训练慢 1–2 个数量级。
2. **整曲高帧率不能直接跑全量 CfC**：3 分钟音频在 100Hz 下为 $T = 18000$ 帧，如果每一帧都跑非线性递推，会退化为串行循环。
3. **纯 Transformer 的痛点**：对 18,000 帧音频做全注意力复杂度 $O(T^2)$ 显存爆炸（必须切小窗，导致段落割裂）；且离散 Token 模型把时间量化到 10ms 网格后，面对连续变速 BPM 与任意连音缺乏物理时间流逝先验。

**最优解 = LFM2 混合思想 × 事件驱动 CfC**：
* **Stage A（100Hz 密集音频编码器）**：采用类似 Liquid AI `LFM2` 的 **双向门控短卷积（Gated Short Conv / LIV）** 以 $O(T)$ 线性复杂度扫描整曲，再通过 **16× 池化降采样 + 2 层稀疏 RoPE-GQA** 获取全局曲式结构（仅约 1,100 个全局 Token，显存微乎其微）。
* **Stage B（稀疏事件排键解码器）**：一首歌只包含约 $800 \sim 2500$ 个落键事件。在此稀疏事件流上运行真正的 **`ncps.torch.CfC(mixed_memory=True)`**，并将真实物理时间间隔 $\Delta t_i$（`timespans`）传入闭式连续时间解，直接建模**手指状态衰减与恢复动力学**。

---

## 2. 模块逐层设计与张量流

### 2.1 条件编码与 FiLM 零增量时间常数调制 (`conditioning.py`)
* 输入：`cond_vec (B, 57)`（含 7 组可留空条件及存在掩码）+ `keycount (B,)`。
* 训练期启用 `Condition Dropout`（`p = 0.2`），使推理时任意条件留空均可退化为 `auto`。
* `ConditionEncoder` 输出 `cond_emb (B, D_cond)`（默认 `D_cond = 128`）。
* 在编码器的每一个 Conv Block 和 Onset Head 中，通过 **Zero-Initialized FiLM** 生成 $(\gamma, \beta)$ 并作用于特征：
  $$y = x \odot (1 + \gamma) + \beta$$
  初始化时 $\gamma \approx 0, \beta \approx 0$，保证训练初期恒等映射稳定收敛。当条件为高星/高 NPS 时，FiLM 自动收紧门控响应尺度（等价于压缩有效时间常数 $\tau$）。

### 2.2 混合液态音频编码器 (`encoder.py`)
给定输入 `audio_feat (B, T, 128)`（`T` 帧，100Hz）：
1. **Stem**：`Linear(128 -> D_model)` + `DepthwiseConv1d(k=5)` + `RMSNorm`（默认 `D_model = 256`）。
2. **6 层双向扩张门控短卷积块 (`GatedShortConvBlock`)**：
   * 扩张率 `dilations = [1, 2, 4, 8, 16, 32]`（感受野覆盖 $\pm 3.5\text{ s}$ 乐句级上下文）；
   * 内部结构：`RMSNorm -> FiLM -> Linear(D -> 2D) -> SiLU 门控 -> Bidirectional Depthwise Conv1d(k=5, dilation=d) -> Linear(D -> D) -> 残差`，再接 `RMSNorm -> SwiGLU -> 残差`。
   * 注：双向卷积让音频编码器同时拥有**过去声学历史**和**未来前瞻上下文**。
3. **16× 降采样稀疏 RoPE-GQA 全局注意力 (`SparseGQABlock`)**：
   * 平均池化 `stride=16`（100Hz → 6.25Hz），3 分钟曲目缩短至 ~1,125 帧；
   * 经过 2 层带 **RoPE（旋转位置编码）** 的 Grouped-Query Attention（`heads=8, kv_heads=2`）；
   * 线性插值上采样回 `(B, T, D_model)`，通过可学习门控与局部特征融合：`enc_out (B, T, D_model)`。

### 2.3 Stage A 密集踩点、节拍对齐、局部难度与连续 SV 头 (`onset_head.py`)
基于 `enc_out (B, T, D_model)` + FiLM 条件：
* `onset_logits (B, T)`：100Hz 踩点对数概率；
* `density_pred (B, T)`：100Hz 预期同时按键密度；
* `sv_pred (B, T)`：100Hz 连续对数变速曲线 $\log(\text{SV})$（发挥连续信号回归优势，无需离散 SV Token）；
* `beat_logits / downbeat_logits (B, T)`：100Hz 原生节拍 / 小节重拍对齐预测，推理时作为 Beat This! 的免外挂原生 Timing 兜底；
* `local_diff_pred (B, T)`：100Hz 局部难度曲线，与 `osumania_map_analyser` 逐秒难度图谱统一。

### 2.4 Stage B 事件驱动 CfC 排键解码器 (`cfc_decoder.py`)

#### (1) 多尺度前瞻声学抽取
在每个事件时间点 $t_i$（对应帧 `frame_idx[i]`），从 `enc_out` 抽取 4 个偏移量 `[0, +5, +15, +40]` 帧（即当前时刻 + 50ms + 150ms + 400ms 前瞻）的声学表示并投影融合，使解码器排键时“未雨绸缪”。

#### (2) 闭式连续时间与交错因果 Attention 主干 (`CfC -> CausalEventGQA -> CfC`)
* 输入特征拼接：`[audio_ctx, prev_lane_emb, active_ln_mask, ln_held_sec, dt_beats_emb, cond_emb]`，投影到 `D_cfc = 288`；
* **Jamba / LFM2 式交错混合架构**：`CfC_0 (mixed_memory=True)` → **1 层 `CausalEventGQABlock`（RoPE + SwiGLU + KV-Cache）** → `CfC_1`；
* **核心物理输入**：`timespans=dt_sec.unsqueeze(-1)` 让 `CfC` 按物理时间衰减/恢复手部状态，而中间交错的 `CausalEventGQA` 在最近 `1～32+` 步内显式对齐小节对称阶梯、折返与长条呼应。

#### (3) 多头因果母题检索 Cross-Attention (`CausalMotifAttention`)
* 在交错主干之后运行 **多头 (`n_heads=4`) Top-$k$**（`k=8`, `min_gap=16`）因果母题检索；
* 用不同注意力头从历史段落同时检索相似乐句与结构呼应，推理时与 `CausalEventGQA` 的 KV-Cache 一同以 $O(N)$ 增量方式前推。

#### (4) 跨键数泛化的列分解 AR 头 + 硬状态机 Mask (`IntraStepLaneARHead`)
* 对每个事件步 $i$，内部按列 $k = 0 \dots K-1$ 顺序生成（同一事件步内左键与右键协同配合，避免随机多押撞手）：
  * 使用可学习列嵌入 + 相对列坐标 $k / \max(K - 1, 1)$，使同一套模型可同时训练/推理 4K、6K、7K 等任意键数；
  * 用一个极轻量的列级 GRU（`D_lane = 64`，仅跑 $K$ 步，训练期可在 `(B*N)` 维度完全并行）依次预测第 $k$ 列的 4 分类 logits `[EMPTY, TAP, LN_HEAD, LN_TAIL]`；
  * **硬状态机 Mask**：输出前立刻调用 `apply_legality_mask(logits, active_ln_mask)` 将非法状态设为 `-1e9`，从数学上保证 **0 重叠、0 悬空尾判**。

---

## 3. 参数量与 Colab L4 资源预算

| 配置 | `D_model` | `D_cfc` | 编码器层数 | 总参数量 | Colab L4 (`bf16`) 单步显存 (B=8, T=12000) |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `model_4k_base.yaml` | `256` | `256` | 6 Conv + 2 GQA | **~11M–15M** | ~4–6 GB（远低于 L4 24GB 上限） |
| `model_7k_base.yaml` | `320` | `320` | 6 Conv + 2 GQA | **~18M–24M** | ~6–9 GB |

---

## 4. 训练损失与数据增强

1. **多任务联合损失**：
   $$\mathcal{L} = \lambda_{\text{onset}} \mathcal{L}_{\text{Focal}}(\text{onset}) + \lambda_{\text{cnt}} \mathcal{L}_{\text{SmoothL1}}(\text{win\_cnt}) + \lambda_{\text{dens}} \mathcal{L}_{\text{SmoothL1}}(\text{density}) + \lambda_{\text{sv}} \mathcal{L}_{\text{SmoothL1}}(\text{sv}) + \lambda_{\text{beat}} \mathcal{L}_{\text{Focal}}(\text{beat}) + \lambda_{\text{db}} \mathcal{L}_{\text{Focal}}(\text{downbeat}) + \lambda_{\text{diff}} \mathcal{L}_{\text{SmoothL1}}(\text{local\_diff}) + \lambda_{\text{lane}} \mathcal{L}_{\text{CE}}^{\text{masked}}(\text{lane\_states})$$
   * `onset` / `beat` / `downbeat` 采用软标签 Binary Focal Loss（$\gamma = 2.0, \alpha = 0.75$），解决 100Hz 序列正负样本极度不平衡问题。
   * `lane_states` 在合法动作掩码后计算加权 CrossEntropy（`EMPTY` 权重可略降如 `0.35`，`TAP / LN_HEAD / LN_TAIL` 为 `1.0`），防止多押稀疏时模型偷懒全猜 `EMPTY`。
2. **零成本镜像增强（Mirror Augmentation）**：
   训练期对每条样本以 $p = 0.5$ 概率翻转列序 $k \mapsto K - 1 - k$（同步翻转 `lane_states`, `active_ln_mask`, `ln_held_sec`），直接将有效训练样本翻倍并消除左右手惯用偏置。
3. **Colab Pro 200 CU/月 最佳实践**：
   * 仅选 **L4 (`bf16`)**，避免 A100（单位时间 CU 消耗是 L4 的 4–5 倍）；
   * 数据拷贝至 `/content/shards` 本地盘训练；
   * 每 `N` 个 Epoch 将 `last.pt` 与 `best.pt` 增量同步回 Google Drive，防止 Colab 断连丢失进度。
