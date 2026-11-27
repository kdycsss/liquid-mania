# Liquid-Mania Data, Feature, Event & Serialization Protocol v1.1

本协议定义了从原始 `osu!lazer` / `.osu (v14)` 谱面与音频到模型张量、分片存储以及推理导出 `.osu` 的全链路严格契约。所有编码、清洗、训练与推理代码必须严格遵守本协议，确保零格式漂移与 100% 谱面合法性。

---

## 1. 音频特征协议 (`AudioFeatureTensor`)

为了避免在 Colab 训练时实时解码 MP3/OGG 产生严重的 Drive IO 与 CPU 瓶颈，所有音频必须在本地预提取为固定 **100.0 Hz**（`10.0 ms / frame`）的声学张量，并支持 **per-channel `int8` 量化存储**（体积减半、加载反量化误差 `< 1%`）或无损 `float16` 存储：

| 参数 | 规范值 | 说明 |
| :--- | :--- | :--- |
| 采样率 `sample_rate` | `24000 Hz` | 单声道混音（多声道均值降维） |
| 帧移 `hop_length` | `240` 采样点 | 精确对应 `240 / 24000 = 0.010 s`（`100.0 Hz`） |
| 窗长 `n_fft` | `1024` | Hann 窗，中心填充 `center=True` |
| 总通道数 `D_audio` | **`128`** | 落盘支持 `int8` (`audio_feat_i8 + scale + zero`) 或 `float16` |

128 维通道构成（全部基于纯 PyTorch + `torchaudio` 计算，不依赖 `librosa`）：
1. **Channels `[0:80]` — Log-Mel 频谱（80 维）**：`f_min = 20 Hz`，`f_max = 11000 Hz`，取 $\log(\text{clamp}(\text{mel}, 10^{-5}))$，负责刻画感知响度与音色轮廓。
2. **Channels `[80:104]` — 半音谐波带（24 维）**：基于 65.41 Hz（C2）至 2093.00 Hz（C7）共 60 个半音（12-TET）构造纯 PyTorch 三角滤波器组作用在功率谱上，按八度折叠为 12 个音名并拆分为低/高频两段（$12 \times 2 = 24$ 维），取对数能量。用于辅助模型分辨音高走向（排阶梯 / 旋律线）。
3. **Channels `[104:128]` — 正向一阶时间通量（24 维）**：将 80 维 Log-Mel 均分聚合为 24 个子频带后计算相邻帧正向差分 $\text{ReLU}(x_t - x_{t-1})$（第 0 帧置 0）。专门强化鼓点瞬态与切音起始点。

> **时间换算约定**：毫秒时间戳 $t_{\text{ms}}$ 与帧索引 $f$ 的映射为：
> $$f = \text{clamp}\bigl(\text{round}(t_{\text{ms}} / 10.0),\; 0,\; T - 1\bigr)$$

---

## 2. 全局条件向量 (`ConditionVector`, `D_cond = 57`)

Protocol v1.1 去除 MSD 与年代参数，将条件向量扩展为 **7 个可独立留空（`auto`）的条件组**，共 `57` 维（每组末尾均带 `has_*` 存在掩码位，训练期配合 Condition Dropout）：

| 切片范围 | 条件组 | 维度构成 | 说明与数据源 |
| :--- | :--- | :---: | :--- |
| `[0:2]` | `sr` | `osu_sr / 10.0`, `has_sr` | 目标星级（`client.realm` 官方 `StarRating`） |
| `[2:5]` | `dan` | `dan_numeric / 20.0`, `dan_is_ln`, `has_dan` | 连续段位滑条（`osumania_map_analyser` `runMixedEstimatorFromText`） |
| `[5:11]` | `ln` | `ln_ratio`, `mode_4d (RC/HB/Mix/LN)`, `has_ln` | 长条比例与模式标签 |
| `[11:46]` | `pattern` | `core_6d`, `subtype_28d (17 RC + 11 LN)`, `has_pattern` | 与 `osumania_map_analyser` `js/patterns/` 1:1 对齐的 6 大类与 28 细分键型 |
| `[46:50]` | `sv` | `sv_mode_3d (none/subtle/dynamic)`, `has_sv` | 变速强度 |
| `[50:53]` | `density` | `nps / 30.0`, `chord_density`, `has_density` | 平均每秒物量与多押密集度 |
| `[53:57]` | `trait` | `trait_3d (tournament/ln_practice/vibro_or_sv)`, `has_trait` | 赛图、LN 专项练习与高特质标记 |

---

## 3. 稀疏事件序列 (`EventSequence`)

Stage B（事件驱动 `CfC` 解码器）不在 100Hz 密集帧上空转，而是沿着谱面真实发生动作的稀疏事件时间轴 $\{t_0, t_1, \dots, t_{N-1}\}$ 推进：

1. **事件时间点提取**：取所有普通音符起始时间 $t_{\text{start}}$、长条头时间 $t_{\text{start}}$ 以及长条尾时间 $t_{\text{end}}$ 的有序并集；若相邻事件间距 $< 1\text{ ms}$，归并为同一个 `int32` 毫秒时间点。
2. **序列张量定义**（单张谱面长度 $N$，键数 $K$）：

| 字段 | dtype | Shape | 语义与公式 |
| :--- | :--- | :--- | :--- |
| `timestamps_ms` | `int32` | `(N,)` | 严格递增的事件绝对时间戳（毫秒） |
| `frame_idx` | `int32` | `(N,)` | 对应 100Hz 音频特征的帧索引 |
| `dt_sec` | `float32` | `(N,)` | 物理时间间隔（秒），直接作为 `ncps.CfC` 的 `timespans`：<br>`dt_sec[0] = clamp(t_0 / 1000.0, 0.005, 2.0)`<br>`dt_sec[i] = clamp((t_i - t_{i-1}) / 1000.0, 0.005, 4.0)` |
| `dt_beats` | `float32` | `(N,)` | 拍数间隔：`dt_sec[i] * (local_bpm[i] / 60.0)` |
| `lane_states` | `int64` | `(N, K)` | 各列动作：`0=EMPTY`, `1=TAP`, `2=LN_HEAD`, `3=LN_TAIL` |
| `active_ln_mask` | `float32` | `(N, K)` | **进入**第 $i$ 步前，第 $k$ 列是否正处于长条按住状态（`1.0` 或 `0.0`） |
| `ln_held_sec` | `float32` | `(N, K)` | **进入**第 $i$ 步时，第 $k$ 列当前长条已按住的持续时间（秒，clamp 到 `[0.0, 4.0]`） |

> **关键约定**：`active_ln_mask[i]` 表示**执行 `lane_states[i]` 之前**的状态。因此若第 $k$ 列在步 $i$ 出现 `LN_HEAD(2)`，则 `active_ln_mask[i, k] == 0.0`，而 `active_ln_mask[i+1, k] == 1.0`；若在步 $j$ 出现 `LN_TAIL(3)`，则 `active_ln_mask[j, k] == 1.0`，而 `active_ln_mask[j+1, k] == 0.0`。

---

## 4. 状态机合法性不变量 (`State Machine Invariants`)

在每个事件步 $i$ 和每一列 $k \in \{0, \dots, K-1\}$，允许的动作由 `active_ln_mask[i, k]` 唯一确定：

| 进入步 $i$ 时的状态 `active_ln_mask[i, k]` | 允许动作 Mask (`[EMPTY, TAP, LN_HEAD, LN_TAIL]`) | 说明 |
| :--- | :--- | :--- |
| `0.0`（未按住长条） | `[True, True, True, False]` | 禁止悬空 `LN_TAIL` |
| `1.0`（正按住长条） | `[True, False, False, True]` | 禁止在未松开时重叠 `TAP` 或新 `LN_HEAD` |

**边界与异常清洗规则**：
1. **解析期（`.osu` → `EventSequence`）**：若源谱面存在损坏的同列重叠音符（例如前一个 LN 还没结束，同列又塞了一个 Tap/LN），解析器按起始时间排序后自动裁剪或丢弃非法重叠音符，确保训练数据 **100% 满足状态机合法性**。
2. **序列末尾（`.osu` 导出）**：事件序列结束时，正常谱面应满足 `active_ln_mask` 全为 `0`。推理生成结束时若仍有未闭合的 LN，导出器自动在 `last_timestamp_ms + 100`（或音频末尾前）补全 `LN_TAIL`，确保导出 `.osu` 100% 可玩不报错。

---

## 5. Stage A 密集监督目标 (`DenseTargets`, 100Hz)

在音频长度 `T` 帧上的密集目标：

| 字段 | dtype | Shape | 构造规则 |
| :--- | :--- | :--- | :--- |
| `onset_target` | `float32` | `(T,)` | 对每个事件帧 $f_i$ 施加高斯软核 $\exp\bigl(-\frac{(t - f_i)^2}{2 \sigma^2}\bigr)$（$\sigma = 1.5$ 帧 = 15ms），多峰取逐元素 `max`，值域 $[0, 1]$ |
| `density_target` | `float32` | `(T,)` | 事件帧上的同时按键占比 $\frac{\text{count}(s \in \{1,2,3\})}{K}$，高斯平滑后用于辅助预测密度 |
| `sv_target` | `float32` | `(T,)` | 基于 `.osu` 绿线（inherited timing points）构造的分段常数对数变速曲线 $\log(\text{clamp}(\text{sv\_mult}, 0.1, 10.0))$，无绿线时全 `0.0` |
| `beat_target` | `float32` | `(T,)` | 基于 `.osu` 红线提取的所有节拍点，在 100Hz 渲染 $\sigma = 2.5$ 帧的高斯软核峰值 |
| `downbeat_target` | `float32` | `(T,)` | 基于 `.osu` 红线 `meter`（如 `k % 4 == 0`）提取的小节重拍点，$\sigma = 2.5$ 帧高斯软核 |
| `local_diff_target` | `float32` | `(T,)` | 与 `osumania_map_analyser` Mixed 算法对齐的 1Hz 难度曲线线性插值到 100Hz 并除以 `20.0` |

---

## 6. 分片存储格式（`.pt` Song-Grouped Shards）

为最大化节省 Google Drive 空间与 Colab IO，数据按**曲目（Song）**而不是按单个难度（Chart）存储：

```python
song_record = {
    "song_id": str,                # 唯一标识 / beatmapset_id
    "audio_feat": torch.HalfTensor,# shape (T, 128), float16
    "duration_ms": int,            # T * 10
    "charts": [                    # 该曲目下同一音频对应的多个难度谱面共享 audio_feat
        {
            "beatmap_id": str,
            "keycount": int,       # K (4, 7, ...)
            "cond_vec": FloatTensor,       # (57,)
            "timestamps_ms": IntTensor,    # (N,)
            "frame_idx": IntTensor,        # (N,)
            "dt_sec": FloatTensor,         # (N,)
            "dt_beats": FloatTensor,       # (N,)
            "lane_states": LongTensor,     # (N, K)
            "active_ln_mask": FloatTensor, # (N, K)
            "ln_held_sec": FloatTensor,    # (N, K)
            "onset_target": FloatTensor,   # (T,)
            "density_target": FloatTensor, # (T,)
            "sv_target": FloatTensor,      # (T,)
            "beat_target": FloatTensor,    # (T,)
            "downbeat_target": FloatTensor,# (T,)
            "local_diff_target": FloatTensor, # (T,)
        },
        ...
    ]
}
```

每个 shard 文件（如 `shard_0000.pt`）打包约 `64` 首曲目（约 `100–200 MB`），既方便上传 Google Drive，又能在 Colab 开机时 30 秒内整包拷贝至 `/content/shards` 高速本地盘。

---

## 7. `.osu (v14)` 解析与序列化规范

* **仅保留原生 Mania 谱面**：`Mode: 3`（过滤 `Mode: 0` 转谱）。
* **列映射公式**：$k = \text{clamp}\bigl(\lfloor \frac{x \cdot K}{512} \rfloor,\; 0,\; K - 1\bigr)$；反序列化中心坐标 $x = \lfloor \frac{(k + 0.5) \cdot 512}{K} \rfloor$。
* **TimingPoints**：
  * 红线（`uninherited == 1` 且 `beatLength > 0`）：$\text{BPM} = 60000 / \text{beatLength}$。
  * 绿线（`uninherited == 0` 且 `beatLength < 0`）：$\text{SV} = \text{clamp}(-100.0 / \text{beatLength},\; 0.1,\; 10.0)$。
* **HitObjects**：
  * 普通 Tap：`type & 128 == 0`，格式 `x,192,time,1,0,0:0:0:0:`。
  * 长条 LN：`type & 128 != 0`，格式 `x,192,start_time,128,0,end_time:0:0:0:0:`（注意 `end_time` 位于第 6 段冒号前的首字段）。
