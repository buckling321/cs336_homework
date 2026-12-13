# CS336 Assignment 1 实验报告

> 从分词器到语言模型：五阶段实验完整报告

**姓名 / 学号**：________

---

## 一、代码仓库

- **GitHub 仓库**：<https://github.com/buckling321/cs336_homework>
- **最终 commit id**：`f36e3e6`（M1–M5 全部完成，含选做增量 BPE、编码缓存优化、M5 配置）
- **README 说明**：仓库 README 已新增「完成情况」章节，列出所有新增/修改的代码文件与对应阶段（见下文第二节）。

---

## 二、完成情况总览

在课程框架（Stanford CS336 Assignment 1 改编版）基础上，完成了 M1–M5 全部必做任务，并额外完成选做任务。

| 阶段 | 主题 | 必做 TODO | 修改/新增文件 | 验收结果 |
|---|---|---|---|---|
| M1 | 字节级 BPE 分词器 | A1–A4, C1–C2 | `tokenizer_lab_code/naive.py`、`tokenizer.py` | `check m1` 通过 |
| M1(选做) | 增量 BPE | B1–B3 | `tokenizer_lab_code/incremental.py` | 9 测试通过 |
| M2 | Transformer | T1–T11 | `transformer_lab_code/layers.py`、`attention.py`、`model.py` | `check m2` 通过 |
| M3 | 损失与优化器 | O1–O5 | `training_lab_code/losses.py`、`optimizer.py` | `check m3` 通过 |
| M4 | 训练与生成 | S1–S3, G1–G3 | `training_lab_code/data.py`、`student.py`、`generation_lab_code/sampling.py` | `check m4 --submission` 通过 |
| M5 | 优化研究 | 自主选题 | `configs/m5_silu.json`（新增） | `check m5 --submission` 通过 |

所有阶段累计回归测试全部通过（M5 验收时 91 个测试全过）。

---

## 三、M1：文本变成 token（BPE 分词器）

### 3.1 理论回答

**字节级 BPE 的核心思想**：把文本转成 UTF-8 字节，从 256 个单字节起步，反复合并「出现最频繁的相邻 pair」，直到词表达到目标大小。合并得到的有序规则（merges）之后用于编码新文本。

**统计与合并不是一回事**：以 `aaa` 为例，统计时相邻 pair `aa` 出现 2 次（重叠计数）；但一轮「非重叠、从左到右」合并只执行一次，得到 `(aa, a)` 而非 `(a, aa)` 或 `(aaa,)`。

**tie-break 与 merge rank**：pair 频次相同时，按 pair 的 bytes 元组字典序取较大者（比较元组本身，不是拼接后的 bytes）。编码新文本时按训练时定下的 merge rank 顺序（rank 越小越优先），而非重新统计当前文本的频次。

**为什么 roundtrip 不足以证明编码正确**：`decode(encode(x)) == x` 只验证可逆性。即使编码规则完全错误（例如不合并、全部按单字节编码），roundtrip 依然成立。它不能证明「编码确实按 merge rank 顺序应用了学习到的合并规则」。

### 3.2 代码位置与正确性

- A1–A4（朴素 BPE 的计数/选 pair/非重叠合并/登记）：`tokenizer_lab_code/naive.py`
- C1–C2（编码/解码）：`tokenizer_lab_code/tokenizer.py`
- 正确性：`tokenizer_lab_tests/test_naive.py`（6 通过）、`test_tokenizer.py`（含中文/emoji roundtrip）、`test_pdf_interface.py` 全部通过。

### 3.3 实验结果

- **tiny 语料**：33 个不同 pre-token、62 次出现，词表 280（23 次合并），编码 `你好，hello world!🙂` 后 roundtrip 完全一致。
- **TinyStories 全量训练**：预分词 83 秒（59,933 个不同 pre-token、5.37 亿次出现），incremental 版 BPE 训练 10K 词表仅 **4.79 秒**（9743 次合并）。

---

## 四、M2：token 变成预测（Transformer）

### 4.1 理论回答

**数据流**：`token_ids [B,T] → Embedding → x [B,T,D] → L 个 TransformerBlock（pre-norm 残差）→ 最终 RMSNorm → Linear(D,V) → logits [B,T,V]`。logits 是未归一化分数，末尾不加 softmax。

**维度含义**：B=batch、T=序列长度、V=词表大小、D=模型维度、H=头数、Dh=D/H。

**参数量**（V=10000, D=256, L=4, F=704）：

`2VD + L(4D² + 3DF + 2D) + D` = 5,120,000 + 4×803,328 + 256 = **8,333,568**

**FLOPs 与 O(T²) 增长**：注意力分数 `QKᵀ`（2·B·T²·D）和加权 `V`（2·B·T²·D）随序列长度 **二次增长**，而 Q/K/V/O 投影（8·B·T·D²）与 FFN（6·B·T·D·F）只线性增长。因此长序列下注意力成为主要瓶颈。

### 4.2 代码位置与正确性

- T1–T6（Linear/Embedding/RMSNorm/SiLU/SwiGLU/softmax）：`transformer_lab_code/layers.py`
- T7–T9（scaled dot-product attention/RoPE/causal mask）：`transformer_lab_code/attention.py`
- T10–T11（TransformerBlock/TransformerLM）：`transformer_lab_code/model.py`
- 正确性：`tests/test_model.py`、`milestone_tests/test_m2.py` 全部通过（含因果性、RoPE 零位置旋转、范数、梯度检查）。

---

## 五、M3：让参数学习（损失与优化器）

### 5.1 理论回答

- **稳定交叉熵**：`loss = log(Σ exp(z−m)) − (z_y−m)`，先减每行最大值 m 防止 exp 溢出。
- **AdamW 两个矩**：一阶矩 m（梯度滑动平均，给稳定方向）、二阶矩 v（梯度平方滑动平均，自适应步长）。更新时 ε 位于 `sqrt(v)` 外（本课程约定）。
- **为什么要清零梯度**：PyTorch 的 backward 对 `.grad` 是累加（`+=`），不清零会残留上一步梯度。
- **AdamW 额外内存**：参数、梯度、m、v 各约 4P bytes，合计 16P bytes，比 SGD 多一倍。
- **warmup**：训练初期梯度噪声大，lr 从 0 线性升到 max_lr 平稳度过初期，再 cosine 衰减精细收敛。
- **clipping**：全局梯度范数超限时，所有梯度乘同一系数缩小，方向不变、只缩长度，防止一步更新过大。

### 5.2 代码位置与正确性

- O1（交叉熵）：`training_lab_code/losses.py`
- O2–O5（AdamW/学习率调度/梯度裁剪）：`training_lab_code/optimizer.py`
- 正确性：`tests/test_optimizer.py`、`milestone_tests/test_m3.py` 全部通过（含 AdamW 手算、梯度检查）。

### 5.3 toy 实验结果

| 优化器 | 学习率 | 初始 loss | 最终 loss | 现象 |
|---|---|---|---|---|
| SGD | 1.0 | 26.27 | 21.74 | 稳定但极慢 |
| SGD | 10.0 | 26.27 | 3.53 | 稳定较快 |
| SGD | 100.0 | 26.27 | ~1e-23 | 稳定极快收敛 |
| SGD | 1000.0 | 26.27 | ~1e18 | **发散** |
| AdamW | 1e-3 | 6.24 | 0.004 | 平滑收敛 |

学习率曲线见下图：

![学习率调度曲线](../var/m3/schedule.png)

---

## 六、M4：训练、验证、恢复与生成

### 6.1 代码位置与正确性

- S1（get_batch 数据采样）：`training_lab_code/data.py`
- S2–S3（train_step 训练一步 / 加权验证损失）：`training_lab_code/student.py`
- G1–G3（last_logits / temperature 概率 / top-p 核采样）：`generation_lab_code/sampling.py`
- 正确性：`milestone_tests/test_m4.py` 全部通过。关键验证：固定 batch 过拟合（loss 5.7094→0.0005）、断点恢复（recovery passed）、梯度累积等价于一次大 batch。

### 6.2 短训练实验结果

- 数据：TinyStories（train 541M / valid 5.5M token），自训练 10K 词表。
- 模型：4 层、d_model=256、8 头、d_ff=704（SwiGLU）、context 256，约 833 万参数。
- 训练：4,096,000 token（500 步），fp32，**耗时 37.7 秒**（RTX 5090，吞吐 10.8 万 token/s，峰值显存 743MB）。
- **最终 val_loss = 2.778，困惑度 16.09**。

M4 训练 loss 曲线见下图：

![M4 训练曲线](../var/m4_submission/curve.png)

### 6.3 生成

固定 prompt "Once upon a time"、temperature=1.0、top_p=1.0、seed=0，模型能生成基本连贯的句子（如 "Once upon a time, there was a big, green box. Mommy was very polite..."）。

---

## 七、M5：优化一个小语言模型

### 7.1 假设与设计

- **假设 1**：去掉 RoPE 会提高验证损失（位置信息对语言建模有用）。
- **假设 2**：把 SwiGLU 换成普通 SiLU 会提高验证损失（门控有价值）。
- **控制变量**：相同数据/tokenizer、随机种子 42、验证窗口（context 256、batch 8、64 batch）、各训练 40,960,000 token。实验 A 只改 `use_rope`；实验 B 只改 `ffn_type`（d_ff 704→1024 近似匹配参数量）。

### 7.2 实验结果

| 运行 | 改动 | 参数量 | 验证 loss | 困惑度 | 吞吐(tok/s) |
|---|---|---|---|---|---|
| baseline | 无 | 8,333,568 | **1.8432** | 6.32 | 125,099 |
| no_rope | 关 RoPE | 8,333,568 | 1.9873 (+0.144) | 7.30 | 145,852 |
| silu | SiLU | 8,268,032 | 1.8981 (+0.055) | 6.67 | 125,932 |

![RoPE vs NoPE 验证曲线](../var/m5_submission/rope_curve.png)

![SwiGLU vs SiLU 验证曲线](../var/m5_submission/ffn_curve.png)

### 7.3 结论

- **RoPE 有显著收益**：去掉后验证损失上升 0.144，且 NoPE 更快（说明 RoPE 以少量算力换质量）。
- **SwiGLU 略优**：换成 SiLU 后验证损失上升 0.055（SiLU 参数量还略少，说明收益来自门控结构本身）。
- **生成质量与 loss 一致**：基线生成最连贯，NoPE 明显更重复，SiLU 连贯但更短。
- **局限**：单一随机种子；40M token 较短训练。

---

## 八、探索性任务（加分项）

1. **增量 BPE（选做 B 版）**：实现了 pair→word 索引与差量更新（B1–B3），与朴素版逐轮结果完全一致，但把 TinyStories 10K 词表的训练时间从「数天」降到 **4.79 秒**。
2. **编码器缓存优化**：给 `encode_pretoken` 加 `lru_cache`，利用「59,933 个不同 pre-token vs 5.37 亿次出现」的重复性，使 2GB 文本分词在数分钟内完成。
3. **两个 M5 受控实验**：超出「一个 baseline + 一个候选」的最低要求，完成了两组独立对照。
