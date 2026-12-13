# M1 报告：文本变成 token

## 基本信息
- 姓名/学号：【待填】
- 代码 commit：e8b0297（A/C 版）、5359cf5（B 版增量）
- 环境：Windows 11（本地开发）+ Ubuntu 22.04 + RTX 5090（平台实验），Python 3.13，PyTorch 2.11.0

## 验收命令与结果
- `uv run python -m lab_tools.check m1`：49 个测试全部通过
- `uv run pytest tokenizer_lab_tests/test_naive.py -q`：6 通过（A1–A4 + 端到端）
- `uv run pytest tokenizer_lab_tests/test_incremental.py -q`：9 通过（B1–B3 + A/B 一致性 + 空语料）

## 语料、目标/实际词表大小
- tiny.txt：33 个不同 pre-token、62 次出现；目标词表 280，实际 280（256 单字节 + 1 特殊 token + 23 次合并）
- TinyStories：59,933 个不同 pre-token、5.37 亿次出现；目标词表 10000，实际 10000（256 单字节 + 1 特殊 + 9743 次合并）

## 核心概念解释
- **`aaa` 的统计与合并为何不同**：统计 pair 时 `aaa` 里相邻 pair `aa` 出现 2 次（重叠计数），
  但执行一轮「非重叠、从左到右」合并时只合并一次，得到 `(aa, a)` 而非 `(a, aa)` 或 `(aaa,)`。
- **tie-break 与 merge rank**：pair 频次相同时，按 pair 的 bytes 元组字典序取较大者（比较元组本身，不是拼接后的 bytes）；
  编码新文本时按训练时定下的 merge rank 顺序（rank 越小越优先），而不是按当前文本的频次重新训练。
- **中文/emoji/特殊 token 编解码**：字节级 BPE，中文（3 字节）和 emoji（4 字节）都作为普通字节序列编码，
  解码时先把所有 bytes 拼接再统一 UTF-8 解码（`errors="replace"`），roundtrip 测试（含 `你好🙂`）通过。
  特殊 token 是硬边界，编码时不跨过它合并。
- **为什么 roundtrip 不能独立证明编码正确**：`decode(encode(x)) == x` 只验证了可逆性。
  即使编码规则完全错误（例如不做任何合并、全部按单字节编码），roundtrip 依然成立。
  它不能证明「编码确实按 merge rank 顺序应用了学习到的合并规则」。

## 选做 B 版（增量 BPE）
- **A/B 一致性**：`test_b_matches_a_every_round` 用 5 个随机种子验证 A、B 两版逐轮合并结果完全一致。
- **性能**：TinyStories 10K 词表，B 版 BPE 训练仅 4.79 秒；A 版每轮全量重扫，同样数据需数天，不可行。
- **原理**：B 版维护「pair → 包含该 pair 的 word 集合」索引，合并时只更新受影响的词，
  并用 PairAgenda 高效取最高频 pair，避免每轮全量重扫。

## 选做原规模训练（TinyStories 10K 词表）
- 数据来源：TinyStoriesV2-GPT4（HuggingFace，经 hf-mirror.com 下载），train 2.07GB / valid 21.5MB
- 预分词：83 秒（8 worker），59,933 个不同 pre-token、5.37 亿次出现
- BPE 训练：incremental 版，4.79 秒，9743 次合并，实际词表 10000
- 产物文件：`var/m1/vocab.json`、`var/m1/merges.json`、`var/m1/tokenizer.json`
- （如需补「最长普通 token」「跨语料压缩率」等选做分析，可在 inspect_tokenizer.py 基础上补充）
