# M4 实验报告

## 实现与版本
- 代码：完成 S1（get_batch）、S2（train_step）、S3（加权验证损失）、G1-G3（采样），
  M1-M4 全部通过 `lab_tools.check m4`（86 个测试）。
- 环境：Ubuntu 22.04 + RTX 5090 + PyTorch 2.11.0 (CUDA 13.0)。

## 正确性
- 固定 batch 过拟合：verify_training 中 loss 从 5.7094 降到 0.0005，说明训练循环、交叉熵、AdamW 组合正确。
- 断点恢复：recovery passed，训练三步→保存→恢复→再训练，与连续训练结果一致。
- 输入/目标错一位：get_batch 中 x=data[s:s+T]，y=data[s+1:s+T+1]，目标即 next-token。
- 梯度累积：train_step 对每个 microbatch 的 loss 除以累积次数再 backward，等价于一次大 batch（测试通过）。

## 短训练
- 数据：TinyStories（train 541M / valid 5.5M token），自训练 10K 词表（incremental BPE）。
- 模型：4 层，d_model=256，num_heads=8，d_ff=704（SwiGLU），context_length=256。
- 配置：4,096,000 token（500 步），fp32，batch 8 × 累积 4。
- 结果：val_loss=2.778，困惑度 16.09，耗时 37.7 秒，吞吐 108,544 token/s，峰值显存 743 MB。
- 曲线：curve.svg。

## 生成
- 固定 prompt "Once upon a time"，temperature=1.0，top_p=1.0，seed=0，max_new_tokens=128。
- 模型能生成基本连贯的句子（见 m4_sample.json）。

## 流程理解
- 训练一步：zero_grad → 每个 microbatch forward + loss/累积数 backward → 梯度裁剪 → optimizer.step。
- 生成：取最后位置 logits → temperature 缩放 → softmax → top-p 采样 → 拼回 prompt。
- 验证的不变量：梯度累积与一次大 batch 等价。
