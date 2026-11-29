# 代码审查报告 — 2026-11-29 21:00

## 审查范围
核心模块：`adasquash/model.py`（GPT 模型、MoE 架构）、`adasquash/attention.py`（因果自注意力）

## 审查结论：未发现需要修复的 bug 或方法论问题

### 代码质量评估

- **SwiGLU 实现**：`_SwiGLU` 自定义 autograd 函数的前向/反向正确
- **分块交叉熵**：`_ChunkedCrossEntropy` 和 `_FusedLinearCrossEntropy` 正确处理 ignore_index 掩码
- **LayerScale 残差**：`_LayerScaleResidual` 的反向梯度路由正确
- **权重类型处理**：`_cast_weight_cached` 的版本缓存和失效机制健壮
- **autocast 支持**：正确处理 CUDA/CPU autocast 兼容性
- **注意力实现**：`CausalSelfAttention` 支持 QK-Norm、RoPE，logit 统计收集正确

### 方法论评估

1. 自定义归一化层（DyT 系列）的参数化设计合理
2. MoE 路由的负载均衡损失正确实现
3. 预注册和审计机制到位

无需修改。
