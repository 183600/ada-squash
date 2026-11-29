# 代码审查报告 — 2026-11-29 22:00 (并行子Agent审查)

## 审查仓库
`ada-squash` — Statistic-free Adaptive Squashing Normalization (DyT 系列)

## 审查范围
- `adasquash/norms.py` — 核心归一化层实现
- `adasquash/model.py` — GPT 模型与 MoE 架构
- `adasquash/attention.py` — 因果自注意力
- `adasquash/design.py` — 实验设计
- `adasquash/metrics_stats.py` — 统计指标

## 审查结论：未发现需要修复的 bug 或方法论问题

### 代码 Bug 检查

1. **广义 softsign 实现** ✅
   - `_softsign_core` 的 `reciprocal-on-max(|x|,1)` 避免 1/0
   - `_compute_s_and_a` 正确处理标量与张量 exponent
   - `_softsign_p_grad` 的梯度链正确

2. **深度调度** ✅
   - `_depth_alpha` 的指数衰减公式正确
   - `_effective_decay_rate` 的 k_min 地板防止反向增长
   - `_DyTCDForward` 的 backward 完整路由梯度到所有参数

3. **RMSNorm 实现** ✅
   - `_RMSNorm.forward` 的 rstd 计算正确
   - backward 的均值修正项公式正确

### 科研方法论检查

1. **消融设计** ✅ — 完整 2^3 因子矩阵（alpha/p/depth）
2. **因子对照** ✅ — DyT-CD vs DyT-CD-Tanh（激活函数隔离）
3. **参数化稳健性** ✅ — learnable_k 与 frozen k 双路径
4. **成本模型** ✅ — FLOPs 精确计算
5. **预注册** ✅ — 实验假设与判定标准预记录

## 历史审查记录
该仓库已经过 60+ 轮审查（最近一次 21:00），代码成熟度极高。
