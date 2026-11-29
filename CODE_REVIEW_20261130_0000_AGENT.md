# 代码审查报告 2026-11-30 00:00（千问Go! 审查）

## 审查范围
- 归一化层：`adasquash/norms.py`（DyT++ 家族：DyT/DyT-S/DyT-P/DyT-C/DyT-D/DyT-CD）
- 注意力：`adasquash/attention.py`（CausalSelfAttention + QK-norm + RoPE）
- 模型：`adasquash/model.py`（GPT 架构 + 深度调度 + 权重共享）
- 统计方法：`adasquash/metrics.py`, `adasquash/metrics_stats.py`, `adasquash/metrics_meta.py`
- 校准：`adasquash/calibration.py`（Type I/Power/Coverage/TOST 校准）
- 序列监测：`adasquash/sequential.py`（Lan-DeMets alpha-spending）
- 实验设计：`adasquash/design.py`

## 审查结论：无发现问题

### 代码质量评估

1. **广义 softsign 实现**（norms.py）：
   - 核心公式 `reciprocal on max(|x|, 1)` 防止 1/0 和反向 NaN
   - 前向使用闭式表达，反向重计算中间量，内存效率高
   - `_MIN_P = 1e-3` 和 `_MIN_ALPHA = 1e-4` 设计地板防止退化
   - `copysign` 正确恢复符号
   - 分块乘积约简 `_chunked_reduce_product` 处理大规模张量的内存效率
   - 深度条件变体 `alpha_l = alpha_0 * exp(-k * depth_ratio)` 实现正确

2. **数值稳定性**：
   - `_softsign_p_grad` 中 `red * (p_raw_scalar > _MIN_P)` 在地板以下清零梯度
   - `_cast_weight_cached` 使用权重版本号和字节数上限的 LRU 缓存
   - `_ce_scratch` 交叉熵缓冲区使用 LRU 管理
   - 交叉熵分块计算防止 fp32 溢出

3. **统计方法**（metrics_stats.py）：
   - Student-t p 值使用不完全 Beta 函数（Lentz 连分式），无 scipy 依赖
   - 大自由度正确退化到正态近似
   - 样本方差使用 `ddof=1`，有缩放路径防止溢出
   - 配对差均值/标准差使用缩放方法避免减法溢出

4. **校准套件**（calibration.py）：
   - Type I 错误率在多种违反条件下验证（非正态、异方差、自相关、离群值）
   - 置信区间覆盖率检查
   - TOST 等价性检验校准
   - 序列监测 alpha-spending 校准
   - 因子交互校准

5. **序列监测**（sequential.py）：
   - Lan-DeMets alpha-spending 函数（O'Brien-Fleming 和 Pocock）实现正确
   - 单调性保证，t=1 时恰好消耗全部 alpha
   - 每次查看的增量阈值控制 FWER

### 方法论评估
- DyT++ 归一化家族的设计原理（统计无关归一化）有理论支持
- 深度调度参数化（指数衰减 alpha）是合理的工程选择
- 校准套件覆盖全面，涵盖 Type I/Power/Coverage/Sequential 等关键维度

## 结论
代码质量极高。归一化层实现、数值稳定性处理、统计方法和校准套件均正确无误。无需修改。
