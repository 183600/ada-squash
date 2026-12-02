# Code Review 2026-12-02

## 审查范围
- `adasquash/norms.py` — 核心归一化模块（DyT 家族）
- `adasquash/attention.py` — 注意力模块
- `adasquash/model.py` — GPT 模型
- `tests/` — 全部测试

## 审查结果

### 测试状态
- ✅ **全部 651 个测试通过**（84.13 秒）

### 代码质量评估

**优秀（无需修改）**：
1. **广义 softsign 实现**：`phi_p(x) = x / (1 + |x|^p)^(1/p)` 的正向/反向均使用闭式表达式，`log2/exp2` 形式避免了 `pow` 的数值不稳定性
2. **深度调度**：`alpha_l = alpha_0 * exp(-k * l/L)` 的参数化保证 `k ≥ 0` 时 alpha 随深度单调递减，`k_min` 兜底防止负衰减
3. **QK Squash**：`tanh(alpha * Q/K)` 将 logits 限制在 [-1, 1]，独立于输入量级，防止注意力 logit 爆炸
4. **因子化设计**：DyT/DyTS/DyTP/DyTC/DyTD/DyTCD 构成完整的 2×2×2 因子矩阵（标量/逐通道 × tanh/softsign × 固定/深度调度），支持单变量对比
5. **自定义 autograd**：全部归一化层使用 `torch.autograd.Function`，前向闭式计算、反向重算中间量，节省内存
6. **分块交叉熵**：`_ChunkedCrossEntropy` 正确处理了 `ignore_index` 掩码和 `uint8` target 的无符号比较陷阱

### 科学方法论评估

**实验设计健全**：
1. 因子化消融矩阵支持所有单变量对比
2. 深度初始化对照（DyTDI/DyTCDI）分离了重参数化与初始化先验的影响
3. tanh 对照（DyTDTanh/DyTCDTanh）使用普通 autograd 而非融合核，隔离实现差异

## 结论
未发现 bug 或科学方法论问题。651 个测试全部通过，代码质量极高。
