# 双通道校准与一期五族比较

比较锚点为种子 42。B1、B3、B4 使用新训练的双通道前向函数，B2、B5 使用冻结的一期记录。下表每轴最多计一次；不同修订语义的 D5 不作分离证据。匹配 D4 定量差沿用一期的 0.30 门槛。

| 分支 | D1 | D2 | D3 | D4 | D5 | D6 | 神经/显式运算代理 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| B1 | bounded | smooth | saturated | dense_global | operator_switch | state_closed | 476/32 |
| B2 | bounded | smooth | scaling | dense_global | operator_switch | state_closed | 540/24 |
| B3 | bounded | attractor_step | scaling | sparse_local | operator_switch | state_closed | 1728/2 |
| B4 | divergent | mode_switch | saturated | sparse_local | operator_switch | state_closed | 464/3 |
| B5 | divergent | smooth | scaling | sparse_local | full_state_rewrite | history_dependent | 149/2 |

| 分支对 | 一期轴数 | 新轴数 | 新分离轴 | 消失 | 新增 |
| --- | ---: | ---: | --- | --- | --- |
| B1/B2 | 2 | 2 | D3、D4 | 无 | 无 |
| B1/B3 | 3 | 3 | D2、D3、D4 | 无 | 无 |
| B1/B4 | 2 | 3 | D1、D2、D4 | 无 | D1 |
| B1/B5 | 4 | 4 | D1、D3、D4、D6 | 无 | 无 |
| B2/B3 | 2 | 2 | D2、D4 | 无 | 无 |
| B2/B4 | 3 | 4 | D1、D2、D3、D4 | 无 | D1 |
| B2/B5 | 3 | 3 | D1、D4、D6 | 无 | 无 |
| B3/B4 | 2 | 3 | D1、D2、D3 | 无 | D1 |
| B3/B5 | 3 | 3 | D1、D2、D6 | 无 | 无 |
| B4/B5 | 4 | 3 | D2、D3、D6 | D1 | 无 |

本次 10/10 对达到至少两个分离轴。一期的分离结果只用于对照。B4 的 D1 在三次独立拟合中跨越不同增长区间。其低噪绝对误差很小，但一期判据使用第一步和末步的相对增长。可复核三个种子的 rollout_rmse 序列，检查首末误差与增长判据。这一敏感性限制了单次 D1 的可推广性。D3 的饱和结论也限于此次固定潜在维数的传感器设计。

各分支实验分别见 [B1](B1/summary.md)、[B3](B3/summary.md) 和 [B4](B4/summary.md)。B2、B5 仅有种子 42 的一期记录，因此十对的横向计数也限于该种子。
