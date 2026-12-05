# 三期形式化证明的适用域

证明由 Lean 4 内核检查。运行 `python proof/phase3/formal_audit.py` 会构建三期模块与根库，从根模块重新查询每项定理的完整命题和公理，并与存档比对。[Lean 源码](../ReSymbol/Phase3.lean) · [内核审计程序](formal_audit.py) · [实测声明与公理](formal_results.json)

| 实验问题 | 形式化命题及其前提 |
| --- | --- |
| 一个公开前缀能否支持两个不同的确定响应？ | `collision_error` 在任意伪度量目标空间给出半距离下界。若两世界同观测且目标相距 d，任一预测器在其中一个世界的误差至少为 d/2。`proper_subview_no_decoder` 把同一碰撞传给最大真子视图的每个进一步投影。 |
| 含噪时两候选可以分到多准？ | `equal_prior_optimal_error` 对有限观测空间和总质量各为一的分布，构造逐点选择较大概率的决策器，证明等先验错率最小值为 (1−TV)/2。相同分布取值为 1/2。 |
| 全量必要性正对照为什么成立？ | `xor_erased_transcript_counts` 对每个缺失块、任意两条隐藏态序列和任意可见轨迹事件构造保数双射。只需在缺失列每个时点加上两条隐藏序列的差。可见列逐点相等。新鲜独立掩码使各时点的合法份额组合等概率，取事件为全集给出相同归一化分母。`xor_all_words_realizable` 证明每个隐藏序列都有合法编码，`xor_full_recovers` 给出全列的恢复函数，`xor_proper_view_fails` 证明每种真子视图再压缩后仍有不可精确恢复的时点。域限定为预先固定删去的块及登记的读取时序。 |
| B1、B2 的线性响应能说明什么？ | `affine_word_response` 对同一动作串消去所有平移，给出作用于扰动的线性乘积。`field_rank_obstruction` 排除在所有独立查询方向上通过较窄线性编码精确恢复。`response_rank_with_noise` 与 `robust_field_bottleneck` 给出算子范数近似下界。在探测子空间每个方向上有增益下界 g，且其维数超过 d 时，任何经过 d 维线性编码的转移，其算子误差超过每个严格小于 g 的容差。用于奇异值时取带登记度量的欧氏空间与前 d+1 个右奇异方向。 |
| B3、B4 怎样排除替代模型？ | `noisy_four_corner` 给出四格零交互模型在每格误差 σ 下的偏差上界 4σ。`parity_excludes_affine` 将它应用于真值表 0、1、1、0。`noisy_guard_margin` 给出固定动作和噪声界下同侧落差的上界。`noisy_kink_margin` 在等距网格上，从干净信号的离散曲率界 Ch² 推出观测二阶差分上界 Ch²+4σ。应用时必须独立确定这些平滑界。 |
| B5 的历史响应能否和 B1 的增广状态区分？ | `matched_history_response` 在固定当前态及偏置时给出带符号响应 bδ。`conjugate_queries` 证明共享坐标对应、单步和干预均交换时，每个有限动作串末端的查询相同；对所有前缀应用即得整条轨迹。`companion_intervention_equivalence` 对二滞后递推、伴随模型、置换当前态和过去态给出显式实例。 |

每条性质的统计证据、拟合误差和噪声估计须从对应实验取得。定理在列出的前提下给出可反驳的范围；某个真实拟合器是否满足前提，由该拟合器的盲测结果判定。
