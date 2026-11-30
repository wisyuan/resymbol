# 推理运动的数学模型与 Lean 证明

这里是独立于实验线的理论研究项目。目标是提出多个可比较的推理运动模型，证明其数学性质，并明确哪些现象只是附带假设的预测。保留符号规则、概率信念、潜在排序修订、受控度量动力四类候选；共同接口按未来操作与查询响应定义。记忆、控制和抽象组合可横贯这些候选。

先读 [研究论证](research/RESEARCH.md)。[文献矩阵](research/industry_sources.json)及同目录的 discrete_sources、dynamics_sources、abstraction_sources 共含43条初筛来源记录，另有 [4篇关键交互理论深读](research/interaction_sources.json)，均区分论文主张与自行推导。[目标状态](research/status.json)记录交付范围与可选后续方向。

| 模块 | 已形式化的内容 | 主要边界 |
| --- | --- | --- |
| [Core.lean](Reasoning/Core.lean) | 未来行为等价、商更新、充分编码的规范满射、抽象组合及有限步保持 | 确定总转移，固定操作与查询，有限未来词 |
| [Models.lean](Reasoning/Models.lean) | 有限正规Bayes交换与支持保持、重复因子非幂等、符号修订与继续/重启、独立更新交换 | 概率解释需正证据质量；符号部分含具体反例 |
| [Revision.lean](Reasoning/Revision.lean) | 稳定词典序修订幂等、第三轮显现的次序效应、仅存最佳答案无法闭合 | 有限列表排序，不等于完整AGM/DP理论 |
| [Stability.lean](Reasoning/Stability.lean) | 近似抽象误差传播、收缩误差界、连续二周期、遗漏记忆的不存在性反例 | 连续候选的条件性质；未证明真实系统满足假设 |

第二层模块把具体候选接成可比较的系统：

| 模块 | 已形式化的内容 |
| --- | --- |
| [Probability.lean](Reasoning/Probability.lean) | 合法概率状态、零证据质量的失败语义、成功交换及有限序列支持保持 |
| [Instances.lean](Reasoning/Instances.lean) | 符号、合法排序、仿射和记忆系统接口；速度与双位置编码的精确等价 |
| [Composition.lean](Reasoning/Composition.lean) | 异步积不变量与轨迹分解；策略相容的耦合扫描；适应性操作不交换 |
| [Distinguish.lean](Reasoning/Distinguish.lean) | 操作词方程的表示不变性；匹配事件与读出后的可区分性；常量读出的不可区分性 |
| [Interaction.lean](Reasoning/Interaction.lean) | 未来等价和精确抽象保持有界自适应交互的完整轨迹与返回值 |
| [Observation.lean](Reasoning/Observation.lean) | 读出误差、阈值余量、闭合更新的纤维充要条件 |
| [FiniteTesting.lean](Reasoning/FiniteTesting.lean) | 任意有限观察窗口无法普遍保证全未来等价 |
| [RandomWitness.lean](Reasoning/RandomWitness.lean) | 边际相同、联合轨迹不同，以及反馈策略可暴露差异的有限概率反例 |

完整验证记录是 [verification.json](research/verification.json)，当前含160个项目定理的版本、名称、源码SHA256与公理依赖。[build.log](research/build.log)记录统一构建，[axioms.log](research/axioms.log)记录全部项目定理的依赖。使用 Lean/mathlib 的标准公理 `propext`、`Classical.choice`、`Quot.sound`；不含证明占位、自定义公理或 `native_decide`。独立规格与交付范围审查见 [coverage_review.json](research/coverage_review.json)。

## 复现

固定环境为 Lean 4.36.0 与 mathlib v4.36.0，精确依赖由 lean-toolchain、lakefile.toml 和 lake-manifest.json 锁定。已有匹配工具链时，在此目录运行：

```sh
lake exe cache get
python3 scripts/verify.py
```

当前工作区的工具链在 `/workspace/.tools/lean-4.36.0-linux/bin`，验证脚本自动识别。其他位置可设置 `RESYMBOL_LEAN_BIN`，也可使用遵循 lean-toolchain 的标准 elan 安装。工具链来源与官方摘要核验见 [runtime.json](research/runtime.json)。依赖缓存需要网络，实际检查使用本地 Lean 内核。

脚本先构建所有模块，再输出并审计 Reasoning/*.lean 的每个定理的公理依赖，检查占位声明，最后生成带源文件摘要的验证记录。原有 Proof.lean 中的代数示例保留，但不计入研究定理数量。

## 解释证明结果

“通过”表示精确定义和假设下的命题有可检查证明。它不表示已恢复任何现实系统的内部机制，也不表示所有文献候选已被形式化。研究稿明确区分已验证模型、具体实例、未验证扩展与条件性现象。完成范围是这组有论证和比较结果的备选表示，不要求统一为唯一理论，也不以未执行实验作为数学路线的阻塞条件。
