# ReSymbol `proof/` 路线二期分步执行与硬验收计划书（Phase II）

> **前置基础**：一期计划 [EXECUTION_PLAN.md](./EXECUTION_PLAN.md)（`P0`–`P6`）已全部验收通过并合入 `main`（`0b57d1b`）。
> **二期目标**：在不破坏一期全部门控的前提下，全量补齐 4 大核心板块——**一期校准收口（D）**、**符号-概念接口四维解耦（A）**、**B5 因果光锥省略理论（C）**、以及**五分支标准动力学方程与 5×5 反演可识别性（B）**，直接为 `experiment/` Phase 1–3 提供数学底座与可复用拟合代码。

---

## 一、全局铁律（继承一期全部零作弊规范 + 新增二期硬约束）

### 1. 环境与版本锁定
1. **严禁执行 `lake update`**，保持 `lean-toolchain`（`v4.36.0`）与 `mathlib v4.36.0` 锁定不变；Windows PowerShell 运行 `lake` / `lean` 前必须执行：
   ```powershell
   $env:Path += ";$env:USERPROFILE\.elan\bin"
   ```
2. **严禁破坏一期门控**：任何二期改动后，原有一期命令 `python proof/core/verify_gate.py --all` 必须继续返回退出码 `0`。
3. **独占写入边界**：`P8`–`P15` 并行执行时，各 Agent 仅允许修改自己独占的 Lean 文件与 Python 目录，以及在 `proof/ReSymbol.lean` 追加单行 `import`（严禁改动他人模块或 `proof/core/`）。

### 2. Lean 4 形式化零作弊铁律
- 所有二期新模块必须从 `proof/ReSymbol.lean` 可达，`lake build` 返回退出码 `0`；
- 严禁非注释区的 `sorry`、`admit`、自定义 `axiom`、`opaque`；
- 每个必证主定理必须在文件末尾标注 `#print axioms <FullName>`，并通过独立 `lake env lean --stdin` 审计（仅允许 `{propext, Classical.choice, Quot.sound}`）；
- 每个带前提的定理必须附带至少 1 个**非空具体实例化 `example`**（证明前件非空、结论非空洞）。

### 3. Python 仿真与反演新增铁律（堵住一期审查发现的薄弱点）
1. **严禁“外部 Python 接口短路”**：凡涉及“状态通道 vs. 历史通道”的竞争测试（包括 `P7` 收口的 B1/B3/B4 与二期所有新仿真），**两个通道必须同时输入同一个拟合后的神经前向函数**，严禁写 `if checkpoint is None: ... else: state = checkpoint` 绕过历史输入。
2. **严禁反演作弊**：`P11`–`P15` 的方程反演脚本 `inverse_id.py` 必须仅从**带噪训练轨迹**估计方程参数（禁止将真值参数透传给反演器），并在**独立随机流生成的留出轨迹**上计算多步滚动误差与残差指标；同时必须暴露统一的 `fit_identifier(train_data)` / `predict_rollout(model, init_state, ops)` 函数供 `P16` 跨分支 5×5 错配反演直接调用！
3. **固定种子、真实断言、必须含负对照**：默认 `seed = 42`，无弹窗交互，运行时间单脚本 ≤ 60 秒；每个脚本必须包含至少 1 个会触发失败或分离的负对照检验，并按 schema 产出新鲜的 JSON 指标文件。

### 4. 状态回写规范
Agent 仅在亲自跑通对应 Task 的 `verify_gate_v2.py --task <TaskID>`（退出码 `0`）并在回复中贴出真实退出码、`#print axioms` 审计结果及关键指标后，方可将该 Task 在下表中由 `[ ]` 改为 `[x]`。

---

## 二、任务依赖图与进度总账

### 拓扑依赖（8 路全并行结构）
```text
P7 (一期校准收口 + 二期门控器 verify_gate_v2.py + 共享接口/反演协议)
 ├──▶ P8  [A1+A2] 异步/滑行弱半共轭 & 顺序错配致伪 B5              ┐
 ├──▶ P9  [A3]    多因子并发通道 & 位置门控非连续显影               │
 ├──▶ P10 [C]     B5 前后向因果光锥交集 & Early Cutoff & 选择器界   │
 ├──▶ P11 [B-B1]  B1 双线性 ODE / 李生成元 & 相似规范可识别性       ├── 8 路完全正交，
 ├──▶ P12 [B-B2]  B2 算子场 / 动态 Galerkin 方程 & 核谱可识别性     │   可跨会话并行
 ├──▶ P13 [B-B3]  B3 多势阱松弛到重写收敛 & 因果读写集反演          │
 ├──▶ P14 [B-B4]  B4 混合自动机 (C,F,D,G) 方程 & 守卫面反演        │
 └──▶ P15 [B-B5]  B5 离散 Mori-Zwanzig / Volterra 记忆核与反演     ┘
                                                                    ▼
P16 (5×5 跨方程错配反演仲裁 + 一二期全量回归验收 + Phase 1–3 对接指南)
```

### 进度状态总账
| Task ID | 所属板块 | 任务名称 | 前置依赖 | 独占交付路径 | 状态 | 验收摘要 |
| - | - | - | - | - | - | - |
| **P7** | D + 底座 | 一期收口与二期门控协议 | `P0`–`P6` | `ReSymbol/Branches/B1ContinuousFlow.lean`, `branches/B{1,3,4}_*/toy_sim.py`, `core/verify_gate_v2.py`, `core/interface_diagnostics.py`, `core/inverse_id_schema.py` | `[ ]` | — |
| **P8** | A1+A2 | 异步滑行半共轭与伪 B5 | P7 | `ReSymbol/Interface/StutteringAndOrder.lean`, `interface/stuttering_and_order/` | `[ ]` | — |
| **P9** | A3 | 多因子并发与非连续显影 | P7 | `ReSymbol/Interface/FactorizedReadout.lean`, `interface/factorized_readout/` | `[ ]` | — |
| **P10** | C | B5 因果光锥与早停省略 | P7 | `ReSymbol/Branches/B5CausalPruning.lean`, `branches/B5_non_markov_history/causal_pruning/` | `[ ]` | — |
| **P11** | B-B1 | B1 李生成元方程与反演 | P7 | `ReSymbol/Equations/B1Generator.lean`, `equations/B1_generator/` | `[ ]` | — |
| **P12** | B-B2 | B2 动态 Galerkin 方程与反演 | P7 | `ReSymbol/Equations/B2OperatorField.lean`, `equations/B2_operator_field/` | `[ ]` | — |
| **P13** | B-B3 | B3 多势阱松弛与重写反演 | P7 | `ReSymbol/Equations/B3AttractorRewrite.lean`, `equations/B3_attractor_rewrite/` | `[ ]` | — |
| **P14** | B-B4 | B4 混合自动机方程与反演 | P7 | `ReSymbol/Equations/B4HybridAutomaton.lean`, `equations/B4_hybrid_automaton/` | `[ ]` | — |
| **P15** | B-B5 | B5 Mori-Zwanzig 记忆核与反演 | P7 | `ReSymbol/Equations/B5MoriZwanzig.lean`, `equations/B5_mori_zwanzig/` | `[ ]` | — |
| **P16** | 总收敛 | 5×5 错配仲裁与工程指南 | P8–P15 | `core/verify_equation_mismatch.py`, `equations_and_interface_guide.md` | `[ ]` | — |

---

## 三、分任务详细执行操作与硬验收条件

---

### Task P7：一期校准收口（Module D）+ 二期门控与共享协议底座

**前置依赖**：一期 `P0`–`P6` 全过（当前 `main` 已满足）。

#### 1. 需要执行的操作
- **Step P7.1 — 补齐 B1 固定维容量瓶颈推论**（`proof/ReSymbol/Branches/B1ContinuousFlow.lean`）
  - 新增必证定理 `b1_fixed_dim_capacity_obstruction`：若 `d < N`，则不存在任何单射线性映射 `encode : (Fin N → ℝ) →ₗ[ℝ] (Fin d → ℝ)`（或不存在满足左逆的线性编码解码对），并附具体实例化 `example`（`d = 2, N = 3`）及 `#print axioms`。
- **Step P7.2 — 升级 B1 / B3 / B4 玩具网络（消除 D5/D6 外部接口短路）**
  - 修改 `proof/branches/B1_continuous_flow/toy_sim.py`、`B3_sparse_rewrite/toy_sim.py`、`B4_hybrid_switched/toy_sim.py`：
    - 将网络前向改造为**同时接收当前状态特征与历史通道输入**的双通道拟合网络（与 B2 `SlotNet` / B5 `HistoryAttention` 同口径），在训练中通过真实历史与当前态联合样本拟合权重，**彻底移除 `if checkpoint is None` 的外部短路逻辑**，再执行 D6 历史截断与冲突干预测试；
    - 在 B4 的 `toy_sim.py` 中额外增加一个**高斜率平滑门控对照**（如 `sigmoid(β · (x - θ))`，不破坏原有硬阈值主模型），将平滑对照的 D2 峰速比记入 `measurements.smooth_gate_jump_ratio`；
    - 重跑并刷新 `B1/B3/B4` 的 `metrics.json`（并同步核对 `summary.md` 与 `predictions_matrix.md` 中若发生微小变化的实测数值），确保原有 `verify_gate.py --all` 与 `verify_separability.py`（10/10 对）继续 100% 通过！
- **Step P7.3 — 冻结二期共享接口诊断库**（`proof/core/interface_diagnostics.py`）
  实现并自测以下统一探针函数（供 `P8`、`P9` 及未来 `experiment/` Phase 1 共用）：
  - `detect_transition_boundaries(traj, threshold_ratio=0.25)`：沿底层步序列计算相邻状态位移，输出跃迁边界索引与滑行段占比 `stuttering_ratio`；
  - `eval_pseudo_b5_check(token_order_errors, causal_order_errors)`：比较按裸输出序切片与按因果跃迁边界切片的 D1 增长率，返回 `is_pseudo_b5`（输出序发散但因果序闭合）与压缩比 `error_reduction_ratio`；
  - `eval_factor_separation(raw_mixed_spillover, factored_spillover, cross_pos_intervention_acc)`：评估 2×2 因子拆分前后的溢出改善与非连续空白中段跨位写回准确率；
  - `validate_interface_metrics(metrics_dict)`：严格校验 `P8` / `P9` 的 `metrics.json` schema 与有限性。
- **Step P7.4 — 冻结二期方程反演统一协议**（`proof/core/inverse_id_schema.py`）
  定义供 `P11`–`P15` 和 `P16` 共同遵守的数据接口与 schema：
  - 统一轨迹数据集结构 `TrajectoryDataset(train_x, train_u, train_y, test_x, test_u, test_y, meta)`（标准 NumPy 数组格式，维度可按分支包装为 2D/3D 张量并带元信息）；
  - 统一反演结果字典 `validate_id_metrics(metrics_dict)`：强制包含 `branch_id`（`B1`–`B5`）、`seed`、`in_family_rollout_nrmse`（归一化多步滚动误差）、`parameter_recovery_err`（规范不变误差）、`negative_control_err`（至少一组不可识别或错配负对照误差，须显著高于同族误差）、`efficiency_gain`、`identified_structure`；
  - 规定每个 `proof/equations/Bx_*/inverse_id.py` 必须导出统一入口函数：
    - `generate_benchmark_dataset(seed=42)` → 返回标准留出轨迹字典；
    - `fit_and_rollout(dataset)` → 仅使用训练集拟合该分支的控制方程，返回在给定测试集上的归一化多步滚动误差 `nrmse` 及残差诊断（供 `P16` 做 5×5 交叉反演！）。
- **Step P7.5 — 编写二期自动门控脚本**（`proof/core/verify_gate_v2.py`）
  - 复用 `verify_gate.py` 的注释剥离、零 `sorry`/`admit`/`axiom`/`opaque` 扫描与 `lake env lean --stdin` 独立公理审计逻辑；
  - 维护二期 `REQUIRED_V2` 定理清单（覆盖 `P7`–`P15` 全部必证 Lean 定理名），支持 `--task P7|...|P16`、`--all`、`--self-test`；
  - 对 `P11`–`P15` 自动检查 `inverse_id.py` 是否导出了 `generate_benchmark_dataset` 与 `fit_and_rollout` 并校验 `id_metrics.json` 新鲜度与 schema。

#### 2. P7 硬验收条件
```powershell
$env:Path += ";$env:USERPROFILE\.elan\bin"
python d:\Projects\resymbol\proof\core\verify_gate.py --all
python d:\Projects\resymbol\proof\core\verify_gate_v2.py --self-test
python d:\Projects\resymbol\proof\core\verify_gate_v2.py --task P7
```
- 三条命令均退出码 `0`；B1/B3/B4 源码中不再存在历史短路 `if checkpoint is None`。

---

### Task P8（Module A1+A2）：异步/滑行弱半共轭与顺序错配致伪 B5

**前置依赖**：`P7` 验收通过。
**独占路径**：`proof/ReSymbol/Interface/StutteringAndOrder.lean`、`proof/interface/stuttering_and_order/`。

#### 1. 需要执行的操作
- **Step P8.1 — Lean 形式化**（`proof/ReSymbol/Interface/StutteringAndOrder.lean`）
  1. 定义带变长步数与滑行段（Stuttering）的异步系统：每个逻辑操作 `u` 对应一段微步轨迹（`Δτ ≥ 1`），纯读出滑行步满足 `π(h') = π(h)`。
  2. **必证定理 1（`stuttering_semiconj_compose`）**：证明只要每个概念跃迁段满足事件边界半共轭、且其间插入任意有限步滑行读出保持 `π` 不变，则复合后的任意长度混合微步序列在事件边界上仍严格满足抽象运动 `ops.foldl Φ (π h)`。
  3. **必证定理 2（`order_mismatch_pseudo_b5`）**：构造具体可满足的 Star-Graph / 反向规划微世界（底层为严格闭合的有限状态转移），证明：① 按真实因果序观测时存在精确零误差闭合算子 `Φ`；② 按语言线性输出序逐 token 切片时，直接满足 `ReSymbol.B5.b5_no_markov_closure` 的前提，**不存在任何**无记忆转移函数能闭合（严格证明“顺序错配诱发伪 B5”）。
  4. 在 `proof/ReSymbol.lean` 追加 `import ReSymbol.Interface.StutteringAndOrder`，附非空 `example` 与 `#print axioms`。
- **Step P8.2 — 符号与数值验证**（`proof/interface/stuttering_and_order/`）
  - `symbolic_check.py`：验证变长步数（多步进 1 token + 1 步跨多 token 滑行）的事件边界投影不变性，以及 Star-Graph 反向因果序与输出序的互信息/熵差。
  - `toy_sim.py`：构造一个“Star-Graph 首步前瞻（在瓶颈 token 内跑 `r = 4` 次共享权重 Loop）+ 后续 6 个滑行读出 token”的合成 Loop 网络，调用 `core/interface_diagnostics.py` 实测：① 跃迁边界检测能精准分离出瓶颈 loop 步与滑行 token（`stuttering_ratio ≥ 0.5`）；② 按裸输出 token 序跑 D1 触发发散/伪 B5，按跃迁边界对齐后 D1 恢复有界闭合（`is_pseudo_b5 == True` 且 `error_reduction_ratio ≥ 5.0`）；③ 负对照：对真 B5（追溯修改）轨迹即使做边界对齐仍无法消除闭合误差。输出 `metrics.json` 与精简 `summary.md`。

#### 2. P8 硬验收条件
```powershell
python d:\Projects\resymbol\proof\core\verify_gate_v2.py --task P8
```
- 退出码 `0`；两项必证 Lean 定理通过公理审计；`metrics.json` 通过 `validate_interface_metrics` 且满足 `is_pseudo_b5 == True`、`error_reduction_ratio ≥ 5.0`。

---

### Task P9（Module A3）：多因子并发通道与位置门控非连续显影

**前置依赖**：`P7` 验收通过。
**独占路径**：`proof/ReSymbol/Interface/FactorizedReadout.lean`、`proof/interface/factorized_readout/`。

#### 1. 需要执行的操作
- **Step P9.1 — Lean 形式化**（`proof/ReSymbol/Interface/FactorizedReadout.lean`）
  1. 定义二因子（或 `m` 因子）并行演化系统 `Z = S₁ × S₂`（通道 1 高频更新，通道 2 为非连续约束/后台持久态），以及受结构位置 `p : Pos` 控制的门控读出 `gatedReadout (p : Pos) (z : S₁ × S₂)`。
  2. **必证定理 1（`factorized_product_semiconj`）**：证明并行独立演化的乘积系统在两通道分别半共轭时构成联合半共轭，且在非显影位置 `p ∉ activePos` 改变通道 2 不影响当前输出，但到达目标位置 `p ∈ activePos` 时精确决定输出（形式化押韵/藏头后台常驻与非连续显影）。
  3. **必证定理 2（`unfactored_aliasing_obstruction`）**：构造具体实例（通道 1 为连续平移 B1、通道 2 为离散位翻转 B3，叠加进同一读出向量），证明若不先拆分通道，单通道探针测得的非目标溢出严格大于 `0`（破坏 B3 零溢出）且剂量响应破坏单调线性（破坏 B1 平滑性）。
  4. **必证定理 3（`factorial_2x2_recovery`）**：证明在 2×2 正交因子操纵下，沿固定另一因子的差分算子精确消去混叠项，分别无损恢复通道 1 与通道 2 的纯更新效应。
  5. 在 `proof/ReSymbol.lean` 追加 `import ReSymbol.Interface.FactorizedReadout`，附非空 `example` 与 `#print axioms`。
- **Step P9.2 — 符号与数值验证**（`proof/interface/factorized_readout/`）
  - `symbolic_check.py`：用 SymPy 验证多因子线性/非线性叠加投影在 2×2 差分下的正交分离与残差消去（含强非线性耦合作为负对照）。
  - `toy_sim.py`：构建一个同时运行“周期性非连续约束（每第 4 个 token 显影的离散槽位/押韵目标）× 连续语义漂移”的合成双因子网络；调用 `interface_diagnostics.py` 与 `diagnostics.py` 实测：① 未拆分前单 token 激活呈现混叠溢出；② 经 2×2 差分拆分后，两通道分别准确恢复各自对应的 B3 / B1 特征；③ **空白中段跨位因果写回**：在第 2 个 token（非显影位）仅替换后台约束通道状态，第 2–3 个 token 语义输出保持不变、第 4 个 token 精确按新约束翻转（`cross_pos_intervention_acc ≥ 0.95`）。输出 `metrics.json` 与 `summary.md`。

#### 2. P9 硬验收条件
```powershell
python d:\Projects\resymbol\proof\core\verify_gate_v2.py --task P9
```
- 退出码 `0`；三项 Lean 定理通过公理审计；`metrics.json` 满足 `factored_spillover < 0.25 * raw_mixed_spillover` 且 `cross_pos_intervention_acc ≥ 0.95`。

---

### Task P10（Module C）：B5 因果光锥交集裁剪、Early Cutoff 与选择器代价界

**前置依赖**：`P7` 验收通过。
**独占路径**：`proof/ReSymbol/Branches/B5CausalPruning.lean`、`proof/branches/B5_non_markov_history/causal_pruning/`。

#### 1. 需要执行的操作
- **Step P10.1 — Lean 形式化**（`proof/ReSymbol/Branches/B5CausalPruning.lean`）
  1. 定义有限拓扑序依赖图（DAG，节点为 `Fin n`，每个节点 `v` 仅依赖更小编号的父节点集合 `deps v` 与外部事件输入 `env v`，通过良基/强归纳定义全图求值 `evalDAG env v`）。
  2. **必证定理 1（`causal_cone_intersection_exact`）**：定义受修改节点 `e` 影响的前向锥 `Fwd e` 与查询 `q` 依赖的后向锥 `Bwd q`；定义局部增量重算函数 `incrementalEval`（仅在 `v ∈ Fwd e ∩ Bwd q` 上重新求值，其余节点直接读取旧缓存 `oldCache v`）。证明在 `q` 处增量求值结果与从头全图重算 `evalDAG env' q` **逐位严格相等**。
  3. **必证定理 2（`early_cutoff_exactness`）**：若在重算节点 `u` 时发现新值等于旧缓存 `evalDAG env' u = evalDAG env u`，则将 `u` 从继续传播的脏集合中移除（早停截断）后，下游任意查询 `q` 的求值结果仍与全图重算严格相等。
  4. **必证定理 3（`selector_net_speedup_iff`）**：给定全图节点数 `T`、实际重算集大小 `m`、单节点计算价 `c_node > 0` 与选择器/索引开销 `c_sel ≥ 0`，证明增量引擎严格省算力当且仅当 `c_sel + m * c_node < T * c_node`；并附两条反例推论：`m = T`（全依赖查询）或 `c_sel ≥ T * c_node`（选择器退化为全扫描）时净节省 `≤ 0`。
  5. 在 `proof/ReSymbol.lean` 追加 `import ReSymbol.Branches.B5CausalPruning`，附非空具体 DAG `example` 与 `#print axioms`。
- **Step P10.2 — 符号与数值验证**（`proof/branches/B5_non_markov_history/causal_pruning/`）
  - `symbolic_check.py`：用 SymPy 推导不同图稀疏度与选择器复杂度（$O(1)$ 哈希索引 vs $O(\log T)$ 树索引 vs $O(T)$ 线性扫描）下的净加速相变临界曲线，含 $O(T)$ 选择器无收益的负对照。
  - `pruning_sim.py`：在随机稀疏依赖 DAG（`T ∈ {32, 128, 512}`，含单点追溯修改与 Early Cutoff 阈值门节点）上运行增量引擎 vs 全量重算，硬断言查询结果 100% 精确一致（`exact_match_rate == 1.0`），记录 `cone_fraction`、`early_cutoff_extra_savings` 及带选择器开销的净加速比，输出 `metrics.json` 与 `summary.md`。

#### 2. P10 硬验收条件
```powershell
python d:\Projects\resymbol\proof\core\verify_gate_v2.py --task P10
```
- 退出码 `0`；三项 Lean 定理通过公理审计；`exact_match_rate == 1.0` 且稀疏图（`T = 512`）上带 $O(1)$ 选择器的净计算节省 `≥ 70%`。

---

### Task P11（Module B-B1）：B1 受控双线性 ODE / 李生成元与反演可识别性

**前置依赖**：`P7` 验收通过。
**独占路径**：`proof/ReSymbol/Equations/B1Generator.lean`、`proof/equations/B1_generator/`。

#### 1. 需要执行的操作
- **Step P11.1 — Lean 形式化**（`proof/ReSymbol/Equations/B1Generator.lean`）
  1. **必证定理 1（`b1_gauge_conjugacy_invariance`）**：给定有限维可逆线性变换（规范变换）`P : X ≃ₗ[ℝ] X`，证明对任意仿射/线性算子族 `A_u`，共轭系统 `P ∘ A_u ∘ P⁻¹` 在观测映射共轭后产生完全相同的任意多步轨迹与特征多项式/迹（即矩阵元素本身只可识别到相似群规范等价，不可把坐标当唯一物理量）。
  2. **必证定理 2（`b1_euler_discretization_bound`）**：证明离散残差步 `I + Δτ · L` 与指数流 `NormedSpace.exp ℝ (Δτ • L)`（或截断泰勒二阶界）之间的单步误差受 $C \cdot (\Delta\tau)^2 \|L\|^2$ 控制（在 `Δτ · ‖L‖ ≤ 1` 条件下给出显式常数 `C`），建立 Loop Transformer 离散步到连续 ODE 的严格极限桥梁。
  3. 追加 `import ReSymbol.Equations.B1Generator` 到 `proof/ReSymbol.lean`，附 `example` 与 `#print axioms`。
- **Step P11.2 — 符号与反演脚本**（`proof/equations/B1_generator/`）
  - `symbolic_check.py`：SymPy 验证 2D/3D 非交换生成元 $[L_a, L_b] \neq 0$ 的 BCH 二阶项与相似变换下迹/特征值不变性。
  - `inverse_id.py`：实现 `generate_benchmark_dataset(seed=42)`（带噪 4D 连续仿射/指数流轨迹）与 `fit_and_rollout(dataset)`（通过正则化最小二乘反演各动作矩阵 $A_u, b_u$ 及矩阵对数近似生成元 $L_u$）；检验规范不变特征值误差 `< 0.05`、同族多步滚动 `in_family_rollout_nrmse < 0.05`；**负对照**：隐藏不可观测子空间或打乱操作标签后反演误差暴增。输出 `id_metrics.json` 与 `summary.md`。

#### 2. P11 硬验收条件
```powershell
python d:\Projects\resymbol\proof\core\verify_gate_v2.py --task P11
```

---

### Task P12（Module B-B2）：B2 动态 Galerkin 算子方程与核谱可识别性

**前置依赖**：`P7` 验收通过。
**独占路径**：`proof/ReSymbol/Equations/B2OperatorField.lean`、`proof/equations/B2_operator_field/`。

#### 1. 需要执行的操作
- **Step P12.1 — Lean 形式化**（`proof/ReSymbol/Equations/B2OperatorField.lean`）
  1. **必证定理 1（`b2_galerkin_projection_exact`）**：若抽象算子 `K : (ι →₀ ℝ) →ₗ[ℝ] (ι →₀ ℝ)` 保持有限活跃子集 `S : Finset ι` 对应的有限支撑子空间不变，则全空间上的多步算子迭代严格等于限制在 `S → ℝ` 上的有限维 Galerkin 矩阵方程迭代。
  2. **必证定理 2（`b2_gram_spectrum_gauge_invariant`）**：对任意线性等距同构 `U : H₁ ≃ₗᵢ[ℝ] H₂`，有限状态集合 `{x_i}` 经 `U` 变换后的内积 Gram 矩阵 `⟨U x_i, U x_j⟩ = ⟨x_i, x_j⟩` 逐项严格相等，证明响应核 Gram 谱是跨载体唯一可识别的不变量。
  3. 追加 `import ReSymbol.Equations.B2OperatorField` 到 `proof/ReSymbol.lean`，附 `example` 与 `#print axioms`。
- **Step P12.2 — 符号与反演脚本**（`proof/equations/B2_operator_field/`）
  - `symbolic_check.py`：SymPy 验证正交基底变换下的 Galerkin 协变性与 Gram 矩阵不变性。
  - `inverse_id.py`：实现 `generate_benchmark_dataset(seed=42)`（变实体数 $N \in \{4, 8, 12\}$ 带噪局部帽函数/核场演化轨迹）与 `fit_and_rollout(dataset)`（自适应提取活跃基支撑并拟合稀疏 Galerkin 转移算子）；验证 Gram 矩阵重构误差 `< 0.05`、同族 `in_family_rollout_nrmse < 0.05`；**负对照**：强行压到固定 4 维瓶颈拟合 $N=12$ 场时误差剧增。输出 `id_metrics.json` 与 `summary.md`。

#### 2. P12 硬验收条件
```powershell
python d:\Projects\resymbol\proof\core\verify_gate_v2.py --task P12
```

---

### Task P13（Module B-B3）：B3 多势阱吸引子松弛方程与因果读写集反演

**前置依赖**：`P7` 验收通过。
**独占路径**：`proof/ReSymbol/Equations/B3AttractorRewrite.lean`、`proof/equations/B3_attractor_rewrite/`。

#### 1. 需要执行的操作
- **Step P13.1 — Lean 形式化**（`proof/ReSymbol/Equations/B3AttractorRewrite.lean`）
  1. **必证定理 1（`b3_potential_well_contraction`）**：对二值/正交码点附近的一维或二维双势阱梯度松弛迭代（如带步长 `η` 的三次势阱 $x_{n+1} = x_n - \eta \nabla V(x_n)$，其中 $V(x) = \frac{1}{4}(x^2 - 1)^2$），证明存在显式吸引盆半径与步长区间，使盆内任意扰动点经迭代严格向码点 `±1` 单调收缩（从连续动力学解释离散吸引子形成）。
  2. **必证定理 2（`b3_minimal_write_set_identifiable`）**：给定黑盒状态转移 `T : (E → V) → (E → V)`，定义由观测轨迹诱导的经验变化集 `W_obs = {e | ∃ s, T s e ≠ s e}`，证明 `W_obs` 是任何精确实现 `T` 的 `LocalRewriteOp` 写集 `W` 的最小下界（`W_obs ⊆ W`），从而写集具有唯一可识别的最小支撑。
  3. 追加 `import ReSymbol.Equations.B3AttractorRewrite` 到 `proof/ReSymbol.lean`，附 `example` 与 `#print axioms`。
- **Step P13.2 — 符号与反演脚本**（`proof/equations/B3_attractor_rewrite/`）
  - `symbolic_check.py`：SymPy 验证双势阱 $V(x) = \frac{1}{4}(x^2 - 1)^2$ 的驻点、Hessian 稳定性（`±1` 稳定、`0` 不稳定）及迭代步长稳定域。
  - `inverse_id.py`：实现 `generate_benchmark_dataset(seed=42)`（带噪多势阱嵌入 + 8 实体局部重写轨迹）与 `fit_and_rollout(dataset)`（自动从轨迹聚类码字、识别最小写集/读集并反演局部查表重写规则）；验证写集精确 F1 `= 1.0`、同族 `in_family_rollout_nrmse < 0.05`；**负对照**：对非局部稠密混洗转移尝试稀疏重写反演时残差暴增。输出 `id_metrics.json` 与 `summary.md`。

#### 2. P13 硬验收条件
```powershell
python d:\Projects\resymbol\proof\core\verify_gate_v2.py --task P13
```

---

### Task P14（Module B-B4）：B4 混合自动机 $(C,F,D,G)$ 方程与守卫面反演

**前置依赖**：`P7` 验收通过。
**独占路径**：`proof/ReSymbol/Equations/B4HybridAutomaton.lean`、`proof/equations/B4_hybrid_automaton/`。

#### 1. 需要执行的操作
- **Step P14.1 — Lean 形式化**（`proof/ReSymbol/Equations/B4HybridAutomaton.lean`）
  1. 形式化确定性混合自动机四元组结构 `HybridAutomaton M X U`（流集合 `C`、连续流 `F`、跳变守卫集 `D`、跳变映射 `G`，要求 `C` 与 `D` 互斥覆盖）。
  2. **必证定理 1（`b4_hybrid_trajectory_unique`）**：在 `C` 与 `D` 互斥覆盖的良定条件下，证明从任意初始混合态 `(m₀, x₀)` 出发的任意长度控制序列存在唯一混合轨迹，且流步保持模态不变、跳变步仅在进入守卫集 `D` 或显式规则修订时触发。
  3. **必证定理 2（`b4_guard_threshold_identifiable`）**：对分段仿射带跳变 `J ≠ 0` 的一维守卫系统，证明只要两条轨迹在阈值 `θ` 左右以间距 `δ` 夹逼且呈现不连续跳变，任何全局唯一精确拟合该系统的阈值 `θ'` 必须满足 `|θ' - θ| ≤ δ`（证明守卫面边界随采样加密唯一可识别）。
  4. 追加 `import ReSymbol.Equations.B4HybridAutomaton` 到 `proof/ReSymbol.lean`，附 `example` 与 `#print axioms`。
- **Step P14.2 — 符号与反演脚本**（`proof/equations/B4_hybrid_automaton/`）
  - `symbolic_check.py`：SymPy 验证分段仿射混合系统在流步与跳变步交替时的敏感度矩阵（Saltation Matrix 概念简化版）与边界局部可识别性。
  - `inverse_id.py`：实现 `generate_benchmark_dataset(seed=42)`（带噪双模态分段仿射 + 守卫跳变 + 规则修订轨迹）与 `fit_and_rollout(dataset)`（从带噪轨迹自动拟合守卫阈值 `θ` 与各模态仿射流参数）；验证阈值恢复误差 `< 0.05`、同族 `in_family_rollout_nrmse < 0.05`；**负对照**：用单模态全局仿射模型拟合该混合轨迹时留出误差显著恶化。输出 `id_metrics.json` 与 `summary.md`。

#### 2. P14 硬验收条件
```powershell
python d:\Projects\resymbol\proof\core\verify_gate_v2.py --task P14
```

---

### Task P15（Module B-B5）：B5 离散 Mori-Zwanzig / Volterra 记忆核与马尔可夫嵌入

**前置依赖**：`P7` 验收通过。
**独占路径**：`proof/ReSymbol/Equations/B5MoriZwanzig.lean`、`proof/equations/B5_mori_zwanzig/`。

#### 1. 需要执行的操作
- **Step P15.1 — Lean 形式化**（`proof/ReSymbol/Equations/B5MoriZwanzig.lean`）
  1. **必证定理 1（`b5_discrete_mori_zwanzig_identity`）**：对任意向量空间/环上的线性算子 `T` 与幂等投影 `P`（补投影 `Q = 1 - P`），严格证明离散 Dyson / Mori-Zwanzig 投影恒等式（对任意 `n : ℕ`）：
     $$P T^{n+1} = (P T P)(P T^n) + \sum_{k=0}^{n-1} \big(P T (Q T)^k Q T P\big)(P T^{n-1-k}) + P T (Q T)^n Q$$
     （精确对应：当前步演化 = 马尔可夫项 + 离散 Volterra 记忆核卷积 + 正交初始残差项！）。
  2. **必证定理 2（`b5_finite_rank_markov_embedding`）**：证明当记忆核具有有限秩几何衰减形态 $K(j) = c \cdot \lambda^j$（或有限个模态之和）时，通过引入有限维辅助变量 `m_t`，原非马尔可夫 Volterra 递推方程严格等价于增广状态 `(s_t, m_t)` 上的**闭合一阶马尔可夫递推方程组**（与一期 `b5_minimal_memory_restoration` 遥相呼应）。
  3. 追加 `import ReSymbol.Equations.B5MoriZwanzig` 到 `proof/ReSymbol.lean`，附具体 `2×2` 块矩阵实例化 `example` 与 `#print axioms`。
- **Step P15.2 — 符号与反演脚本**（`proof/equations/B5_mori_zwanzig/`）
  - `symbolic_check.py`：SymPy 在具体 `3×3` 块矩阵上直接展开验证离散 Mori-Zwanzig 恒等式到 `n = 6`，并验证 `P T Q = 0` 时记忆核自动归零（退化回马尔可夫闭合，负对照）。
  - `inverse_id.py`：实现 `generate_benchmark_dataset(seed=42)`（带隐变量投影生成的带噪非马尔可夫 Volterra 记忆轨迹）与 `fit_and_rollout(dataset)`（拟合马尔可夫项 + 有限滞后/低秩 Volterra 记忆核）；验证记忆核权重恢复误差 `< 0.05`、同族 `in_family_rollout_nrmse < 0.05`；**负对照**：截断记忆核仅留 1 步马尔可夫项时多步滚动误差暴增。输出 `id_metrics.json` 与 `summary.md`。

#### 2. P15 硬验收条件
```powershell
python d:\Projects\resymbol\proof\core\verify_gate_v2.py --task P15
```

---

### Task P16：5×5 跨方程错配反演仲裁、全量回归验收与工程对接指南

**前置依赖**：`P7`–`P15` 全部标记 `[x]` 且通过各自门控。
**独占路径**：`proof/core/verify_equation_mismatch.py`、`proof/equations_and_interface_guide.md`。

#### 1. 需要执行的操作
1. **编写并运行 `proof/core/verify_equation_mismatch.py`**：
   - 自动导入 `P11`–`P15` 各自的 `generate_benchmark_dataset` 与 `fit_and_rollout`；
   - 运行完整的 **5×5 交叉反演矩阵**（行 = 真实轨迹来源 `B1`–`B5`，列 = 反演使用的候选控制方程 `B1`–`B5`），记录每个 `(true_branch, model_branch)` 的留出多步滚动 `nrmse`；
   - **硬断言**：
     - 对角线（真方程拟合真轨迹）全部满足 `nrmse < 0.05`；
     - 对每一行 `i`，真方程 `i` 的误差**严格小于**任意非对角错配方程（或对可包含特例如 B2 包含 B1、B5 包含无记忆情形，必须满足**奥卡姆复杂度惩罚后的 BIC/AIC 或专用结构残差判据严格胜出**，并在脚本中明确写出统一的、不依赖分支 ID 的选择判据！）；
     - 内置负对照：打乱轨迹时间顺序或注入错误标签时，反演匹配失败。
2. **撰写精简工程对接指南 `proof/equations_and_interface_guide.md`（≤ 3 页）**：
   - 汇总 **Phase 1 接口去混叠操作规程**（跃迁边界检测 → 伪 B5 排雷 → 2×2 多因子拆分）；
   - 汇总 **5 套标准动力学方程族对照表 + 5×5 实测错配反演矩阵**；
   - 汇总 **B5 因果光锥省略与 Selector 盈亏阈值查表**，直接交给 `experiment/` Phase 1–3 调用。
3. **执行一二期全量回归验收**，更新本文档状态总账。

#### 2. P16 硬验收条件
```powershell
$env:Path += ";$env:USERPROFILE\.elan\bin"
python d:\Projects\resymbol\proof\core\verify_gate.py --all
python d:\Projects\resymbol\proof\core\verify_gate_v2.py --all
python d:\Projects\resymbol\proof\core\verify_equation_mismatch.py
```
- 三条命令均退出码 `0`；
- 整个 `proof/ReSymbol/` 下零 `sorry`、零 `admit`、零自定义 `axiom`、零 `opaque`；
- 5×5 跨方程反演仲裁 5/5 行正确锁定真控制方程。

---

## 四、跨会话派发二期 Agent 的标准指令模板

在新会话中派发 `P7`–`P16` 任意子任务时，直接复制以下指令（替换 `<TaskID>`）：

```text
请先完整阅读 d:\Projects\resymbol\proof\EXECUTION_PLAN_V2.md，严格按照全局铁律与验收条件执行 Task <TaskID>。
要求：
1. 严禁跳过任何必证 Lean 定理、非空 example、负对照检验或 schema 校验；严禁使用 sorry/admit/自定义 axiom/opaque；严禁运行 lake update。
2. Python 仿真严禁使用外部 if/else 绕过历史输入短路，方程反演严禁透传真值参数。
3. 仅修改 Task <TaskID> 规定的独占路径（以及在 proof/ReSymbol.lean 追加单行 import），不得破坏一期门控。
4. 完成后必须亲自运行 verify_gate_v2.py --task <TaskID>（P7/P16 还需同时跑一期 verify_gate.py --all），在回复中贴出真实退出码、#print axioms 审计输出与关键实测指标，全过后再将 EXECUTION_PLAN_V2.md 状态总账中 Task <TaskID> 改为 [x]。
```
