# ReSymbol `proof/` 路线分步执行与硬验收计划书

> **用途**：供跨会话、多 Agent 协作执行 `proof/` 轨道任务时的**唯一权威执行规范**。
> **核心目标**：明确每个子任务的前置依赖、精确产出、独占写入边界与**机器可校验的硬验收门控**，杜绝跳步、空洞定理、`sorry` 混过、硬编码伪验证及误报完成。

---

## 一、全局铁律（所有 Agent 必须无条件遵守）

### 1. 环境与仓库约束
1. **Lean 工具链已锁定**：`proof/lean-toolchain` 为 `leanprover/lean4:v4.36.0`，`proof/lakefile.toml` 锁定 `mathlib v4.36.0` 且已下载全部 9,117 个预编译 `.olean` 缓存。
   - **严禁执行 `lake update`**（会破坏版本锁定并导致从源码重编 mathlib）。
   - Windows PowerShell 运行 `lake` / `lean` 前必须确保 PATH 包含 elan：
     ```powershell
     $env:Path += ";$env:USERPROFILE\.elan\bin"
     ```
2. **严禁在 `proof/` 内执行 `git init`**（父目录 `d:\Projects\resymbol` 已是 git 仓库）。
3. **跨会话防冲突（独占写入区）**：
   - `P1`–`P5` 并行执行时，各 Agent **只允许写入自己分支的独占目录与独占 Lean 文件**；
   - **严禁在 `P1`–`P5` 中互相修改其他分支文件或 `proof/core/`**；
   - 关于 `proof/ReSymbol.lean` 根入口的导入：每个任务在完成时允许将**自己独占的模块**追加到 `proof/ReSymbol.lean`（单行追加，勿改动他人行），并在提交验收前运行完整 `lake build`。

### 2. Lean 4 形式化零作弊验收铁律
任何声明“完成”的 Lean 模块必须同时满足以下全部条件，缺一不可：
1. **可达性**：模块必须被 `proof/ReSymbol.lean` 直接或间接 `import`，并在 `d:\Projects\resymbol\proof` 下执行 `lake build` 返回 **退出码 0**。
2. **零占位符**：文件中禁止出现任何 `sorry`、`admit` 或自定义 `axiom`（注释中的说明文字除外，且不允许用 `by sorry` / `opaque` 绕过证明）。
3. **公理审计**：文件末尾必须对本任务要求的**每一个主定理**写明 `#print axioms <TheoremFullName>`（或通过独立校验脚本执行），输出仅允许包含 Lean 标准公理子集：`{propext, Classical.choice, Quot.sound}`（或无公理）。
4. **非空洞性**：主定理必须严格匹配本计划书规定的数学对象与非平凡结论，禁止用 `True`、恒等重言式或过强导致前件不可满足的假设（凡有前提假设的定理，必须附带至少一个可满足的**具体实例化 `example`** 证明前提非空！）。

### 3. Python 符号与数值验证零作弊铁律
任何 Python 脚本（`symbolic_check.py` / `toy_sim.py`）必须同时满足：
1. **非交互可复现**：直接运行 `python <script>` 返回 **退出码 0**；所有随机过程必须固定随机种子（默认 `seed = 42`），不得弹窗绘图或等待用户输入。
2. **真实断言 + 负对照**：禁止只 `print("ok")`；必须使用 `assert` 校验关键数值/符号性质，且**必须包含至少一个负对照或反例检验**（证明检验逻辑本身能抓出错误，不会对任意输入都返回通过）。
3. **统一探测接口与机器可读输出**：`B1`–`B5` 的 `toy_sim.py` 必须**真实训练/拟合**一个小型神经网络（可用纯 PyTorch 或 NumPy MLP/RNN，在单机 CPU 或 4090 上 60 秒内可跑完），调用 `proof/core/diagnostics.py` 的统一 D1–D6 探针函数，并将实测结果写入本分支目录的 `metrics.json`。**严禁手写或硬编码 `metrics.json` 数值**。

### 4. 禁止误报完成的回写规则
Agent 在向用户报告某 Task 完成前，**必须**：
1. 亲自执行该 Task 的全部验收命令（以及自 P0 完成后运行 `python proof/core/verify_gate.py --task <TaskID>`）；
2. 在回复中贴出关键命令的**真实退出码、主定理 `#print axioms` 摘要、以及 `metrics.json` 核心数值**；
3. 仅当全部门控项通过后，才将本文档第二部分状态总账中对应 Task 的 `[ ]` 改为 `[x]`，并填写简短验收记录。若某项未通过，必须如实报告阻塞点，禁止标记完成。

---

## 二、任务依赖图与状态总账

### 依赖关系（严格拓扑顺序）
```text
P0 (公共形式化核心 + 统一 D1–D6 诊断库 + 自动门控脚本)
 ├──▶ P1 (B1 固定/低维连续流)          ┐
 ├──▶ P2 (B2 可变维函数空间)           │
 ├──▶ P3 (B3 稀疏局部图重写/状态机)    ├── 互不依赖，可跨会话完全并行
 ├──▶ P4 (B4 连续-离散混合切换)        │
 └──▶ P5 (B5 强历史依赖/不可闭合零假说)┘
                                       ▼
P6 (5×6 跨分支可区分性仲裁 + 全量门控校验 + predictions_matrix.md)
```

### 进度状态总账
| Task ID | 任务名称 | 前置依赖 | 独占交付路径 | 状态 | 验收摘要（完成后由执行 Agent 填写） |
| - | - | - | - | - | - |
| **P0** | 公共核心与门控底座 | 无 | `ReSymbol/Core/`, `core/` | `[x]` | 当前工作树 lake build、两份脚本、自测及 P0 门控均返回 0。9 项公理审计均仅用三项标准公理。反例的最坏误差下界为 1，成本扫参覆盖 315 组。 |
| **P1** | B1 固定/低维连续流 | P0 | `ReSymbol/Branches/B1ContinuousFlow.lean`, `branches/B1_continuous_flow/` | `[x]` | P1 门控返回 0。3 项定理通过公理审计。扰动 R²=0.99999，维数比 1.00，状态主导率 1.00。 |
| **P2** | B2 可变维函数空间 | P0 | `ReSymbol/Branches/B2VariableDimFunc.lean`, `branches/B2_variable_dim_func/` | `[x]` | P2 门控返回 0。3 项定理通过公理审计。扰动 R²>0.99999，维数比 5.87，归类 scaling。 |
| **P3** | B3 稀疏局部图重写 | P0 | `ReSymbol/Branches/B3SparseRewrite.lean`, `branches/B3_sparse_rewrite/` | `[x]` | P3 门控返回 0。5 项审计仅用标准公理。反馈码字阶跃峰速比 40，非目标溢出 0，稀疏率 0.875。 |
| **P4** | B4 连续-离散混合切换 | P0 | `ReSymbol/Branches/B4HybridSwitched.lean`, `branches/B4_hybrid_switched/` | `[x]` | P4 门控返回 0。2 项定理通过公理审计。D2 模态跳变峰速比 50.36，600 个修订分叉两臂准确率及位置不变度均为 1。 |
| **P5** | B5 强历史不可闭合 | P0 | `ReSymbol/Branches/B5NonMarkovHistory.lean`, `branches/B5_non_markov_history/` | `[x]` | P5 门控返回 0。不可闭合定理无公理依赖，Nerode 商最小性仅用三项标准公理。误差增长 36 倍，截断下降 0.495，状态主导率 0。 |
| **P6** | 跨分支仲裁与预言总表 | P1–P5 | `core/verify_separability.py`, `predictions_matrix.md` | `[x]` | 全量门控、P6 单项门控、独立仲裁均返回 0。24 项公理审计通过。10/10 对各分离 2–4 个维度。[30 项预言、证伪判据与 Phase 2 决策树](predictions_matrix.md) |

本轮在当前工作树的 `proof/` 目录下使用锁定的 Lean 与 mathlib v4.36.0 验收。P1 的谱半径负对照使用不稳定特征方向上的非零误差或持续激励。初始误差也可能完全落在稳定子空间，具体反例见[符号检验](branches/B1_continuous_flow/symbolic_check.py)。五份种子为 42 的指标在独立临时目录重跑后均逐字节一致，每次训练与探测耗时 0.26–0.33 秒。

---

## 三、分任务详细执行手册与验收条件

---

### Task P0：公共形式化基础、统一诊断库与自动门控器

**前置依赖**：无（必须在 `P1`–`P5` 启动前全部通过）。

#### 1. 需要执行的操作
- **Step P0.1 — Lean 近似解耦与探针幻觉定理**（`proof/ReSymbol/Core/Decoupling.lean`）
  1. 定义带度量的近似单步解耦（`ApproxDecoupling`）：给定状态空间 `(S, dist)`、读出 `π : H → S`、底层演化 `F : H → U → H`、抽象算子 `Φ : S → U → S`，若每步交换误差 `≤ ε` 且 `Φ (·) u` 关于状态满足 Lipschitz 常数 `L ≥ 0`。
  2. **必证定理 1（`approx_decoupling_rollout_bound`）**：证明 `k` 步滚动误差上界：
     - 通用形式：`dist (π (ops.foldl F h)) (ops.foldl Φ (π h)) ≤ ε * (∑ i ∈ Finset.range ops.length, L ^ i)`；
     - 附带推论：`L = 1` 时上界退化为 `ops.length * ε`（线性增长）；`L < 1` 时一致有界于 `ε / (1 - L)`。
  3. **必证定理 2（`probe_illusion_counterexample`）**：构造具体反例系统（非抽象假设），证明存在读出 `π` 使单步静态状态可完美区分/解码，但对任意无记忆算子 `Φ`，一步交换误差下界严格大于 0（证明“静态可解码 ≠ 推理运动已解耦”）。
  4. 提供至少 1 个非空 `example` 实例化 `ApproxDecoupling`。

- **Step P0.2 — Lean 重建模冗余理论界**（`proof/ReSymbol/Core/Redundancy.lean`）
  1. 定义两种执行 `k` 步推理的抽象成本模型（基于非负实数或自然数代价）：
     - **逐符号重建模模式** `remodelingCost (k : ℕ) (c_enc c_step c_dec : ℝ)`：每步都需执行符号编码/还原 `c_enc`、内部更新 `c_step`、重符号化读出 `c_dec`（若考虑历史上下文增长，再附带线性增长项 `c_ctx * i` 的版本 `remodelingCostWithContext`）。
     - **解耦模式** `decoupledCost (k : ℕ) (c_enc c_phi c_dec : ℝ)`：仅首步执行 `c_enc`、末步执行 `c_dec`，中间执行 `k` 次独立算子代价 `c_phi`。
  2. **必证定理 3（`decoupled_strictly_cheaper_threshold`）**：在 `c_enc + c_dec > 0` 且 `c_phi ≤ c_step`（或给出精确差值条件 `c_phi < c_step + c_enc + c_dec`）时，给出严格显式阈值 `k₀`，证明对所有 `k > k₀` 均有 `decoupledCost < remodelingCost`，并证明带上下文增长项时节省比例随 `k → ∞` 渐近趋于最优界。

- **Step P0.3 — Python 统一 D1–D6 诊断库**（`proof/core/diagnostics.py`）
  冻结供 `B1`–`B5` 共同调用的探测接口与 `metrics.json` 规范，必须实现以下 6 个函数并统一输出标准字典：
  - `eval_d1_closure(rollout_errors_by_step)` → 输出 `step1_err`, `stepk_err`, `growth_ratio`, `regime`（`bounded` / `linear` / `divergent`）
  - `eval_d2_perturbation(deltas, state_responses)` → 输出 `smoothness_r2`, `step_jump_ratio`, `monotone_score`, `regime`（`smooth` / `attractor_step` / `mode_switch`）
  - `eval_d3_dim_scaling(entity_counts, eff_dims)` → 输出 `slope`, `max_to_min_ratio`, `regime`（`saturated` / `scaling`）
  - `eval_d4_locality_spillover(delta_matrix, target_mask)` → 输出 `sparsity_ratio`, `off_target_spillover`, `regime`（`dense_global` / `sparse_local`）
  - `eval_d5_rule_revision(continue_match, restart_match, state_drift_on_revision)` → 输出 `continue_acc`, `restart_acc`, `state_invariance`, `regime`（`operator_switch` / `full_state_rewrite` / `no_separation`）
  - `eval_d6_history_conflict(truncation_drop, conflict_follows_state_rate)` → 输出 `truncation_drop`, `state_dominance`, `regime`（`state_closed` / `history_dependent`）
  - 统一校验函数 `validate_metrics_schema(metrics_dict)`：强制检查 `branch_id`、`seed`、`d1`..`d6` 及 `efficiency`（`neural_flops_proxy`, `decoupled_flops_proxy`, `neural_state_bytes`, `decoupled_state_bytes`）全部字段齐全且无 `NaN`/`Inf`。

- **Step P0.4 — Python 公共符号验证与自动门控校验器**
  1. `proof/core/decoupling_criterion.py`：用 SymPy 验证几何级数滚动上界公式，并用 NumPy 构造 `L < 1`、`L = 1`、`L > 1` 及“探针幻觉反例”4 组数值验证（含 `assert`）。
  2. `proof/core/remodeling_redundancy.py`：用 SymPy 推导盈亏平衡步数 `k₀`，并用数值扫参验证不同上下文长度下的冗余占比（含 `assert`）。
  3. **`proof/core/verify_gate.py`**：命令行门控脚本，支持 `--task P0|P1|P2|P3|P4|P5|P6` 及 `--all`，自动执行：
     - 静态扫描目标 Lean 文件中是否存在非注释的 `sorry`、`admit`、自定义 `axiom`（发现即退出码非 0）；
     - 检查目标 Lean 模块是否在 `proof/ReSymbol.lean` 中被导入；
     - 在 `proof/` 下运行 `lake build` 并检查退出码 0；
     - 运行目标任务的全部 Python 脚本并检查退出码 0；
     - 若为 `P1`–`P5`，自动加载对应 `metrics.json` 并执行 `validate_metrics_schema`；
     - 若为 `P6`，自动运行 `verify_separability.py` 并检查 `predictions_matrix.md` 非空且包含全部 `B1`–`B5`。
  4. `proof/core/summary.md`：1 页以内精炼摘要。

#### 2. P0 硬验收条件
全部以下命令退出码均为 `0`：
```powershell
$env:Path += ";$env:USERPROFILE\.elan\bin"
Push-Location d:\Projects\resymbol\proof
lake build
Pop-Location
python d:\Projects\resymbol\proof\core\decoupling_criterion.py
python d:\Projects\resymbol\proof\core\remodeling_redundancy.py
python d:\Projects\resymbol\proof\core\verify_gate.py --task P0
```
- `Decoupling.lean` 与 `Redundancy.lean` 中的 `#print axioms` 仅含标准公理；
- `verify_gate.py` 必须自带自测选项 `--self-test`（临时构造含 `sorry` 字符串和缺失字段 JSON 的内存/临时测试，验证门控器确实会拒绝作弊样本！）。

---

### Task P1（分支 B1）：固定/低维连续流形动力系统

**前置依赖**：`P0` 验收通过。
**独占路径**：`proof/ReSymbol/Branches/B1ContinuousFlow.lean`、`proof/branches/B1_continuous_flow/`。

#### 1. 需要执行的操作
- **Step P1.1 — Lean 形式化**（`proof/ReSymbol/Branches/B1ContinuousFlow.lean`）
  1. 定义固定维欧氏/赋范空间上的连续仿射/线性算子系统 `ContinuousFlowSystem`（如状态 `ℝ^d` 或抽象 `NormedAddCommGroup` + 连续线性算子族 `A_u` 与偏移 `b_u`）。
  2. **必证定理 1（`b1_perturbation_lipschitz`）**：证明对初态施加微扰动 `δ` 后，经 `k` 步演化状态偏离严格受 `‖δ‖ * L^k` 控制（连续平滑无跳变，对应预言 D2）。
  3. **必证定理 2（`b1_noncomm_witness`）**：在 `d = 2`（如旋转 + 平移或剪切）上构造具体实例，证明连续线性算子族可严格实现顺序敏感的非交换操作（`Φ(Φ(s, a), b) ≠ Φ(Φ(s, b), a)`），同时保持可组合性。
  4. **必证定理 3（`b1_storage_fixed_dim`）**：证明该系统的状态存储维数恒为常数 `d`（不随操作步数 `k` 增长，对应预言 D3 饱和特征与 O(1) 步长状态存储）。
  5. 在 `proof/ReSymbol.lean` 追加 `import ReSymbol.Branches.B1ContinuousFlow`，并附 `#print axioms`。

- **Step P1.2 — 符号推导**（`proof/branches/B1_continuous_flow/symbolic_check.py`）
  - 使用 SymPy 对 2D/4D 连续线性/仿射群（旋转、缩放、平移）验证：① 复合算子闭合性；② 非交换子 `[A, B] ≠ 0`；③ 谱半径 `ρ(A) ≤ 1` vs `ρ(A) > 1` 对应的滚动误差有界性与发散对照（负对照：`ρ > 1` 必然发散）。

- **Step P1.3 — 玩具神经网络仿真与探针校准**（`proof/branches/B1_continuous_flow/toy_sim.py`）
  - 构造 4D 连续姿态/物理量演化微世界（含实体数缩放对照组 `N ∈ {2, 4, 8}`，但受限于固定维瓶颈或共享低维坐标）；
  - 训练一个小型神经网络（如 2–3 层 MLP/GRU）拟合多步演化；
  - 用 `proof/core/diagnostics.py` 对该神经网络隐藏态跑完 D1–D6 全部指标，并与“独立低维矩阵算子引擎”对比计算量/状态字节数；
  - 输出 `proof/branches/B1_continuous_flow/metrics.json`（预期显著特征：D2 `smooth`、D3 `saturated`、D4 `dense_global`）。

- **Step P1.4 — 分支摘要**（`proof/branches/B1_continuous_flow/summary.md`）
  - 控制在 1–2 页以内，包含：数学定义、已证 Lean 定理与脚本状态、对应 Phase 3 最优数据结构与算法、以及 D1–D6 预言与证伪条件。

#### 2. P1 硬验收条件
```powershell
python d:\Projects\resymbol\proof\core\verify_gate.py --task P1
```
- 退出码 `0`；零 `sorry`/自定义 `axiom`；`metrics.json` 通过 schema 校验且 D2 呈现平滑连续响应（`smoothness_r2 ≥ 0.85`）、D6 状态闭合主导（`state_dominance ≥ 0.8`）。

---

### Task P2（分支 B2）：可变维函数空间 / 动态基底展开（`vec2vec` 连续可变维分支）

**前置依赖**：`P0` 验收通过。
**独占路径**：`proof/ReSymbol/Branches/B2VariableDimFunc.lean`、`proof/branches/B2_variable_dim_func/`。

#### 1. 需要执行的操作
- **Step P2.1 — Lean 形式化**（`proof/ReSymbol/Branches/B2VariableDimFunc.lean`）
  1. 定义有限支撑函数/动态基底状态空间（例如 `Finsupp ι ℝ` 或 `U_query → ℝ` 的有限基线性组合，状态有效维数定义为支撑集基数 `s.support.card`）。
  2. **必证定理 1（`b2_cross_embedding_invariance`）**：给定两种不同坐标/符号表示 `S₁, S₂` 与保距离同构（或双射线性等价）`e : S₁ ≃ₗ[ℝ] S₂`，证明在 `S₁` 上的抽象算子 `Φ₁` 与共轭诱导算子 `Φ₂ = e ∘ Φ₁ ∘ e⁻¹` 严格构成跨载体半共轭且保持所有查询响应距离（直接形式化 `vec2vec` 类跨空间对齐的核心机制）。
  3. **必证定理 2（`b2_effective_dim_scaling`）**：构造带 `N` 个独立概念基函数的状态注入，证明精确表示 `N` 个独立实体属性所需的最小线性维数 `≥ N`（严格证明有效维度随实体数 `N` 动态伸缩，与 B1 的固定维饱和形成硬区分，对应预言 D3）。
  4. **必证定理 3（`b2_support_growth_bound`）**：证明局部基函数算子作用于支撑集大小 `m` 的状态后，输出支撑集大小可控（局部展开不必然引爆全空间维数）。
  5. 在 `proof/ReSymbol.lean` 追加 `import ReSymbol.Branches.B2VariableDimFunc`，并附 `#print axioms`。

- **Step P2.2 — 符号推导**（`proof/branches/B2_variable_dim_func/symbolic_check.py`）
  - 用 SymPy 验证响应函数空间上的 `L²(μ)` 距离、正交基展开下的 Parseval 等距性（跨基底旋转不改变概念间距离），以及“未采样语境 `μ` 外的差异不可观测”的负对照构造。

- **Step P2.3 — 玩具神经网络仿真与探针校准**（`proof/branches/B2_variable_dim_func/toy_sim.py`）
  - 构造实体数量可变（`N ∈ {2, 4, 8, 12}`）的连续特征场/动态槽位响应微世界，并提供两套不同符号编码器（验证跨符号/跨模型对齐）；
  - 训练小型神经网络拟合该连续响应任务，调用 `proof/core/diagnostics.py` 跑完 D1–D6 并输出 `metrics.json`（预期显著特征：D2 `smooth`、**D3 `scaling`（与 B1 核心区分点）**）；
  - 对比“稀疏基函数系数表 + 函数算子”与原神经网络的计算/存储开销。

- **Step P2.4 — 分支摘要**（`proof/branches/B2_variable_dim_func/summary.md`）

#### 2. P2 硬验收条件
```powershell
python d:\Projects\resymbol\proof\core\verify_gate.py --task P2
```
- 退出码 `0`；`metrics.json` 通过 schema 校验，且 D2 保持连续平滑（`smoothness_r2 ≥ 0.8`）**同时** D3 有效维度随实体数显著增长（`max_to_min_ratio ≥ 2.0` 且 `regime == "scaling"`）。

---

### Task P3（分支 B3）：离散/稀疏局部图重写与关系状态机

**前置依赖**：`P0` 验收通过。
**独占路径**：`proof/ReSymbol/Branches/B3SparseRewrite.lean`、`proof/branches/B3_sparse_rewrite/`。

#### 1. 需要执行的操作
- **Step P3.1 — Lean 形式化**（`proof/ReSymbol/Branches/B3SparseRewrite.lean`）
  1. 定义有限键值/关系图状态（`Entity → Option Value` 或 `Fin n → Fin m`）以及带作用目标集的局部重写算子 `LocalRewriteOp`。
  2. **必证定理 1（`b3_frame_zero_spillover`）**：形式化 Frame 性质——若操作 `op` 的写集合为 `W`，则对任意 `e ∉ W`，执行一次重写后 `e` 的状态严格不变（零溢出，对应预言 D4）。
  3. **必证定理 2（`b3_disjoint_ops_commute` 与 `b3_overlapping_ops_noncomm`）**：证明写集合互不相交且互不读对方写集合的两个局部重写算子严格可交换；反之给出写集合重叠的显式非交换反例。
  4. **必证定理 3（`b3_attractor_threshold_step`）**：针对带最近邻/阈值量化读出 `Q : ℝ^d → Fin m` 的正交码本编码，证明小扰动小于半码距时输出完全不变（0 漂移），跨过中点阈值时发生离散跳变（严格刻画吸引子吸附特征，与 B1/B2 的连续平滑 D2 形成硬区分）。
  5. 在 `proof/ReSymbol.lean` 追加 `import ReSymbol.Branches.B3SparseRewrite`，并附 `#print axioms`。

- **Step P3.2 — 符号推导**（`proof/branches/B3_sparse_rewrite/symbolic_check.py`）
  - 验证高维近正交编码（Johnson-Lindenstrauss / 随机正交码本）的信噪比与半码距阈值；验证 O(1) 稀疏局部改写与 O(N²) 稠密矩阵前向的复杂度比。

- **Step P3.3 — 玩具神经网络仿真与探针校准**（`proof/branches/B3_sparse_rewrite/toy_sim.py`）
  - 构造 4–8 实体属性/位置绑定与局部改写微世界，用小型神经网络拟合状态转移；
  - 调用 `proof/core/diagnostics.py` 跑完 D1–D6 并输出 `metrics.json`（预期显著特征：**D2 `attractor_step`、D4 `sparse_local`**）；
  - 对比“稀疏键值表 + 局部规则改写引擎”与原神经网络的开销。

- **Step P3.4 — 分支摘要**（`proof/branches/B3_sparse_rewrite/summary.md`）

#### 2. P3 硬验收条件
```powershell
python d:\Projects\resymbol\proof\core\verify_gate.py --task P3
```
- 退出码 `0`；`metrics.json` 通过 schema 校验，且 D2 呈现阶跃/吸引子特征（`regime == "attractor_step"`）、D4 呈现低溢出稀疏更新（`off_target_spillover ≤ 0.15` 且 `regime == "sparse_local"`）。

---

### Task P4（分支 B4）：连续-离散混合切换动力系统

**前置依赖**：`P0` 验收通过。
**独占路径**：`proof/ReSymbol/Branches/B4HybridSwitched.lean`、`proof/branches/B4_hybrid_switched/`。

#### 1. 需要执行的操作
- **Step P4.1 — Lean 形式化**（`proof/ReSymbol/Branches/B4HybridSwitched.lean`）
  1. 定义乘积状态空间 `HybridState M X := M × X`（离散规则/控制模态 `M` + 连续推演状态 `X`），以及两类显式操作：
     - `advance (u)`：在当前模态 `m` 绑定的连续算子 `Φ_m` 下推进 `x → Φ_m(x, u)`（可含阈值触发的模态切换）；
     - `reviseRule (m')`：仅更新规则模态 `m → m'`，严格保持当前推演位置 `x` 不变。
  2. **必证定理 1（`b4_continue_vs_restart_separation`）**：直接形式化路线图核心判别实验（规则修订后“继续”vs.“重启”），构造具体实例证明：在 `reviseRule` 之后，**继续执行 `b`** 与 **回到初态 `x₀` 重启执行 `a, b`** 在同一套混合系统下严格产生不同终态，且二者均唯一由 `(m', x)` 决定（对应预言 D5）。
  3. **必证定理 2（`b4_piecewise_smooth_boundary_jump`）**：证明在固定模态内部（未越过阈值）轨迹对扰动连续，而跨越阈值/模态边界时状态演化发生严格大于 `c > 0` 的跳跃不连续（区分 B1/B2 的全局平滑与 B3 的纯离散阶跃）。
  4. 在 `proof/ReSymbol.lean` 追加 `import ReSymbol.Branches.B4HybridSwitched`，并附 `#print axioms`。

- **Step P4.2 — 符号推导**（`proof/branches/B4_hybrid_switched/symbolic_check.py`）
  - 用 SymPy 分析分段仿射切换系统（Piecewise Affine Switched System）的边界跳变幅度、同模态局部 Jacobian 连续性，以及“规则切换成本 O(1)”vs.“重算全轨迹成本 O(k)”的符号对比。

- **Step P4.3 — 玩具神经网络仿真与探针校准**（`proof/branches/B4_hybrid_switched/toy_sim.py`）
  - 构造同时包含连续量演化、阈值切换以及“规则修订 + 继续/重启”分叉的微世界，用小型神经网络拟合；
  - 调用 `proof/core/diagnostics.py` 跑完 D1–D6 并输出 `metrics.json`（预期显著特征：**D2 `mode_switch`、D5 `operator_switch`**）；
  - 对比“有限模态表 + 轻量连续算子引擎”与原神经网络的计算/存储开销。

- **Step P4.4 — 分支摘要**（`proof/branches/B4_hybrid_switched/summary.md`）

#### 2. P4 硬验收条件
```powershell
python d:\Projects\resymbol\proof\core\verify_gate.py --task P4
```
- 退出码 `0`；`metrics.json` 通过 schema 校验，且 D5 规则修订判别明确分离（`continue_acc ≥ 0.9`、`restart_acc ≥ 0.9`、`regime == "operator_switch"`），D2 识别出分段连续+边界突变（`regime == "mode_switch"`）。

---

### Task P5（分支 B5）：强历史依赖 / 不可闭合零假说分支

**前置依赖**：`P0` 验收通过。
**独占路径**：`proof/ReSymbol/Branches/B5NonMarkovHistory.lean`、`proof/branches/B5_non_markov_history/`。

#### 1. 需要执行的操作
- **Step P5.1 — Lean 形式化**（`proof/ReSymbol/Branches/B5NonMarkovHistory.lean`）
  1. 定义带完整历史轨迹 `History U := List U` 的系统与表观状态投影 `obs : List U → S`。
  2. **必证定理 1（`b5_no_markov_closure` — 严格不可能性定理）**：证明只要存在两条历史 `h₁, h₂` 和操作 `u` 满足 `obs h₁ = obs h₂` 但 `obs (h₁ ++ [u]) ≠ obs (h₂ ++ [u])`，就**不存在任何**无记忆转移函数 `Φ : S → U → S` 满足全局交换图 `∀ h u, obs (h ++ [u]) = Φ (obs h) u`；并给出基于“追溯性规则纠错 / 延迟查询依赖历史”的具体可满足实例。
  3. **必证定理 2（`b5_minimal_memory_restoration`）**：证明将状态扩增为 `S × M_hist`（其中 `M_hist` 携带引发分叉的最小历史等价类/版本标签，即 Nerode 同余商）后，系统重新获得精确闭合的转移算子 `Φ'`，且不存在比 Nerode 商空间基数更小的闭合状态空间。
  4. 在 `proof/ReSymbol.lean` 追加 `import ReSymbol.Branches.B5NonMarkovHistory`，并附 `#print axioms`。

- **Step P5.2 — 符号推导**（`proof/branches/B5_non_markov_history/symbolic_check.py`）
  - 用 SymPy / Python 验证无记忆近似的必然误差下界，以及“外部增量事件日志 + 按需延迟求值（Lazy Evaluation）”相较于“每步全量上下文重读”的读写复杂度差异。

- **Step P5.3 — 玩具神经网络仿真与探针校准**（`proof/branches/B5_non_markov_history/toy_sim.py`）
  - 构造带有“追溯修正先前事件”与“隐藏历史依赖查询”的微世界，用小型带上下文注意力机制的模型拟合；
  - 调用 `proof/core/diagnostics.py` 跑完 D1–D6 并输出 `metrics.json`（预期显著特征：**D1 `divergent`（单步表观态滚动崩溃）、D6 `history_dependent`（截断历史暴跌、冲突时强听从原始历史）**）。

- **Step P5.4 — 分支摘要**（`proof/branches/B5_non_markov_history/summary.md`）

#### 2. P5 硬验收条件
```powershell
python d:\Projects\resymbol\proof\core\verify_gate.py --task P5
```
- 退出码 `0`；`metrics.json` 通过 schema 校验，且 D1 闭合滚动明显失稳（`regime == "divergent"`）同时 D6 显著呈现历史依赖（`truncation_drop ≥ 0.3` 且 `regime == "history_dependent"`）。

---

### Task P6：全分支可区分性仲裁与判决总表汇总

**前置依赖**：`P0` 与 `P1`–`P5` 全部标记 `[x]` 且通过各自门控。
**独占路径**：`proof/core/verify_separability.py`、`proof/predictions_matrix.md`。

#### 1. 需要执行的操作
1. **检查全库整合**：确认 `proof/ReSymbol.lean` 已导入 `Core.Decoupling`、`Core.Redundancy` 及 `B1`–`B5` 全部模块，执行全量 `lake build`。
2. **编写并运行 `proof/core/verify_separability.py`**：
   - 自动读取 `B1`–`B5` 全部 5 份 `metrics.json`；
   - 计算 5×5 两两分支在 6 个维度（D1–D6 `regime` 与连续指标）上的区分度矩阵；
   - **硬断言**：任意两条不同分支 `(Bi, Bj)` 必须至少在 **2 个正交维度**上存在明确的 `regime` 分离或定量阈值分离；否则脚本直接抛出失败并指出重叠分支对（说明探针或仿真设计分辨力不足，必须回炉加强，禁止蒙混过关！）。
3. **生成 `proof/predictions_matrix.md`**：
   - 汇总经 Lean 证明与仿真验证的 **5×6 判决性实验预言总表**（每格写清定量预期区间与一票否决证伪判据）；
   - 汇总 5 条分支各自对应的 **Phase 3 最优非神经存储与计算原语选型表**；
   - 给出直接对接 `experiment/` Phase 2 的**决策树（Decision Tree）**：拿到真实 LLM（`Ouro-2.6B` / `Qwen3-4B` / `Inkling 2 Mini`）的 D1–D6 实测值后，按哪条顺序判定真实运动形态。

#### 2. P6 硬验收条件
```powershell
python d:\Projects\resymbol\proof\core\verify_gate.py --all
python d:\Projects\resymbol\proof\core\verify_separability.py
```
- 两条命令均退出码 `0`；
- 全仓库 `proof/ReSymbol/` 下零 `sorry`、零 `admit`、零自定义 `axiom`；
- 5×5 分支可区分性矩阵 100% 通过（10/10 对不同分支均在 ≥ 2 个维度上严格分离）。

---

## 四、跨会话派发 Agent 的标准指令模板

在新会话中委派任意子任务时，直接复制以下指令（替换 `<TaskID>` 为 `P0`–`P6`）：

```text
请先完整阅读 d:\Projects\resymbol\proof\EXECUTION_PLAN.md，严格按照其中全局铁律与验收条件执行 Task <TaskID>。
要求：
1. 严禁跳过任何必证 Lean 定理、负对照测试或 metrics.json 校验；严禁使用 sorry/admit/自定义 axiom；严禁运行 lake update。
2. 仅修改 Task <TaskID> 规定的独占文件（以及在 proof/ReSymbol.lean 追加本模块单行 import）。
3. 完成后必须亲自运行该任务的全部验收命令（含 verify_gate.py），在最终回复中贴出命令退出码、#print axioms 输出摘要及关键数值，验证全过后再将 EXECUTION_PLAN.md 状态总账中 Task <TaskID> 标记为 [x]。
```
