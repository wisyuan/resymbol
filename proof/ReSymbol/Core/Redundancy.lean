import Mathlib.Analysis.SpecificLimits.Basic
import Mathlib.Tactic

namespace ReSymbol

open Filter
open scoped Topology BigOperators

noncomputable section

/-- Each of the k operations incurs the full input, update and output cost. -/
def remodelingCost (k : ℕ) (enc step dec : ℝ) : ℝ :=
  k * (enc + step + dec)

/-- Input and output are each paid once, including for an empty query. -/
def decoupledCost (k : ℕ) (enc phi dec : ℝ) : ℝ :=
  enc + dec + k * phi

/-- Operation i additionally reads i earlier entries at cost ctx per entry. -/
def remodelingCostWithContext (k : ℕ) (enc step dec ctx : ℝ) : ℝ :=
  ∑ i ∈ Finset.range k, (enc + step + dec + ctx * (i : ℝ))

theorem remodelingCostWithContext_eq (k : ℕ) (enc step dec ctx : ℝ) :
    remodelingCostWithContext k enc step dec ctx =
      k * (enc + step + dec) + ctx * k * ((k : ℝ) - 1) / 2 := by
  induction k with
  | zero => simp [remodelingCostWithContext]
  | succ k ih =>
    simp only [remodelingCostWithContext, Finset.sum_range_succ] at *
    rw [ih, Nat.cast_succ]
    ring

/-- Exact break-even criterion, including cases in which phi exceeds step. -/
theorem decoupled_cheaper_iff (k : ℕ) (enc step dec phi : ℝ)
    (h : 0 < enc + step + dec - phi) :
    decoupledCost k enc phi dec < remodelingCost k enc step dec ↔
      (enc + dec) / (enc + step + dec - phi) < k := by
  rw [div_lt_iff₀ h]
  unfold decoupledCost remodelingCost
  constructor <;> intro hlt <;> linarith only [hlt]

/-- With positive round-trip overhead and phi ≤ step, k₀ = 1 suffices.
At k = 1 and phi = step the costs coincide, so the uniform threshold is sharp. -/
theorem decoupled_strictly_cheaper_threshold (k : ℕ) (enc step dec phi : ℝ)
    (hover : 0 < enc + dec) (hphi : phi ≤ step) (hk : 1 < k) :
    decoupledCost k enc phi dec < remodelingCost k enc step dec := by
  have hk' : (1 : ℝ) < k := by exact_mod_cast hk
  unfold decoupledCost remodelingCost
  nlinarith [mul_pos (sub_pos.mpr hk') hover,
    mul_nonneg (le_trans zero_le_one hk'.le) (sub_nonneg.mpr hphi)]

example : decoupledCost 2 3 4 1 < remodelingCost 2 3 4 1 :=
  decoupled_strictly_cheaper_threshold 2 3 4 1 4 (by norm_num) (by norm_num) (by decide)

example : decoupledCost 1 3 4 1 = remodelingCost 1 3 4 1 := by
  norm_num [decoupledCost, remodelingCost]

example : decoupledCost 5 2 5 1 < remodelingCost 5 2 3 1 :=
  (decoupled_cheaper_iff 5 2 3 1 5 (by norm_num)).2 (by norm_num)

/-- Under nonnegative costs the savings fraction is bounded above by one. -/
theorem context_savings_le_one (k : ℕ) {enc step dec phi ctx : ℝ}
    (he : 0 ≤ enc) (hs : 0 ≤ step) (hd : 0 ≤ dec) (hp : 0 ≤ phi) (hc : 0 ≤ ctx) :
    1 - decoupledCost k enc phi dec / remodelingCostWithContext k enc step dec ctx ≤ 1 := by
  have hnum : 0 ≤ decoupledCost k enc phi dec := by unfold decoupledCost; positivity
  have hden : 0 ≤ remodelingCostWithContext k enc step dec ctx :=
    Finset.sum_nonneg fun _ _ => by positivity
  linarith [div_nonneg hnum hden]

/-- A strictly positive per-history-entry cost gives quadratic remodeling cost.
The savings fraction tends to its upper bound for any fixed finite update cost. -/
theorem context_savings_tendsto_one (enc step dec phi ctx : ℝ) (hc : 0 < ctx) :
    Tendsto (fun k : ℕ =>
      1 - decoupledCost k enc phi dec / remodelingCostWithContext k enc step dec ctx)
      atTop (𝓝 1) := by
  have hnum : Tendsto (fun k : ℕ => (enc + dec) / k + phi) atTop (𝓝 phi) := by
    simpa using (tendsto_const_div_atTop_nhds_zero_nat (enc + dec)).add_const phi
  have hden : Tendsto (fun k : ℕ => ctx / 2 * k + (enc + step + dec - ctx / 2))
      atTop atTop :=
    tendsto_atTop_add_const_right _ _ (tendsto_natCast_atTop_atTop.const_mul_atTop (by positivity))
  have hfrac := hnum.div_atTop hden
  have hcost : Tendsto (fun k : ℕ =>
      decoupledCost k enc phi dec / remodelingCostWithContext k enc step dec ctx)
      atTop (𝓝 0) := by
    apply hfrac.congr'
    filter_upwards [eventually_gt_atTop (0 : ℕ)] with k hk
    have hk' : (k : ℝ) ≠ 0 := by exact_mod_cast hk.ne'
    rw [show decoupledCost k enc phi dec = k * ((enc + dec) / k + phi) by
      unfold decoupledCost; field_simp]
    rw [remodelingCostWithContext_eq, show (k : ℝ) * (enc + step + dec) +
      ctx * k * ((k : ℝ) - 1) / 2 = k * (ctx / 2 * k + (enc + step + dec - ctx / 2)) by ring,
      mul_div_mul_left _ _ hk']
  simpa using (tendsto_const_nhds (x := (1 : ℝ))).sub hcost

example : Tendsto (fun k : ℕ =>
    1 - decoupledCost k 3 4 1 / remodelingCostWithContext k 3 4 1 2) atTop (𝓝 1) :=
  context_savings_tendsto_one 3 4 1 4 2 (by norm_num)

example : 1 - decoupledCost 5 3 4 1 / remodelingCostWithContext 5 3 4 1 2 ≤ 1 :=
  context_savings_le_one 5 (by norm_num) (by norm_num) (by norm_num) (by norm_num) (by norm_num)

end
end ReSymbol

#print axioms ReSymbol.remodelingCostWithContext_eq
#print axioms ReSymbol.decoupled_cheaper_iff
#print axioms ReSymbol.decoupled_strictly_cheaper_threshold
#print axioms ReSymbol.context_savings_le_one
#print axioms ReSymbol.context_savings_tendsto_one
