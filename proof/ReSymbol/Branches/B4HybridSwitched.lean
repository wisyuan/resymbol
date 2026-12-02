import Mathlib.Topology.Instances.Real.Lemmas
import Mathlib.Tactic

namespace ReSymbol.Hybrid

abbrev HybridState (M X : Type*) := M × X

def advance {M X U : Type*} (flow : M → X → U → X) (s : HybridState M X) (u : U) :
    HybridState M X := (s.1, flow s.1 s.2 u)

def reviseRule {M X : Type*} (newMode : M) (s : HybridState M X) :
    HybridState M X := (newMode, s.2)

/-- False is a, true is b. The two rule tables differ only on a. -/
def forkFlow (newMode : Bool) (x : ℝ) (op : Bool) : ℝ :=
  if op then 2 * x else if newMode then x + 3 else x + 1

private def checkpoint : HybridState Bool ℝ := advance forkFlow (false, 0) false

theorem b4_continue_vs_restart_separation :
    (reviseRule true checkpoint).2 = checkpoint.2 ∧
    advance forkFlow (reviseRule true checkpoint) true = (true, 2) ∧
    advance forkFlow (advance forkFlow (reviseRule true (false, 0)) false) true = (true, 6) ∧
    (2 : ℝ) ≠ 6 ∧
    (∀ (s t : HybridState Bool ℝ) (ops : List Bool), s.2 = t.2 →
      ops.foldl (advance forkFlow) (reviseRule true s) =
        ops.foldl (advance forkFlow) (reviseRule true t)) := by
  refine ⟨rfl, ?_, ?_, by norm_num, ?_⟩
  · norm_num [checkpoint, reviseRule, advance, forkFlow]
  · norm_num [reviseRule, advance, forkFlow]
  · intro s t ops eq
    simp only [reviseRule, eq]

/-- Select the flow from the position relative to the guard before advancing. -/
noncomputable def guardStep (x : ℝ) : ℝ :=
  (advance (fun (m : Bool) (v : ℝ) (_ : Unit) => if m then 3 / 4 * v + 1 else 3 / 4 * v)
    (decide (0 ≤ x), x) ()).2

private theorem guard_eq (x : ℝ) :
    guardStep x = if 0 ≤ x then 3 / 4 * x + 1 else 3 / 4 * x := by simp [guardStep, advance]

/-- Exact affine distances within each mode, and arbitrarily close inputs whose
outputs differ by more than one across the switching surface. -/
theorem b4_piecewise_smooth_boundary_jump :
    (∀ x y : ℝ, (0 ≤ x ↔ 0 ≤ y) →
      dist (guardStep x) (guardStep y) = 3 / 4 * dist x y) ∧
    (∀ ε : ℝ, 0 < ε → ∃ x y : ℝ, x < 0 ∧ 0 ≤ y ∧ dist x y < ε ∧
      1 < dist (guardStep x) (guardStep y)) := by
  constructor
  · intro x y h
    simp only [guard_eq, Real.dist_eq]
    by_cases hx : 0 ≤ x
    · rw [ite_eq_left hx, ite_eq_left (h.mp hx), add_sub_add_right_eq_sub, ← mul_sub, abs_mul]
      norm_num
    · rw [ite_eq_right hx, ite_eq_right (mt h.mpr hx), ← mul_sub, abs_mul]
      norm_num
  · intro ε hε
    refine ⟨-(ε / 4), ε / 4, by linarith, by linarith, ?_, ?_⟩
    · rw [Real.dist_eq, abs_of_nonpos (by linarith)]
      linarith
    · rw [guard_eq, guard_eq, ite_eq_right (by linarith), ite_eq_left (by linarith), Real.dist_eq,
        abs_of_nonpos (by linarith)]
      linarith

example : (0 : ℝ) < 1 / 10 ∧ ((0 : ℝ) ≤ 1 ↔ (0 : ℝ) ≤ 2) := by norm_num

end ReSymbol.Hybrid

#print axioms ReSymbol.Hybrid.b4_continue_vs_restart_separation
#print axioms ReSymbol.Hybrid.b4_piecewise_smooth_boundary_jump
