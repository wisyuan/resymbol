import Mathlib.Analysis.Normed.Operator.Basic
import Mathlib.Analysis.Normed.Operator.Prod
import Mathlib.LinearAlgebra.Dimension.Constructions
import Mathlib.Tactic

namespace ReSymbol

structure ContinuousFlowSystem (U X : Type*) [NormedAddCommGroup X] [NormedSpace ℝ X] where
  linear : U → X →L[ℝ] X
  offset : U → X

namespace ContinuousFlowSystem

variable {U X : Type*} [NormedAddCommGroup X] [NormedSpace ℝ X]

def advance (sys : ContinuousFlowSystem U X) (x : X) (u : U) : X :=
  sys.linear u x + sys.offset u

private theorem bound (sys : ContinuousFlowSystem U X) {L : ℝ} (hL : 0 ≤ L)
    (hA : ∀ u, ‖sys.linear u‖ ≤ L) (ops : List U) (x y : X) :
    dist (ops.foldl sys.advance x) (ops.foldl sys.advance y) ≤ L ^ ops.length * dist x y := by
  induction ops generalizing x y with
  | nil => simp
  | cons u us ih =>
    have hstep : dist (sys.advance x u) (sys.advance y u) ≤ L * dist x y := by
      simp only [advance, dist_add_right]
      exact ((sys.linear u).dist_le_opNorm _ _).trans
        (mul_le_mul_of_nonneg_right (hA u) dist_nonneg)
    simp only [List.foldl_cons, List.length_cons, pow_succ]
    exact (ih _ _).trans (by
      rw [mul_assoc]
      exact mul_le_mul_of_nonneg_left hstep (pow_nonneg hL _))

theorem b1_perturbation_lipschitz (sys : ContinuousFlowSystem U X) {L : ℝ}
    (hL : 0 ≤ L) (hA : ∀ u, ‖sys.linear u‖ ≤ L) (ops : List U) (x δ : X) :
    dist (ops.foldl sys.advance (x + δ)) (ops.foldl sys.advance x) ≤ ‖δ‖ * L ^ ops.length := by
  simpa [dist_eq_norm, mul_comm] using bound sys hL hA ops (x + δ) x

private noncomputable def plane : ContinuousFlowSystem Bool (ℝ × ℝ) where
  linear u := if u then (ContinuousLinearMap.snd ℝ ℝ ℝ).prod (ContinuousLinearMap.fst ℝ ℝ ℝ)
    else (ContinuousLinearMap.fst ℝ ℝ ℝ).prod 0
  offset _ := 0

/-- Projecting onto the first axis and exchanging the axes fail to commute. -/
theorem b1_noncomm_witness :
    ([true, false].foldl plane.advance (1, 0) ≠ [false, true].foldl plane.advance (1, 0)) ∧
    (∀ (a b : List Bool) (x : ℝ × ℝ),
      (a ++ b).foldl plane.advance x = b.foldl plane.advance (a.foldl plane.advance x)) := by
  constructor
  · norm_num [advance, plane]
  · intros; exact List.foldl_append ..

example : ∃ (sys : ContinuousFlowSystem Unit ℝ) (L : ℝ), 0 ≤ L ∧ ∀ u, ‖sys.linear u‖ ≤ L :=
  ⟨⟨fun _ => 0, fun _ => 1⟩, 0, le_rfl, by simp⟩

/-- Fixed coordinate capacity, with exact reconstruction of every endpoint from its d entries. -/
theorem b1_storage_fixed_dim {d : ℕ} (sys : ContinuousFlowSystem U (Fin d → ℝ))
    (ops : List U) (x : Fin d → ℝ) :
    Module.finrank ℝ (Fin d → ℝ) = d ∧
    ∃ a : List ℝ, ∃ ha : a.length = d,
      ∀ j : Fin d, a[j.val]'(ha.symm ▸ j.isLt) = ops.foldl sys.advance x j := by
  refine ⟨Module.finrank_fin_fun ℝ, List.ofFn (ops.foldl sys.advance x), by simp, ?_⟩
  simp

/-- A fixed-width linear code cannot distinguish all independent real attributes
when the number of attributes exceeds its width. -/
theorem b1_fixed_dim_capacity_obstruction {N d : ℕ} (h : d < N) :
    ¬ ∃ encode : (Fin N → ℝ) →ₗ[ℝ] (Fin d → ℝ), Function.Injective encode := by
  rintro ⟨encode, hinj⟩
  apply (Nat.not_le_of_lt h)
  simpa using LinearMap.finrank_le_finrank_of_injective hinj

example : ¬ ∃ encode : (Fin 3 → ℝ) →ₗ[ℝ] (Fin 2 → ℝ), Function.Injective encode :=
  b1_fixed_dim_capacity_obstruction (by decide)

example : ∃ encode : (Fin 2 → ℝ) ≃ₗ[ℝ] (Fin 2 → ℝ),
    Function.LeftInverse encode.symm encode :=
  ⟨LinearEquiv.refl ℝ _, fun _ => rfl⟩

end ContinuousFlowSystem
end ReSymbol

#print axioms ReSymbol.ContinuousFlowSystem.b1_perturbation_lipschitz
#print axioms ReSymbol.ContinuousFlowSystem.b1_noncomm_witness
#print axioms ReSymbol.ContinuousFlowSystem.b1_storage_fixed_dim
#print axioms ReSymbol.ContinuousFlowSystem.b1_fixed_dim_capacity_obstruction
