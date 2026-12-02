import ReSymbol.Basic
import Mathlib.LinearAlgebra.Dimension.Constructions
import Mathlib.Analysis.Normed.Operator.LinearIsometry
import Mathlib.Analysis.Normed.Module.Basic
import Mathlib.Data.Finsupp.Basic

namespace ReSymbol

noncomputable section

abbrev BasisState (ι : Type*) := ι →₀ ℝ

def effectiveDim {ι : Type*} (s : BasisState ι) := s.support.card

def conjugateUpdate {A B U : Type*} (e : A ≃ B) (Φ : A → U → A) (z : B) (u : U) : B :=
  e (Φ (e.symm z) u)

/-- Simultaneously transport dynamics and queries. The claim holds at every
finite horizon for arbitrary query-response metrics. -/
theorem b2_cross_embedding_invariance {A B U Q Y : Type*} [MetricSpace Y]
    [NormedAddCommGroup A] [NormedAddCommGroup B] [NormedSpace ℝ A] [NormedSpace ℝ B]
    (e : A ≃ₗᵢ[ℝ] B) (Φ : A → U → A) (read : A → Q → Y) :
    (∀ x u, e (Φ x u) = conjugateUpdate e.toEquiv Φ (e x) u) ∧
    ∀ (ops : List U) (x y : A) (q : Q),
      let x' := ops.foldl (conjugateUpdate e.toEquiv Φ) (e x)
      let y' := ops.foldl (conjugateUpdate e.toEquiv Φ) (e y)
      dist x' y' = dist (ops.foldl Φ x) (ops.foldl Φ y) ∧
      dist (read (e.symm x') q) (read (e.symm y') q) =
        dist (read (ops.foldl Φ x) q) (read (ops.foldl Φ y) q) := by
  have hcomm : ∀ x u, e (Φ x u) = conjugateUpdate e.toEquiv Φ (e x) u := by
    intro x u
    simp [conjugateUpdate]
  refine ⟨hcomm, ?_⟩
  intro ops x y q
  dsimp only
  rw [← semiconj_foldl (fun t => e t) Φ _ hcomm ops x,
      ← semiconj_foldl (fun t => e t) Φ _ hcomm ops y]
  simp

example (x u : ℝ) :
    -(x + u) = conjugateUpdate (LinearIsometryEquiv.neg ℝ : ℝ ≃ₗᵢ[ℝ] ℝ).toEquiv
      (fun z v : ℝ => z + v) (-x) u := by
  exact (b2_cross_embedding_invariance (LinearIsometryEquiv.neg ℝ : ℝ ≃ₗᵢ[ℝ] ℝ)
    (fun z v : ℝ => z + v) (fun z (_ : Unit) => z)).1 x u

/-- Each independent entity is one basis index. Exact recovery of all values
from any finite-dimensional linear encoding forces dimension at least N. -/
theorem b2_effective_dim_scaling {V : Type*} [AddCommGroup V] [Module ℝ V]
    [Module.Finite ℝ V] (N : ℕ) (encode : (Fin N → ℝ) →ₗ[ℝ] V)
    (decode : V → (Fin N → ℝ)) (recover : Function.LeftInverse decode encode) :
    N ≤ Module.finrank ℝ V := by
  simpa using LinearMap.finrank_le_finrank_of_injective recover.injective

/-- The bound is attained by storing the actual coefficients. -/
example (N : ℕ) :
    let e := (Finsupp.linearEquivFunOnFinite ℝ ℝ (Fin N)).symm
    Function.LeftInverse e.symm e ∧ Module.finrank ℝ (BasisState (Fin N)) = N := by
  dsimp only
  exact ⟨fun _ => LinearEquiv.symm_apply_apply _ _, by simp [BasisState]⟩

example : 3 ≤ Module.finrank ℝ (BasisState (Fin 3)) := by
  let e := (Finsupp.linearEquivFunOnFinite ℝ ℝ (Fin 3)).symm
  exact b2_effective_dim_scaling 3 e.toLinearMap e.symm (fun _ => e.symm_apply_apply _)

/-- Updating a finite set of basis coefficients can increase support by at
most the number of edited indices, even when some coefficients cancel. -/
theorem b2_support_growth_bound {ι : Type*} [DecidableEq ι] (s edit : BasisState ι)
    (writes : Finset ι) (locality : edit.support ⊆ writes) :
    effectiveDim (s + edit) ≤ effectiveDim s + writes.card := by
  apply (Finset.card_le_card (Finsupp.support_add.trans
    (Finset.union_subset_union (Finset.Subset.refl s.support) locality))).trans
  exact Finset.card_union_le _ _

example :
    (Finsupp.single (3 : ℕ) (2 : ℝ)).support ⊆ {3} := Finsupp.support_single_subset

end
end ReSymbol

#print axioms ReSymbol.b2_cross_embedding_invariance
#print axioms ReSymbol.b2_effective_dim_scaling
#print axioms ReSymbol.b2_support_growth_bound
