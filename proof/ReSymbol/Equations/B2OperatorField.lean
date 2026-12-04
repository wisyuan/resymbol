import Mathlib.Analysis.InnerProductSpace.Projection.Basic
import Mathlib.LinearAlgebra.Matrix.Charpoly.Basic
import Mathlib.Tactic

namespace ReSymbol
noncomputable section
variable {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E]

/-- The restricted product lives in a different subspace after each step.
Taking coordinate-supported subspaces gives time-dependent Galerkin bases. -/
def restrictedField (S : ℕ → Submodule ℝ E) (K : ℕ → E →ₗ[ℝ] E)
    (preserves : ∀ n x, x ∈ S n → K n x ∈ S (n+1)) (x₀ : S 0) :
    (n : ℕ) → S n
  | 0 => x₀
  | n+1 => ⟨K n (restrictedField S K preserves x₀ n), preserves n _ (Subtype.coe_prop _)⟩

def fullField (K : ℕ → E →ₗ[ℝ] E) (x₀ : E) : ℕ → E
  | 0 => x₀
  | n+1 => K n (fullField K x₀ n)

theorem b2_galerkin_projection_exact (S : ℕ → Submodule ℝ E) (K : ℕ → E →ₗ[ℝ] E)
    (preserves : ∀ n x, x ∈ S n → K n x ∈ S (n+1)) (x₀ : S 0) (n : ℕ) :
    (restrictedField S K preserves x₀ n : E) = fullField K x₀ n := by
  induction n with
  | zero => rfl
  | succ n ih => exact congrArg (K n) ih

/-- x is the true state, z the embedded truncated state. The defect is
evaluated along x, so the estimate remains valid after leaving the active basis. -/
theorem b2_dynamic_truncation_bound (S : Submodule ℝ E) [S.HasOrthogonalProjection]
    (K : E →L[ℝ] E) (x z : E) :
    ‖K x - S.starProjection (K z)‖ ≤ ‖K‖ * ‖x-z‖ + ‖K x - S.starProjection (K x)‖ := by
  calc
    _ ≤ ‖K x - S.starProjection (K x)‖ + ‖S.starProjection (K x) - S.starProjection (K z)‖ :=
      norm_sub_le_norm_sub_add_norm_sub _ _ _
    _ ≤ _ := by
      rw [← map_sub, ← map_sub, add_comm]
      exact add_le_add_left ((S.norm_starProjection_apply_le _).trans (K.le_opNorm _)) _

def labelledGram {ι H : Type*} [NormedAddCommGroup H] [InnerProductSpace ℝ H]
    (v : ι → H) : Matrix ι ι ℝ := fun i j => inner ℝ (v i) (v j)

theorem b2_gram_spectrum_gauge_invariant {F ι : Type*} [NormedAddCommGroup F] [InnerProductSpace ℝ F]
    [Fintype ι] [DecidableEq ι] (U : E →ₗᵢ[ℝ] F) (v : ι → E) :
    labelledGram (U ∘ v) = labelledGram v ∧
    (labelledGram (U ∘ v)).charpoly = (labelledGram v).charpoly := by
  have h : labelledGram (U ∘ v) = labelledGram v := by
    ext i j
    exact U.inner_map_map (v i) (v j)
  exact ⟨h, congrArg Matrix.charpoly h⟩

/-- Transfer from the retained first axis to the omitted second axis. -/
example :
    let K := fun z : ℝ × ℝ => (0, z.1)
    let P := fun z : ℝ × ℝ => (z.1, 0)
    P (K (1, 0)) ≠ K (1, 0) ∧ id (K (1,0)) = (0,1) := by
  norm_num

end
end ReSymbol
#print axioms ReSymbol.b2_galerkin_projection_exact
#print axioms ReSymbol.b2_dynamic_truncation_bound
#print axioms ReSymbol.b2_gram_spectrum_gauge_invariant
