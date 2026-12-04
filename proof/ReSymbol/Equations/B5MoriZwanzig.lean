import Mathlib.Tactic

namespace ReSymbol.Equations

open scoped BigOperators
variable {V M : Type*} [AddCommGroup V] [Module ℝ V] [AddCommGroup M] [Module ℝ M]

noncomputable def lagSum (A : Module.End ℝ M) (B : V →ₗ[ℝ] M) (x : ℕ → V) (n : ℕ) : M :=
  ∑ j ∈ Finset.range n, (A^j) (B (x (n-1-j)))

private theorem lag_succ (A : Module.End ℝ M) (B : V →ₗ[ℝ] M) (x : ℕ → V) (n : ℕ) :
    lagSum A B x (n+1) = A (lagSum A B x n) + B (x n) := by
  unfold lagSum
  rw [Finset.sum_range_succ', map_sum]
  simp only [Nat.add_sub_cancel, Nat.sub_zero, pow_zero, one_apply_eq_self]
  congr 1
  apply Finset.sum_congr rfl
  intro j _
  rw [pow_succ', mul_apply_eq_comp]
  congr 4
  omega

/-- Any finite-dimensional realization Kⱼ = CAʲB has the following Markov
implementation. The identity is valid for arbitrary modules, in particular every finite rank. -/
theorem b5_finite_rank_markov_embedding (A : Module.End ℝ M) (B : V →ₗ[ℝ] M)
    (C : M →ₗ[ℝ] V) (x : ℕ → V) :
    ∃ m : ℕ → M, m 0 = 0 ∧ (∀ n, m (n+1) = A (m n) + B (x n)) ∧
      ∀ n, C (m n) = ∑ j ∈ Finset.range n, C ((A^j) (B (x (n-1-j)))) := by
  refine ⟨lagSum A B x, by simp [lagSum], lag_succ A B x, ?_⟩
  intro n
  simp [lagSum, map_sum]

/-- If the initial residual has an initialized finite-dimensional autonomous realization,
carry that state alongside the convolution state. With input supplied externally the
first component instead uses that input. The zero residual is the constant-zero case. -/
theorem b5_augmented_residual_step {Z : Type*} (A : Module.End ℝ M) (B : V →ₗ[ℝ] M)
    (C : M →ₗ[ℝ] V) (F : V → V) (R : Z → Z) (D : Z → V)
    (x : ℕ → V) (z : ℕ → Z) (init : Z) (hz : z 0 = init)
    (hr : ∀ n, z (n+1) = R (z n))
    (hx : ∀ n, x (n+1) = F (x n) + C (lagSum A B x n) + D (z n)) :
    let aug := fun n => (x n, lagSum A B x n, z n)
    aug 0 = (x 0, 0, init) ∧ ∀ n, aug (n+1) =
      (F (aug n).1 + C (aug n).2.1 + D (aug n).2.2,
       A (aug n).2.1 + B (aug n).1, R (aug n).2.2) := by
  dsimp only
  constructor
  · simp [lagSum, hz]
  · intro n
    rw [hx n, lag_succ, hr]

/-- Resolve and eliminate the orthogonal-dynamics variable algebraically.
Idempotence suffices here; self-adjointness would be needed to call P orthogonal. -/
theorem b5_discrete_mori_zwanzig_identity (T P : Module.End ℝ V)
    (proj : ∀ z, P (P z) = P z) (h : V) (n : ℕ) :
    let Q : Module.End ℝ V := 1 - P
    let x := fun k : ℕ => P ((T^k) h)
    x (n+1) = P (T (P (x n))) +
      (∑ j ∈ Finset.range n, P (T (((Q*T)^j) ((Q*T) (P (x (n-1-j))))))) +
      P (T (((Q*T)^n) (Q h))) := by
  let Q : Module.End ℝ V := 1-P
  let x := fun k : ℕ => P ((T^k) h)
  let z := fun k : ℕ => Q ((T^k) h)
  have split (k : ℕ) : (T^k) h = x k + z k := by simp [Q, x, z]
  have hidden (k : ℕ) : z k = lagSum (Q*T) (Q*T) x k + ((Q*T)^k) (Q h) := by
    induction k with
    | zero => simp [lagSum, z]
    | succ k ih =>
      change Q ((T^(k+1)) h) = _
      rw [pow_succ', mul_apply_eq_comp, split k, map_add, map_add, ih, lag_succ,
          pow_succ', mul_apply_eq_comp]
      simp only [mul_apply_eq_comp, map_add]
      abel
  change P ((T^(n+1)) h) = _
  rw [pow_succ', mul_apply_eq_comp, split n, map_add, map_add, hidden n]
  simp only [x, proj, lagSum, map_add, map_sum, Q, mul_apply_eq_comp]
  abel

private def horizontal : Module.End ℝ (ℝ × ℝ) :=
  LinearMap.inl ℝ ℝ ℝ ∘ₗ LinearMap.fst ℝ ℝ ℝ

private noncomputable def hiddenDynamics (rate : ℝ) : Module.End ℝ (ℝ × ℝ) :=
  ((LinearMap.id : Module.End ℝ ℝ).prod (rate • LinearMap.id)) ∘ₗ LinearMap.snd ℝ ℝ ℝ

/-- All memory coefficients vanish because QTP = 0; the unresolved initial coordinate
still yields two incompatible one-step predictions from the same visible state. -/
theorem b5_zero_kernel_hidden_split (rate : ℝ) :
    let P := horizontal
    let Q : Module.End ℝ (ℝ × ℝ) := 1-P
    let T := hiddenDynamics rate
    (∀ j z, P (T (((Q*T)^j) (Q (T (P z)))) ) = 0) ∧
      P (0,1) = P (0,-1) ∧ P (T (0,1)) = (1,0) ∧ P (T (0,-1)) = (-1,0) := by
  dsimp only
  constructor
  · intro j z
    have zeroLink : (1-horizontal) (hiddenDynamics rate (horizontal z)) = 0 := by
      simp [horizontal, hiddenDynamics]
    rw [zeroLink]
    simp
  · simp [horizontal, hiddenDynamics]

end ReSymbol.Equations

#print axioms ReSymbol.Equations.b5_discrete_mori_zwanzig_identity
#print axioms ReSymbol.Equations.b5_finite_rank_markov_embedding
#print axioms ReSymbol.Equations.b5_augmented_residual_step
#print axioms ReSymbol.Equations.b5_zero_kernel_hidden_split
