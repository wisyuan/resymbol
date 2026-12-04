import Mathlib.Analysis.SpecialFunctions.Exponential
import Mathlib.LinearAlgebra.Matrix.Charpoly.Basic
import Mathlib.LinearAlgebra.Matrix.Trace
import Mathlib.Tactic

noncomputable section
namespace ReSymbol
open Matrix NormedSpace

/-- The first action is physically applied first (column-state convention). -/
def linearWord {U A : Type*} [Monoid A] (K : U → A) : List U → A
  | [] => 1
  | u :: us => linearWord K us * K u

theorem b1_gauge_conjugacy_invariance {U Y ι : Type*} [Fintype ι] [DecidableEq ι]
    (A : U → Matrix ι ι ℝ) (c : U → ι → ℝ) (P : (Matrix ι ι ℝ)ˣ)
    (readout : (ι → ℝ) → Y) (word : List U) (x : ι → ℝ) :
    let G := fun u => (P : Matrix ι ι ℝ) * A u * (P⁻¹).val
    let original := word.foldl (fun v u => (A u).mulVec v + c u) x
    let changed := word.foldl (fun v u => (G u).mulVec v + P.val.mulVec (c u)) (P.val.mulVec x)
    readout ((P⁻¹).val.mulVec changed) = readout original ∧
      (linearWord G word).trace = (linearWord A word).trace ∧
      (linearWord G word).charpoly = (linearWord A word).charpoly := by
  dsimp only
  have state (w : List U) (v : ι → ℝ) :
      w.foldl (fun z u => (P.val * A u * (P⁻¹).val).mulVec z + P.val.mulVec (c u)) (P.val.mulVec v)
        = P.val.mulVec (w.foldl (fun z u => (A u).mulVec z + c u) v) := by
    induction w generalizing v with
    | nil => rfl
    | cons u us ih =>
      simp only [List.foldl_cons]
      convert ih ((A u).mulVec v + c u) using 2
      simp [Matrix.mulVec_add, Matrix.mulVec_mulVec, mul_assoc]
  have product (w : List U) :
      linearWord (fun u => P.val * A u * (P⁻¹).val) w = P.val * linearWord A w * (P⁻¹).val := by
    induction w with
    | nil => simp [linearWord]
    | cons u us ih =>
      simp only [linearWord]
      rw [ih]
      simp only [mul_assoc, Units.inv_mul_cancel_left]
  rw [state, Matrix.mulVec_mulVec, Units.inv_mul, Matrix.one_mulVec, product]
  refine ⟨rfl, ?_, ?_⟩
  · rw [Matrix.trace_mul_comm, ← mul_assoc, Units.inv_mul, one_mul]
  · rw [Matrix.charpoly_mul_comm, ← mul_assoc, Units.inv_mul, one_mul]

section Euler
variable {A : Type*} [NormedRing A] [NormOneClass A] [NormedAlgebra ℝ A] [CompleteSpace A]

private def term (x : A) (n : ℕ) : A := ((n.factorial : ℝ)⁻¹) • x^n

omit [CompleteSpace A] in
private lemma tail_majorant (x : A) (k : ℕ) :
    ‖∑' n, term x (n+k)‖ ≤ ∑' n, term ‖x‖ (n+k) := by
  have h := (summable_nat_add_iff k).2 (NormedSpace.norm_expSeries_summable' (𝕂 := ℝ) x)
  refine (norm_tsum_le_tsum_norm h).trans (Summable.tsum_le_tsum (fun n => ?_) h ?_)
  · unfold term
    rw [norm_smul, Real.norm_of_nonneg (by positivity), smul_eq_mul]
    exact mul_le_mul_of_nonneg_left (norm_pow_le _ _) (by positivity)
  · exact (summable_nat_add_iff k).2 (NormedSpace.expSeries_summable' (𝕂 := ℝ) ‖x‖)

omit [NormOneClass A] in
private lemma tail_eq (x : A) (k : ℕ) :
    ∑' n, term x (n+k) = NormedSpace.exp x - ∑ i ∈ Finset.range k, term x i := by
  have h := (NormedSpace.expSeries_summable' (𝕂 := ℝ) x).sum_add_tsum_nat_add k
  rw [NormedSpace.exp_eq_tsum ℝ] 
  dsimp only
  unfold term
  exact eq_sub_of_add_eq' h

private lemma norm_exp_bound (x : A) : ‖NormedSpace.exp x‖ ≤ Real.exp ‖x‖ := by
  have h := tail_majorant x 0
  rw [tail_eq x 0, tail_eq ‖x‖ 0] at h
  simpa [← Real.exp_eq_exp_ℝ] using h

theorem b1_euler_discretization_bound (L : A) (h M : ℝ) (hh : 0 ≤ h)
    (hL : ‖L‖ ≤ M) (hsmall : h*M ≤ 1) :
    ‖NormedSpace.exp (h • L) - (1 + h • L)‖ ≤ Real.exp 1 * h^2 * M^2 / 2 := by
  set z := h • L
  have hz : ‖z‖ ≤ h*M := by simpa [z, norm_smul, abs_of_nonneg hh] using mul_le_mul_of_nonneg_left hL hh
  have h1 := Real.abs_exp_sub_one_sub_id_le (x := ‖z‖) (by simpa using hz.trans hsmall)
  have h2 := (le_abs_self _).trans h1
  have h3 := tail_majorant z 2
  rw [tail_eq z 2, tail_eq ‖z‖ 2] at h3
  simp [term, Finset.sum_range_succ, ← Real.exp_eq_exp_ℝ] at h3
  have h4 : 2 ≤ Real.exp 1 := by linarith [Real.add_one_le_exp (1 : ℝ)]
  have hs : ‖z‖^2 ≤ (h*M)^2 := by gcongr
  nlinarith [mul_nonneg (sub_nonneg.mpr h4) (sq_nonneg (h*M))]

omit [NormedAlgebra ℝ A] [CompleteSpace A] in
private lemma telescoping {U : Type*} (E D : U → A) (r c : ℝ) (hr : 1 ≤ r) (hc : 0 ≤ c)
    (he : ∀ u, ‖E u‖ ≤ r) (hd : ∀ u, ‖D u‖ ≤ r) (hed : ∀ u, ‖E u-D u‖ ≤ c)
    (w : List U) : ‖linearWord E w - linearWord D w‖ ≤ w.length*c*r^w.length := by
  have hr0 : 0 ≤ r := by linarith
  have prod (l : List U) : ‖linearWord E l‖ ≤ r^l.length := by
    induction l with
    | nil => simp [linearWord]
    | cons u us ih =>
      simpa [linearWord, pow_succ] using (norm_mul_le _ _).trans (mul_le_mul ih (he u) (norm_nonneg _) (pow_nonneg hr0 _))
  induction w with
  | nil => simp [linearWord]
  | cons u us ih =>
    simp only [linearWord, List.length_cons, Nat.cast_add, Nat.cast_one, pow_succ]
    have eqn : linearWord E us * E u - linearWord D us * D u =
        linearWord E us * (E u-D u) + (linearWord E us-linearWord D us)*D u := by noncomm_ring
    rw [eqn]
    refine (norm_add_le _ _).trans ((add_le_add (norm_mul_le _ _) (norm_mul_le _ _)).trans ?_)
    have hleft := mul_le_mul (prod us) (hed u) (norm_nonneg _) (pow_nonneg hr0 _)
    have hright := mul_le_mul ih (hd u) (norm_nonneg _) (by positivity)
    nlinarith [mul_nonneg (mul_nonneg (pow_nonneg hr0 us.length) hc) (sub_nonneg.mpr hr)]

/-- Fixed total physical time, arbitrary noncommuting piecewise-constant generators. -/
theorem b1_fixed_horizon_euler_bound {U : Type*} (L : U → A) (w : List U) (h M T : ℝ)
    (hh : 0 ≤ h) (hM : 0 ≤ M) (hn : ∀ u, ‖L u‖ ≤ M) (hs : h*M ≤ 1) (hT : w.length*h = T) :
    ‖linearWord (fun u => NormedSpace.exp (h • L u)) w - linearWord (fun u => 1+h • L u) w‖
      ≤ (Real.exp 1/2)*T*h*M^2*Real.exp (T*M) := by
  have hl (u : U) : ‖h • L u‖ ≤ h*M := by
    simpa [norm_smul, abs_of_nonneg hh] using mul_le_mul_of_nonneg_left (hn u) hh
  have heul (u : U) : ‖(1 : A)+h • L u‖ ≤ Real.exp (h*M) := by
    apply (norm_add_le _ _).trans
    rw [norm_one]
    linarith [hl u, Real.add_one_le_exp (h*M)]
  have hp := telescoping (fun u => NormedSpace.exp (h • L u)) (fun u => 1+h • L u)
    (Real.exp (h*M)) (Real.exp 1*h^2*M^2/2) (Real.one_le_exp (by positivity)) (by positivity)
    (fun u => (norm_exp_bound _).trans (Real.exp_le_exp.mpr (hl u)))
    heul
    (fun u => b1_euler_discretization_bound _ _ _ hh (hn u) hs) w
  rw [← Real.exp_nat_mul] at hp
  subst T
  convert hp using 1
  ring_nf

end Euler

/-- Projecting onto the first coordinate hides the second multiplier at every horizon. -/
example (a b c : ℝ) (x : ℝ × ℝ) (n : ℕ) :
    (((fun z : ℝ × ℝ => (a*z.1, b*z.2))^[n]) x).1 =
    (((fun z : ℝ × ℝ => (a*z.1, c*z.2))^[n]) x).1 := by
  induction n with
  | zero => rfl
  | succ n ih => simp only [Function.iterate_succ_apply', ih]
end ReSymbol

#print axioms ReSymbol.b1_gauge_conjugacy_invariance
#print axioms ReSymbol.b1_euler_discretization_bound
#print axioms ReSymbol.b1_fixed_horizon_euler_bound
