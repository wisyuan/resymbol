import Mathlib.Tactic

namespace ReSymbol.Rewrite

open scoped Classical

private theorem well_one (x η : ℝ) (hx : |x - 1| ≤ 1/4) (hη : 0 < η) (step : η ≤ 1/4) :
    |(x - η * (x^3 - x)) - 1| ≤ (1 - 21*η/16) * |x - 1| := by
  have bounds := abs_le.mp hx
  have a : 0 ≤ x - 3/4 := by linarith [bounds.1]
  have b : 0 ≤ 5/4 - x := by linarith [bounds.2]
  have minimum : 21/16 ≤ x*(x+1) := by
    nlinarith [mul_nonneg a (show 0 ≤ x+7/4 by linarith)]
  have maximum : x*(x+1) ≤ 45/16 := by
    nlinarith [mul_nonneg b (show 0 ≤ x+9/4 by linarith)]
  have top : η * (x*(x+1)) ≤ (1/4)*(45/16) :=
    mul_le_mul step maximum (by linarith) (by norm_num)
  have bot := mul_le_mul_of_nonneg_left minimum hη.le
  have eq : x - η * (x^3-x) - 1 = (x-1)*(1-η*(x*(x+1))) := by ring
  rw [eq, abs_mul, abs_of_nonneg (show 0 ≤ 1-η*(x*(x+1)) by linarith), mul_comm]
  apply mul_le_mul_of_nonneg_right _ (abs_nonneg _)
  linarith

/-- The quartic potential has gradient x³-x. This is a radial contraction
toward the chosen code, with invariance of its quarter-radius basin. -/
theorem b3_potential_well_contraction (x s η : ℝ) (hs : s = 1 ∨ s = -1)
    (hx : |x-s| ≤ 1/4) (hη : 0 < η) (step : η ≤ 1/4) :
    |x-η*(x^3-x)-s| ≤ (1-21*η/16)*|x-s| ∧ |x-η*(x^3-x)-s| ≤ 1/4 := by
  have radial : |x-η*(x^3-x)-s| ≤ (1-21*η/16)*|x-s| := by
    rcases hs with rfl | rfl
    · exact well_one x η hx hη step
    · have flip : |(-x)-1| = |x-(-1)| := by rw [show -x-1 = -(x-(-1)) by ring, abs_neg]
      have h := well_one (-x) η (flip ▸ hx) hη step
      rw [flip, show -x-η*((-x)^3-(-x))-1 = -(x-η*(x^3-x)-(-1)) by ring, abs_neg] at h
      exact h
  exact ⟨radial, radial.trans ((mul_le_mul_of_nonneg_right
    (show 1-21*η/16 ≤ 1 by linarith) (abs_nonneg _)).trans (by simpa using hx))⟩

variable {E V : Type*} [Fintype E] [DecidableEq E]

def Writes (T : (E → V) → E → V) (j : E) : Prop := ∃ x, T x j ≠ x j

def Reads (T : (E → V) → E → V) (i j : E) : Prop :=
  ∃ x y, (∀ k, k ≠ i → x k = y k) ∧ T x j ≠ T y j

omit [Fintype E] [DecidableEq E] in
theorem b3_sample_witness_lower_bounds (T : (E → V) → E → V) (observed : Set (E → V)) :
    (∀ j, (∃ x ∈ observed, T x j ≠ x j) → Writes T j) ∧
    (∀ i j, (∃ x ∈ observed, ∃ y ∈ observed, (∀ k, k ≠ i → x k = y k) ∧ T x j ≠ T y j) →
      Reads T i j) := by
  constructor
  · rintro j ⟨x, _, diff⟩
    exact ⟨x, diff⟩
  · rintro i j ⟨x, _, y, _, agree, diff⟩
    exact ⟨x, y, agree, diff⟩

omit [Fintype E] [DecidableEq E] in
theorem b3_minimal_write_set_identifiable (T : (E → V) → E → V) :
    (∀ S : Set E, (∀ x j, j ∉ S → T x j = x j) → {j | Writes T j} ⊆ S) ∧
    (∀ x j, (if _ : Writes T j then T x j else x j) = T x j) := by
  classical
  constructor
  · intro S frame j w
    by_contra outside
    rcases w with ⟨x, hx⟩
    exact hx (frame x j outside)
  · intro x j
    split
    · rfl
    · rename_i absent
      by_contra differs
      exact absent ⟨x, Ne.symm differs⟩

theorem b3_semantic_reads_suffice (T : (E → V) → E → V) (j : E) (x y : E → V)
    (agree : ∀ i, Reads T i j → x i = y i) : T x j = T y j := by
  classical
  let blend (S : Finset E) := fun k => if k ∈ S then y k else x k
  have h : ∀ S : Finset E, T (blend S) j = T x j := by
    intro S
    induction S using Finset.induction_on with
    | empty => simp [blend]
    | @insert i S hi ih =>
      apply Eq.trans _ ih
      by_contra changed
      have outside : ∀ k, k ≠ i → blend (insert i S) k = blend S k := by
        intro k hk
        simp [blend, hk]
      have eqi := agree i ⟨_, _, outside, changed⟩
      have same : blend (insert i S) = blend S := by
        funext k
        by_cases hk : k = i
        · subst k
          simp [blend, hi, eqi]
        · exact outside k hk
      exact changed (congrArg (fun z => T z j) same)
  simpa [blend] using (h Finset.univ).symm

example : |(1:ℝ)-1| ≤ 1/4 ∧ (0:ℝ)<1/8 ∧ (1:ℝ)/8 ≤ 1/4 := by norm_num

private def triggered (x : Bool → Bool) (j : Bool) :=
  if j && x false then !(x true) else x j

example (x : Bool → Bool) (hidden : x false = false) : triggered x = x := by
  funext j
  simp [triggered, hidden]

example : Reads triggered false true := by
  refine ⟨fun _ => false, fun j => !j, ?_, ?_⟩
  · intro k hk
    cases k <;> simp_all
  · decide

end ReSymbol.Rewrite

#print axioms ReSymbol.Rewrite.b3_potential_well_contraction
#print axioms ReSymbol.Rewrite.b3_minimal_write_set_identifiable
#print axioms ReSymbol.Rewrite.b3_semantic_reads_suffice
#print axioms ReSymbol.Rewrite.b3_sample_witness_lower_bounds
