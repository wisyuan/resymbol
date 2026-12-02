import Mathlib.Algebra.Ring.GeomSum
import Mathlib.Topology.MetricSpace.Basic
import Mathlib.Topology.Instances.Real.Lemmas
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.NormNum
import Mathlib.Tactic.Ring

namespace ReSymbol

/-- The same error budget and state Lipschitz bound apply to every input. -/
structure ApproxDecoupling {H S U : Type*} [MetricSpace S]
    (π : H → S) (F : H → U → H) (Φ : S → U → S) (ε L : ℝ) : Prop where
  error_nonneg : 0 ≤ ε
  lip_nonneg : 0 ≤ L
  step_error : ∀ h u, dist (π (F h u)) (Φ (π h) u) ≤ ε
  lipschitz : ∀ x y u, dist (Φ x u) (Φ y u) ≤ L * dist x y

variable {H S U : Type*} [MetricSpace S] {π : H → S}
    {F : H → U → H} {Φ : S → U → S} {ε L : ℝ}

/-- An initial discrepancy survives at most with the gain of the whole suffix. -/
private theorem rollout_from (a : ApproxDecoupling π F Φ ε L) (ops : List U) (h : H) (s : S) :
    dist (π (ops.foldl F h)) (ops.foldl Φ s) ≤
      ε * (∑ i ∈ Finset.range ops.length, L ^ i) + L ^ ops.length * dist (π h) s := by
  induction ops generalizing h s with
  | nil => simp
  | cons u us ih =>
    have step : dist (π (F h u)) (Φ s u) ≤ ε + L * dist (π h) s :=
      (dist_triangle _ (Φ (π h) u) _).trans
        (add_le_add (a.step_error h u) (a.lipschitz _ _ u))
    simp only [List.foldl_cons, List.length_cons, Finset.sum_range_succ, pow_succ]
    calc
      _ ≤ _ := ih (F h u) (Φ s u)
      _ ≤ ε * (∑ i ∈ Finset.range us.length, L ^ i) +
            L ^ us.length * (ε + L * dist (π h) s) :=
        add_le_add_right (mul_le_mul_of_nonneg_left step (pow_nonneg a.lip_nonneg _)) _
      _ = _ := by ring

theorem approx_decoupling_rollout_bound (a : ApproxDecoupling π F Φ ε L)
    (ops : List U) (h : H) :
    dist (π (ops.foldl F h)) (ops.foldl Φ (π h)) ≤
      ε * (∑ i ∈ Finset.range ops.length, L ^ i) := by
  simpa using rollout_from a ops h (π h)

theorem approx_decoupling_linear_bound (a : ApproxDecoupling π F Φ ε 1)
    (ops : List U) (h : H) :
    dist (π (ops.foldl F h)) (ops.foldl Φ (π h)) ≤ ops.length * ε := by
  simpa [mul_comm] using approx_decoupling_rollout_bound a ops h

theorem approx_decoupling_contractive_bound (a : ApproxDecoupling π F Φ ε L) (hL : L < 1)
    (ops : List U) (h : H) :
    dist (π (ops.foldl F h)) (ops.foldl Φ (π h)) ≤ ε / (1 - L) := by
  apply (approx_decoupling_rollout_bound a ops h).trans
  apply (le_div_iff₀ (sub_pos.mpr hL)).2
  rw [mul_assoc, geom_sum_mul_neg]
  exact (mul_le_mul_of_nonneg_left (sub_le_self 1 (pow_nonneg a.lip_nonneg _))
    a.error_nonneg).trans_eq (mul_one ε)

/-- Translation with a real per-step bias realizes the linear bound. -/
example : ApproxDecoupling (id : ℝ → ℝ) (fun h (u : ℝ) => h + u + 1)
    (fun s u => s + u) 1 1 := by
  constructor
  · norm_num
  · norm_num
  · intro h u
    simp [Real.dist_eq]
  · intro x y u
    simp [Real.dist_eq]

/-- A constant abstract map can still incur nonzero one-step bias. -/
example : ApproxDecoupling (id : ℝ → ℝ) (fun _ (_ : Unit) => 1)
    (fun _ _ => 0) 1 0 ∧ (0 : ℝ) < 1 := by
  exact ⟨⟨by norm_num, by norm_num, by intros; norm_num [Real.dist_eq],
    by intros; simp⟩, by norm_num⟩

/-- The visible bit is encoded at 0 and 2. The hidden bit is revealed on the next step. -/
def probeReadout (h : Bool × Bool) : ℝ := if h.1 then 2 else 0
def probeStep (h : Bool × Bool) (_ : Unit) : Bool × Bool := (h.2, h.2)
noncomputable def probeDecode (x : ℝ) : Bool := if x = 0 then false else true

theorem probe_illusion_counterexample :
    (∀ h, probeDecode (probeReadout h) = h.1) ∧
    (∀ Φ : ℝ → Unit → ℝ, ∃ h : Bool × Bool,
      1 ≤ dist (probeReadout (probeStep h ())) (Φ (probeReadout h) ())) := by
  constructor
  · rintro ⟨b, c⟩
    cases b <;> norm_num [probeDecode, probeReadout]
  · intro Φ
    let p := Φ 0 ()
    by_cases hp : 1 ≤ dist 0 p
    · exact ⟨(false, false), by simpa [probeStep, probeReadout, p] using hp⟩
    · refine ⟨(false, true), ?_⟩
      change 1 ≤ dist (2 : ℝ) p
      have ht := dist_triangle (0 : ℝ) p 2
      rw [dist_comm p 2] at ht
      have hd : dist (0 : ℝ) 2 = 2 := by norm_num [Real.dist_eq]
      rw [hd] at ht
      linarith [lt_of_not_ge hp]

end ReSymbol

#print axioms ReSymbol.approx_decoupling_rollout_bound
#print axioms ReSymbol.approx_decoupling_linear_bound
#print axioms ReSymbol.approx_decoupling_contractive_bound
#print axioms ReSymbol.probe_illusion_counterexample
