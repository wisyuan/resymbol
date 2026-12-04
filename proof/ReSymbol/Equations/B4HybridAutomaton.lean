import Mathlib.Tactic

namespace ReSymbol.Equations

/-- Flow preserves the mode. The disjoint, exhaustive domains encode sampled priority. -/
structure SampledHybrid (M X U : Type*) where
  flowDomain : M × X → U → Prop
  jumpDomain : M × X → U → Prop
  partition : ∀ s u, jumpDomain s u ↔ ¬ flowDomain s u
  flow : (s : M × X) → (u : U) → flowDomain s u → X
  reset : (s : M × X) → (u : U) → jumpDomain s u → M × X

variable {M X U : Type*}

noncomputable def sampledStep (H : SampledHybrid M X U) (s : M × X) (u : U) : M × X := by
  classical
  exact if h : H.flowDomain s u then (s.1, H.flow s u h)
        else H.reset s u ((H.partition s u).mpr h)

def IsSampledPath (H : SampledHybrid M X U) (s : M × X) :
    List U → List (M × X) → Prop
  | [], states => states = []
  | u :: us, states => ∃ rest, states = sampledStep H s u :: rest ∧
      IsSampledPath H (sampledStep H s u) us rest

/-- The list records the state after each sampled event, with the initial state fixed separately. -/
theorem b4_hybrid_trajectory_unique (H : SampledHybrid M X U) (s : M × X) (us : List U) :
    ∃! states, IsSampledPath H s us states := by
  induction us generalizing s with
  | nil => exact ⟨[], rfl, fun _ h => h⟩
  | cons u us ih =>
    obtain ⟨rest, hr, hu⟩ := ih (sampledStep H s u)
    refine ⟨sampledStep H s u :: rest, ⟨rest, rfl, hr⟩, ?_⟩
    rintro _ ⟨tail, rfl, ht⟩
    rw [hu tail ht]

noncomputable def twoArms (θ a b c d x : ℝ) :=
  if x < θ then a*x + b else c*x + d

/-- Bounded noise cannot explain a gap larger than the largest within-arm variation.
The right arm owns the boundary, so a fitting threshold lies in (l,r]. -/
theorem b4_guard_threshold_identifiable (θ a b c d l r yl yr L σ : ℝ)
    (order : l ≤ r) (leftSlope : |a| ≤ L) (rightSlope : |c| ≤ L)
    (leftFit : |yl - twoArms θ a b c d l| ≤ σ)
    (rightFit : |yr - twoArms θ a b c d r| ≤ σ)
    (jump : L*(r-l) + 2*σ < |yr-yl|) : l < θ ∧ θ ≤ r := by
  have within (m t : ℝ) (slope : |m| ≤ L)
      (hl : twoArms θ a b c d l = m*l+t) (hr : twoArms θ a b c d r = m*r+t) : False := by
    rw [hl] at leftFit
    rw [hr] at rightFit
    have h := mul_le_mul_of_nonneg_right slope (sub_nonneg.mpr order)
    have variation : |(m*r+t) - (m*l+t)| ≤ L*(r-l) := by
      rw [show (m*r+t)-(m*l+t) = m*(r-l) by ring, abs_mul, abs_of_nonneg (sub_nonneg.mpr order)]
      exact h
    obtain ⟨h1,h2⟩ := abs_le.mp leftFit
    obtain ⟨h3,h4⟩ := abs_le.mp rightFit
    obtain ⟨h5,h6⟩ := abs_le.mp variation
    exact (not_lt_of_ge (abs_le.mpr ⟨by linarith, by linarith⟩ : |yr-yl| ≤ _)) jump
  constructor
  · by_contra hn
    exact within c d rightSlope (ite_eq_right hn) (ite_eq_right (not_lt.mpr (le_trans (le_of_not_gt hn) order)))
  · by_contra hn
    have hr : r < θ := lt_of_not_ge hn
    exact within a b leftSlope (ite_eq_left (lt_of_le_of_lt order hr)) (ite_eq_left hr)

theorem b4_guard_example :
    twoArms 0 0 0 0 1 (-1) = 0 ∧ twoArms 0 0 0 0 1 1 = 1 ∧
    (0:ℝ)*(1-(-1)) + 2*0 < |1-0| := by norm_num [twoArms]

/-- The unbounded slope 10 fits both samples with its guard strictly outside the bracket. -/
theorem b4_no_slope_bound_counterexample :
    twoArms 2 10 0 0 52 0 = 0 ∧ twoArms 2 10 0 0 52 (1/10) = 1 ∧
    (1/10:ℝ) < 2 := by norm_num [twoArms]

end ReSymbol.Equations

#print axioms ReSymbol.Equations.b4_hybrid_trajectory_unique
#print axioms ReSymbol.Equations.b4_guard_threshold_identifiable
#print axioms ReSymbol.Equations.b4_guard_example
#print axioms ReSymbol.Equations.b4_no_slope_bound_counterexample
