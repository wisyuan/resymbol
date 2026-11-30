module

public import Mathlib.Topology.MetricSpace.Basic
public import Mathlib.Basic.Real.Basic
public import Mathlib.Tactic.FieldSimp
public import Mathlib.Tactic.Linarith
public import Mathlib.Tactic.NormNum
public import Mathlib.Tactic.Ring
public import Mathlib.Tactic.Push

/-!
Conditional stability and obstructions for reasoning dynamics.
The assumptions concern mathematical models, not measured neural systems.
-/
@[expose] public section

namespace Resymbol.Stability

/-- A one-step abstraction defect and a Lipschitz bound imply an error recurrence.
Both trajectories receive the same event. No invertibility of `project` is needed. -/
theorem abstraction_error_step {H X A : Type*} [PseudoMetricSpace X]
    (actual : H → A → H) (abstract : X → A → X) (project : H → X)
    (L ε : ℝ)
    (defect : ∀ h a, dist (project (actual h a)) (abstract (project h) a) ≤ ε)
    (lip : ∀ x y a, dist (abstract x a) (abstract y a) ≤ L * dist x y)
    (h : H) (x : X) (a : A) :
    dist (project (actual h a)) (abstract x a) ≤ ε + L * dist (project h) x := by
  calc
    _ ≤ dist (project (actual h a)) (abstract (project h) a) +
        dist (abstract (project h) a) (abstract x a) := dist_triangle _ _ _
    _ ≤ ε + L * dist (project h) x := add_le_add (defect h a) (lip _ _ a)

/-- A uniform error tube is invariant if it absorbs each one-step defect. -/
theorem error_tube (e : ℕ → ℝ) (L ε B : ℝ) (hL : 0 ≤ L)
    (h0 : e 0 ≤ B) (hstep : ∀ n, e (n + 1) ≤ ε + L * e n)
    (hbudget : ε + L * B ≤ B) : ∀ n, e n ≤ B := by
  intro n
  induction n with
  | zero => exact h0
  | succ n ih =>
    have hm := mul_le_mul_of_nonneg_left ih hL
    linarith [hstep n]

/-- The contraction error floor ε/(1-L) is an invariant tube. -/
theorem contraction_error_floor (e : ℕ → ℝ) (L ε : ℝ)
    (hL : 0 ≤ L) (hL1 : L < 1) (h0 : e 0 ≤ ε / (1 - L))
    (hstep : ∀ n, e (n + 1) ≤ ε + L * e n) :
    ∀ n, e n ≤ ε / (1 - L) := by
  apply error_tube e L ε (ε / (1 - L)) hL h0 hstep
  have hden : 1 - L ≠ 0 := ne_of_gt (sub_pos.mpr hL1)
  apply le_of_eq
  field_simp
  ring

/-- Full finite-horizon error propagation; unlike `contraction_error_floor`,
the initial error can be arbitrary. For L < 1 the transient term decays. -/
theorem geometric_error_bound (e : ℕ → ℝ) (L ε : ℝ)
    (hL : 0 ≤ L) (hLne : L ≠ 1)
    (hstep : ∀ n, e (n + 1) ≤ ε + L * e n) :
    ∀ n, e n ≤ L ^ n * e 0 + ε * (1 - L ^ n) / (1 - L) := by
  have hden : 1 - L ≠ 0 := sub_ne_zero.mpr (Ne.symm hLne)
  intro n
  induction n with
  | zero => simp
  | succ n ih =>
    calc
      e (n + 1) ≤ ε + L * e n := hstep n
      _ ≤ ε + L * (L ^ n * e 0 + ε * (1 - L ^ n) / (1 - L)) := by
        linarith [mul_le_mul_of_nonneg_left ih hL]
      _ = L ^ (n + 1) * e 0 + ε * (1 - L ^ (n + 1)) / (1 - L) := by
        rw [pow_succ]
        field_simp
        ring

/-- At Lipschitz factor one, the worst-case bound grows linearly with steps. -/
theorem nonexpansive_error_bound (e : ℕ → ℝ) (ε : ℝ)
    (hstep : ∀ n, e (n + 1) ≤ ε + e n) :
    ∀ n, e n ≤ e 0 + (n : ℝ) * ε := by
  intro n
  induction n with
  | zero => simp
  | succ n ih =>
    have h := hstep n
    push_cast
    linarith

/-- A concrete continuous affine update has exactly the claimed contraction factor. -/
def relax (rate target x : ℝ) : ℝ := rate * x + (1 - rate) * target

theorem relax_fixed (rate target : ℝ) : relax rate target target = target := by
  unfold relax
  ring

theorem relax_distance (rate target x y : ℝ) (hr : 0 ≤ rate) :
    |relax rate target x - relax rate target y| = rate * |x - y| := by
  have h : relax rate target x - relax rate target y = rate * (x - y) := by
    unfold relax
    ring
  rw [h, abs_mul, abs_of_nonneg hr]

/-- A continuous deterministic update can have a nontrivial period-two orbit. -/
def flip (x : ℝ) : ℝ := -x

theorem nontrivial_two_cycle : flip (flip 1) = 1 ∧ flip 1 ≠ 1 := by
  norm_num [flip]

theorem flip_not_contractive (L : ℝ) (hL : L < 1) :
    ¬ ∀ x y : ℝ, |flip x - flip y| ≤ L * |x - y| := by
  intro h
  have h01 := h 0 1
  norm_num [flip] at h01
  linarith

/-- Position-only observations of inertial motion do not admit a closed update. -/
def memoryStep (s : ℤ × ℤ) : ℤ × ℤ := (s.1 + s.2, s.2)

theorem no_position_only_update :
    ¬ ∃ f : ℤ → ℤ, ∀ s : ℤ × ℤ, f s.1 = (memoryStep s).1 := by
  rintro ⟨f, hf⟩
  have h0 := hf (0, 0)
  have h1 := hf (0, 1)
  norm_num [memoryStep] at h0 h1
  omega

/-- The missing memory can be reconstructed from two consecutive positions. -/
theorem two_positions_determine_next (x v : ℤ) :
    (memoryStep (memoryStep (x, v))).1 =
      2 * (memoryStep (x, v)).1 - x := by
  simp only [memoryStep]
  ring

/-- A fixed tolerance is not an equivalence relation: it cannot define a quotient. -/
theorem tolerance_not_transitive :
    |(0 : ℝ) - 1| ≤ 1 ∧ |(1 : ℝ) - 2| ≤ 1 ∧ ¬ |(0 : ℝ) - 2| ≤ 1 := by
  norm_num

end Resymbol.Stability
