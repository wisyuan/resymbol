module

public import Reasoning.Core
public import Reasoning.Models
public import Mathlib.Algebra.Order.BigOperators.Group.Finset

/-!
# A total machine of finite Bayesian reasoning

Valid states contain a finite rational probability distribution. Nonnegative
likelihoods are the inputs. An impossible observation (zero evidence mass) leads
to an explicit absorbing failure state, never to a zero-over-zero distribution.
The query interface distinguishes failure from a hypothesis of probability zero.

The commutation theorem covers fixed likelihoods on one fixed hypothesis domain;
it does not cover history-dependent likelihood selection or domain revision.
-/

@[expose] public section

namespace Resymbol.Probability

open Models.Evidence

variable {Ω : Type*} [Fintype Ω]

abbrev Distribution (Ω : Type*) [Fintype Ω] :=
  {p : Ω → ℚ // IsProbability p}

abbrev Likelihood (Ω : Type*) := {l : Ω → ℚ // ∀ h, 0 ≤ l h}

/-- `none` records that conditioning failed; it is not a probability state. -/
abbrev State (Ω : Type*) [Fintype Ω] := Option (Distribution Ω)

def evidenceMass (p : Distribution Ω) (l : Likelihood Ω) : ℚ :=
  mass (weight p.val l.val)

theorem evidenceMass_nonnegative (p : Distribution Ω) (l : Likelihood Ω) :
    0 ≤ evidenceMass p l := by
  exact Finset.sum_nonneg (fun h _ => mul_nonneg (p.property.1 h) (l.property h))

/-- This constructor requires positive evidence mass and proves the invariant. -/
def posterior (p : Distribution Ω) (l : Likelihood Ω)
    (hz : 0 < evidenceMass p l) : Distribution Ω :=
  ⟨bayes p.val l.val, bayes_is_probability _ _ p.property.1 l.property hz⟩

def update (p : Distribution Ω) (l : Likelihood Ω) : State Ω :=
  if hz : 0 < evidenceMass p l then some (posterior p l hz) else none

theorem update_positive (p : Distribution Ω) (l : Likelihood Ω)
    (hz : 0 < evidenceMass p l) :
    update p l = some (posterior p l hz) := by
  simp [update, hz]

/-- With nonnegative inputs, failure occurs exactly at zero evidence mass. -/
theorem update_none_iff (p : Distribution Ω) (l : Likelihood Ω) :
    update p l = none ↔ evidenceMass p l = 0 := by
  by_cases hz : 0 < evidenceMass p l
  · simp [update, hz, ne_of_gt hz]
  · have heq : evidenceMass p l = 0 :=
      le_antisymm (le_of_not_gt hz) (evidenceMass_nonnegative p l)
    simp [update, heq]

/-- Every successful transition agrees with the normalized Bayesian formula. -/
theorem successful_update_is_bayes (p q : Distribution Ω) (l : Likelihood Ω)
    (hs : update p l = some q) :
    0 < evidenceMass p l ∧ q.val = bayes p.val l.val := by
  unfold update at hs
  split at hs
  next hz =>
    have hq : posterior p l hz = q := Option.some.inj hs
    exact ⟨hz, congrArg Subtype.val hq.symm⟩
  next hz => cases hs

def step : State Ω → Likelihood Ω → State Ω
  | none, _ => none
  | some p, l => update p l

def read : State Ω → Ω → Option ℚ
  | none, _ => none
  | some p, h => some (p.val h)

def machine : Motion.Machine (State Ω) (Likelihood Ω) Ω (Option ℚ) where
  step := step
  read := read

@[simp] theorem failure_absorbing (l : Likelihood Ω) :
    machine.step none l = none := rfl

@[simp] theorem failure_read (h : Ω) : machine.read none h = none := rfl

@[simp] theorem valid_read (p : Distribution Ω) (h : Ω) :
    machine.read (some p) h = some (p.val h) := rfl

/-- Once conditioning fails, no later likelihood silently repairs the state. -/
theorem failure_run (ls : List (Likelihood Ω)) :
    machine.run none ls = none := by
  induction ls with
  | nil => rfl
  | cons l ls ih => exact ih

theorem successful_support_preservation (p q : Distribution Ω) (l : Likelihood Ω)
    (hs : update p l = some q) (h : Ω) (hz : p.val h = 0) : q.val h = 0 := by
  rw [(successful_update_is_bayes p q l hs).2]
  exact bayes_zero_persists p.val l.val h hz

/-- No finite successful sequence can restore a zero-probability hypothesis. -/
theorem successful_run_preserves_support (ls : List (Likelihood Ω))
    (p q : Distribution Ω) (hs : machine.run (some p) ls = some q)
    (h : Ω) (hz : p.val h = 0) : q.val h = 0 := by
  induction ls generalizing p with
  | nil =>
    have heq : p = q := Option.some.inj hs
    exact heq ▸ hz
  | cons l ls ih =>
    change machine.run (update p l) ls = some q at hs
    cases hu : update p l with
    | none =>
      rw [hu, failure_run] at hs
      cases hs
    | some r =>
      rw [hu] at hs
      exact ih r hs (successful_support_preservation p r l hu h hz)

/-- Querying every hypothesis weight separates all valid states; the explicit
failure output also separates failure, assuming at least one available query. -/
theorem futureEq_iff_eq [Nonempty Ω] (s t : State Ω) :
    Motion.FutureEq machine s t ↔ s = t := by
  constructor
  · intro heq
    cases s with
    | none =>
      cases t with
      | none => rfl
      | some q =>
        obtain ⟨h⟩ := ‹Nonempty Ω›
        have bad := heq.read h
        change none = some (q.val h) at bad
        cases bad
    | some p =>
      cases t with
      | none =>
        obtain ⟨h⟩ := ‹Nonempty Ω›
        have bad := heq.read h
        change some (p.val h) = none at bad
        cases bad
      | some q =>
        apply congrArg some
        apply Subtype.ext
        funext h
        exact Option.some.inj (heq.read h)
  · intro heq
    subst t
    exact Motion.FutureEq.refl machine s

def combine (l₁ l₂ : Likelihood Ω) : Likelihood Ω :=
  ⟨fun h => l₁.val h * l₂.val h,
    fun h => mul_nonneg (l₁.property h) (l₂.property h)⟩

omit [Fintype Ω] in
theorem combine_commutes (l₁ l₂ : Likelihood Ω) : combine l₁ l₂ = combine l₂ l₁ := by
  apply Subtype.ext
  funext h
  exact mul_comm _ _

/-- The second normalizing constant is joint mass divided by first mass. -/
theorem posterior_evidenceMass (p : Distribution Ω) (l₁ l₂ : Likelihood Ω)
    (h₁ : 0 < evidenceMass p l₁) :
    evidenceMass (posterior p l₁ h₁) l₂ =
      evidenceMass p (combine l₁ l₂) / evidenceMass p l₁ := by
  have heq : weight (bayes p.val l₁.val) l₂.val =
      fun h => weight p.val (combine l₁ l₂).val h / evidenceMass p l₁ := by
    funext h
    simp only [weight, bayes, normalize, evidenceMass, combine]
    ring
  change mass (weight (bayes p.val l₁.val) l₂.val) =
    mass (weight p.val (combine l₁ l₂).val) / evidenceMass p l₁
  rw [heq]
  simp only [mass, ← Finset.sum_div]

theorem posterior_evidenceMass_positive (p : Distribution Ω) (l₁ l₂ : Likelihood Ω)
    (h₁ : 0 < evidenceMass p l₁)
    (h₁₂ : 0 < evidenceMass p (combine l₁ l₂)) :
    0 < evidenceMass (posterior p l₁ h₁) l₂ := by
  rw [posterior_evidenceMass]
  exact div_pos h₁₂ h₁

/-- Positive first and joint evidence imply two successful machine steps. -/
theorem two_steps_positive (p : Distribution Ω) (l₁ l₂ : Likelihood Ω)
    (h₁ : 0 < evidenceMass p l₁)
    (h₁₂ : 0 < evidenceMass p (combine l₁ l₂)) :
    machine.run (some p) [l₁, l₂] =
      some (posterior (posterior p l₁ h₁) l₂
        (posterior_evidenceMass_positive p l₁ l₂ h₁ h₁₂)) := by
  change step (update p l₁) l₂ = _
  rw [update_positive p l₁ h₁]
  exact update_positive _ _ _

/-- The two orders reach the same valid distribution, not merely the same
failure state. Positivity assumptions explicitly exclude undefined conditioning. -/
theorem two_steps_commute_successfully (p : Distribution Ω) (l₁ l₂ : Likelihood Ω)
    (h₁ : 0 < evidenceMass p l₁) (h₂ : 0 < evidenceMass p l₂)
    (h₁₂ : 0 < evidenceMass p (combine l₁ l₂)) :
    ∃ q : Distribution Ω,
      machine.run (some p) [l₁, l₂] = some q ∧
      machine.run (some p) [l₂, l₁] = some q := by
  have h₂₁ : 0 < evidenceMass p (combine l₂ l₁) := by
    rw [combine_commutes l₂ l₁]
    exact h₁₂
  let q := posterior (posterior p l₁ h₁) l₂
    (posterior_evidenceMass_positive p l₁ l₂ h₁ h₁₂)
  refine ⟨q, two_steps_positive p l₁ l₂ h₁ h₁₂, ?_⟩
  rw [two_steps_positive p l₂ l₁ h₂ h₂₁]
  apply congrArg some
  apply Subtype.ext
  exact bayes_commutes p.val l₂.val l₁.val (ne_of_gt h₂) (ne_of_gt h₁)

def impossible : Likelihood Ω := ⟨fun _ => 0, fun _ => le_rfl⟩

theorem impossible_fails (p : Distribution Ω) : update p impossible = none := by
  apply (update_none_iff p impossible).2
  simp [evidenceMass, mass, weight, impossible]

/-- A concrete nonempty valid-state instance. -/
def uniformBool : Distribution Bool := ⟨fun _ => 1 / 2, by
  constructor
  · intro h; norm_num
  · norm_num [mass]⟩

def favorsTrue : Likelihood Bool := ⟨fun b => if b then 1 else 1 / 2, by
  intro b
  cases b <;> norm_num⟩

theorem bool_update_read :
    machine.read (machine.step (some uniformBool) favorsTrue) true = some (2 / 3) := by
  norm_num [machine, step, update, posterior, read, uniformBool, favorsTrue,
    evidenceMass, bayes, normalize, mass, weight]

theorem bool_impossible_read :
    machine.read (machine.step (some uniformBool) impossible) true = none := by
  change read (update uniformBool impossible) true = none
  rw [impossible_fails]
  rfl

end Resymbol.Probability
