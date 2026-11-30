module

public import Mathlib.Algebra.BigOperators.Field
public import Mathlib.Algebra.Order.Field.Rat
public import Mathlib.Tactic.Ring
public import Mathlib.Tactic.NormNum

/-!
# Two candidate mechanisms of reasoning motion

The first mechanism is finite Bayesian evidence accumulation.  The second is
symbolic rule revision separated from execution.  These are mathematical
candidates, not claims that a biological or artificial reasoner implements them.

All likelihoods in the commutation theorem are fixed functions on a common
hypothesis type.  History-dependent likelihood selection is outside that theorem.
-/

@[expose] public section

namespace Resymbol.Models

namespace Evidence

variable {Ω : Type*}

/-- Multiplicative evidence accumulation before normalization. -/
def weight (w likelihood : Ω → ℚ) : Ω → ℚ :=
  fun h => w h * likelihood h

theorem weight_commutes (w l₁ l₂ : Ω → ℚ) :
    weight (weight w l₁) l₂ = weight (weight w l₂) l₁ := by
  funext h
  simp only [weight]
  ring

/-- Evidence multiplication cannot restore a hypothesis with zero weight. -/
theorem zero_weight_persists (w likelihood : Ω → ℚ) (h : Ω)
    (hw : w h = 0) : weight w likelihood h = 0 := by
  simp [weight, hw]

variable [Fintype Ω]

def mass (w : Ω → ℚ) : ℚ := ∑ h, w h

/-- Algebraic normalization. It is a probability distribution only with the
nonnegativity and nonzero-mass conditions established below. -/
def normalize (w : Ω → ℚ) : Ω → ℚ := fun h => w h / mass w

def bayes (w likelihood : Ω → ℚ) : Ω → ℚ := normalize (weight w likelihood)

def IsProbability (w : Ω → ℚ) : Prop :=
  (∀ h, 0 ≤ w h) ∧ mass w = 1

theorem normalized_mass (w : Ω → ℚ) (hw : mass w ≠ 0) :
    mass (normalize w) = 1 := by
  simp only [mass, normalize, ← Finset.sum_div]
  exact div_self hw

theorem bayes_is_probability (w likelihood : Ω → ℚ)
    (hw : ∀ h, 0 ≤ w h) (hl : ∀ h, 0 ≤ likelihood h)
    (hz : 0 < mass (weight w likelihood)) :
    IsProbability (bayes w likelihood) := by
  constructor
  · intro h
    exact div_nonneg (mul_nonneg (hw h) (hl h)) (le_of_lt hz)
  · exact normalized_mass _ (ne_of_gt hz)

theorem normalize_div (w : Ω → ℚ) (a : ℚ) (ha : a ≠ 0) :
    normalize (fun h => w h / a) = normalize w := by
  funext h
  simp only [normalize, mass, ← Finset.sum_div]
  exact div_div_div_cancel_right₀ ha _ _

/-- Repeated Bayesian updates are equivalent to one update with the product
likelihood, provided the first update is defined with nonzero evidence mass. -/
theorem bayes_twice (w l₁ l₂ : Ω → ℚ)
    (hz : mass (weight w l₁) ≠ 0) :
    bayes (bayes w l₁) l₂ = bayes w (fun h => l₁ h * l₂ h) := by
  have heq : weight (bayes w l₁) l₂ =
      fun h => weight w (fun k => l₁ k * l₂ k) h / mass (weight w l₁) := by
    funext h
    simp only [weight, bayes, normalize]
    ring
  change normalize (weight (bayes w l₁) l₂) =
    normalize (weight w (fun h => l₁ h * l₂ h))
  rw [heq]
  exact normalize_div _ _ hz

/-- Order invariance for fixed likelihoods on the same hypothesis space.
For a probability interpretation the combined evidence must also have positive
mass. Without it the algebra still holds because Lean's field division is total. -/
theorem bayes_commutes (w l₁ l₂ : Ω → ℚ)
    (h₁ : mass (weight w l₁) ≠ 0)
    (h₂ : mass (weight w l₂) ≠ 0) :
    bayes (bayes w l₁) l₂ = bayes (bayes w l₂) l₁ := by
  rw [bayes_twice w l₁ l₂ h₁, bayes_twice w l₂ l₁ h₂]
  congr 1
  funext h
  exact mul_comm _ _

/-- Probability-valid order invariance, with every required evidence mass
explicitly positive. Both sequential results are actual finite probabilities. -/
theorem bayes_order_invariant_probabilities (w l₁ l₂ : Ω → ℚ)
    (hw : ∀ h, 0 ≤ w h)
    (hl₁ : ∀ h, 0 ≤ l₁ h) (hl₂ : ∀ h, 0 ≤ l₂ h)
    (h₁ : 0 < mass (weight w l₁))
    (h₂ : 0 < mass (weight w l₂))
    (h₁₂ : 0 < mass (weight w (fun h => l₁ h * l₂ h))) :
    IsProbability (bayes (bayes w l₁) l₂) ∧
    IsProbability (bayes (bayes w l₂) l₁) ∧
    bayes (bayes w l₁) l₂ = bayes (bayes w l₂) l₁ := by
  have hc := bayes_commutes w l₁ l₂ (ne_of_gt h₁) (ne_of_gt h₂)
  have hp : IsProbability (bayes (bayes w l₁) l₂) := by
    rw [bayes_twice w l₁ l₂ (ne_of_gt h₁)]
    exact bayes_is_probability w _ hw (fun h => mul_nonneg (hl₁ h) (hl₂ h)) h₁₂
  exact ⟨hp, hc ▸ hp, hc⟩

theorem bayes_zero_persists (w likelihood : Ω → ℚ) (h : Ω)
    (hw : w h = 0) : bayes w likelihood h = 0 := by
  simp [bayes, normalize, weight, hw]

theorem unit_likelihood_preserves_probability (w : Ω → ℚ) (hw : mass w = 1) :
    bayes w (fun _ => 1) = w := by
  have heq : weight w (fun _ => 1) = w := by
    funext h
    exact mul_one _
  unfold bayes
  rw [heq]
  funext h
  simp only [normalize, hw, div_one]

/-- Treating a repeated datum as another independent likelihood factor is
not idempotent: the posterior odds change again. This is a model prediction,
not permission to double-count the same observation in Bayesian inference. -/
theorem repeated_evidence_nonidempotent :
    let w : Bool → ℚ := fun _ => 1 / 2
    let likelihood : Bool → ℚ := fun b => if b then 1 else 1 / 2
    bayes (bayes w likelihood) likelihood true ≠ bayes w likelihood true := by
  norm_num [bayes, normalize, mass, weight]

end Evidence

namespace Symbolic

inductive Node where
  | A | B | C | D | E
  deriving DecidableEq, Repr

inductive Action where
  | a | b
  deriving DecidableEq, Repr

structure State where
  rules : Node → Action → Node
  position : Node

def oldRules : Node → Action → Node
  | .A, .a => .B
  | .B, .b => .C
  | .D, .b => .E
  | n, _ => n

def newRules : Node → Action → Node
  | .A, .a => .D
  | n, action => oldRules n action

def initial : State := ⟨oldRules, .A⟩

def execute (s : State) (action : Action) : State :=
  { s with position := s.rules s.position action }

def revise (s : State) : State := { s with rules := newRules }

def restart (s : State) : State := { s with position := .A }

theorem revision_preserves_position (s : State) :
    (revise s).position = s.position := rfl

def afterFirst : State := execute initial .a

theorem revised_continue_result :
    (execute (revise afterFirst) .b).position = .C := rfl

theorem revised_restart_result :
    (execute (execute (restart (revise afterFirst)) .a) .b).position = .E := rfl

/-- Revising a rule while preserving the current execution position differs
from revising the rule and recomputing the path from its initial position. -/
theorem continuation_differs_from_restart :
    (execute (revise afterFirst) .b).position ≠
      (execute (execute (restart (revise afterFirst)) .a) .b).position := by
  decide

/-- Same current-position observation, different response to a future action:
position alone is not a sufficient state when rules can change. -/
theorem position_observation_is_insufficient :
    initial.position = (revise initial).position ∧
      (execute initial .a).position ≠ (execute (revise initial) .a).position := by
  constructor
  · rfl
  · decide

/-- Rule revision and execution do not in general commute. -/
theorem revision_execution_noncommute :
    (revise (execute initial .a)).position ≠
      (execute (revise initial) .a).position := by
  decide

end Symbolic

namespace Composition

variable {X Y : Type*}

def updateLeft (f : X → X) (s : X × Y) : X × Y := (f s.1, s.2)

def updateRight (g : Y → Y) (s : X × Y) : X × Y := (s.1, g s.2)

/-- Independent coordinate updates commute; the functions are unrestricted. -/
theorem independent_updates_commute (f : X → X) (g : Y → Y) (s : X × Y) :
    updateRight g (updateLeft f s) = updateLeft f (updateRight g s) := rfl

/-- Even simple same-coordinate updates need not commute. -/
theorem same_coordinate_noncommute :
    (fun x : ℕ => x + 1) ((fun x : ℕ => 2 * x) 0) ≠
      (fun x : ℕ => 2 * x) ((fun x : ℕ => x + 1) 0) := by
  decide

end Composition

end Resymbol.Models
