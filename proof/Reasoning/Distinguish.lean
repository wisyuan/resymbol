module

public import Reasoning.Core
public import Reasoning.Models
public import Reasoning.Revision

/-!
# Algebraic obstructions to identifying candidate mechanisms

The input alphabet is fixed: an event in one system is matched with that same
event in the other. Word equations are properties of complete states, not of an
arbitrary readout. A bijective change of state coordinates preserves these laws.

For an observable distinction we additionally require the specified readout to
be preserved. The explicit Bayesian witness uses a uniform Boolean prior and
the same likelihood factor on each application; it does not justify counting
the same observed datum twice. Its two posterior states are valid probabilities.
-/

@[expose] public section

namespace Resymbol.Distinguish

open Resymbol.Motion

universe u v w z u'

variable {S : Type u} {Z : Type u'} {A : Type v} {Q : Type w} {O : Type z}

/-- Equality of two operation words at every complete state. -/
def WordLaw (D : Machine S A Q O) (lhs rhs : List A) : Prop :=
  ∀ s, D.run s lhs = D.run s rhs

/-- A surjective exact abstraction preserves all operation-word equations. -/
theorem wordLaw_of_surjective_abstraction
    {D : Machine S A Q O} {E : Machine Z A Q O} (f : Abstraction D E)
    (hsurj : Function.Surjective f.map) {lhs rhs : List A}
    (h : WordLaw D lhs rhs) : WordLaw E lhs rhs := by
  intro z
  obtain ⟨s, rfl⟩ := hsurj z
  rw [← f.map_run, ← f.map_run, h s]

/-- An injective exact abstraction reflects operation-word equations. -/
theorem wordLaw_of_injective_abstraction
    {D : Machine S A Q O} {E : Machine Z A Q O} (f : Abstraction D E)
    (hinj : Function.Injective f.map) {lhs rhs : List A}
    (h : WordLaw E lhs rhs) : WordLaw D lhs rhs := by
  intro s
  apply hinj
  rw [f.map_run, f.map_run, h (f.map s)]

/-- Both events and queries are fixed, and the state encoding is bijective. -/
structure Conjugacy (D : Machine S A Q O) (E : Machine Z A Q O)
    extends Abstraction D E where
  bijective : Function.Bijective toAbstraction.map

theorem Conjugacy.wordLaw_iff
    {D : Machine S A Q O} {E : Machine Z A Q O} (f : Conjugacy D E)
    (lhs rhs : List A) : WordLaw D lhs rhs ↔ WordLaw E lhs rhs :=
  ⟨wordLaw_of_surjective_abstraction f.toAbstraction f.bijective.2,
    wordLaw_of_injective_abstraction f.toAbstraction f.bijective.1⟩

/-- Repeating an event is a word equation, so idempotence is invariant. -/
theorem Conjugacy.idempotence_iff
    {D : Machine S A Q O} {E : Machine Z A Q O} (f : Conjugacy D E) (a : A) :
    (∀ s, D.step (D.step s a) a = D.step s a) ↔
      (∀ z, E.step (E.step z a) a = E.step z a) :=
  f.wordLaw_iff [a, a] [a]

/-- Commutation is invariant under a bijective encoding preserving both events. -/
theorem Conjugacy.commutation_iff
    {D : Machine S A Q O} {E : Machine Z A Q O} (f : Conjugacy D E) (a b : A) :
    (∀ s, D.step (D.step s a) b = D.step (D.step s b) a) ↔
      (∀ z, E.step (E.step z a) b = E.step (E.step z b) a) :=
  f.wordLaw_iff [a, b] [b, a]

/-- Injectivity alone reflects idempotence for an intertwined pair of operators.
This statement concerns complete states and makes no observational claim. -/
theorem idempotent_of_injective_intertwining (f : S → S) (g : Z → Z)
    (encode : S → Z) (hinj : Function.Injective encode)
    (hstep : ∀ s, encode (f s) = g (encode s))
    (hg : ∀ z, g (g z) = g z) : ∀ s, f (f s) = f s := by
  intro s
  apply hinj
  simp only [hstep, hg]

/-- No injectivity is required for this observational implication: if the
target event is idempotent, all source observations after one and two copies
must agree whenever the declared observations and event are preserved. -/
theorem read_repetition_equal_of_idempotent_target
    {D : Machine S A Q O} {E : Machine Z A Q O} (f : Abstraction D E)
    (a : A) (hg : ∀ z, E.step (E.step z a) a = E.step z a) (s : S) (q : Q) :
    D.read (D.step (D.step s a) a) q = D.read (D.step s a) q := by
  simp only [f.read_commute, f.step_commute, hg]

namespace SoftVsLex

open Resymbol.Models.Evidence Resymbol.Revision

def prior : Bool → ℚ := fun _ => 1 / 2

def likelihood : Bool → ℚ := fun b => if b then 1 else 1 / 2

def softStep (w : Bool → ℚ) : Bool → ℚ := bayes w likelihood

theorem soft_repetition_changes_readout :
    softStep (softStep prior) true ≠ softStep prior true :=
  repeated_evidence_nonidempotent

/-- The witness stays in the probability domain; no zero-mass convention
is responsible for the distinction. -/
theorem soft_witness_probability_valid :
    IsProbability prior ∧ IsProbability (softStep prior) ∧
      IsProbability (softStep (softStep prior)) := by
  norm_num [IsProbability, softStep, prior, likelihood, bayes, normalize, mass, weight]

theorem soft_witness_values :
    softStep prior true = 2 / 3 ∧ softStep (softStep prior) true = 4 / 5 := by
  norm_num [softStep, prior, likelihood, bayes, normalize, mass, weight]

/-- Fixed soft-likelihood accumulation cannot be injectively encoded as a
fixed lexicographic evidence revision while preserving that event. -/
theorem no_injective_soft_to_lex {α : Type*} (evidence : α → Bool) :
    ¬ ∃ encode : (Bool → ℚ) → List α, Function.Injective encode ∧
      ∀ w, encode (softStep w) = lexRev evidence (encode w) := by
  intro ⟨encode, hinj, hstep⟩
  have h := idempotent_of_injective_intertwining softStep (lexRev evidence)
    encode hinj hstep (lexRev_idempotent evidence) prior
  exact soft_repetition_changes_readout (congrFun h true)

/-- In particular no reversible state-coordinate change identifies the events.
The source operator is defined algebraically on rational weights; the
obstruction already occurs on the valid probability witness above. -/
theorem no_soft_lex_state_conjugacy {α : Type*} (evidence : α → Bool) :
    ¬ ∃ encode : (Bool → ℚ) ≃ List α,
      ∀ w, encode (softStep w) = lexRev evidence (encode w) := by
  intro ⟨encode, hstep⟩
  exact no_injective_soft_to_lex evidence ⟨encode, encode.injective, hstep⟩

/-- A genuine observation-based obstruction needs much less than a global
conjugacy: it already rules out fitting these two posterior readings along
one matched two-event trajectory with a fixed readout from lexicographic state.
The calibrated observable here is the posterior probability of `true`. -/
theorem no_matching_two_step_readouts {α : Type*} (evidence : α → Bool)
    (readout : List α → ℚ) :
    ¬ ∃ ranking : List α,
      readout (lexRev evidence ranking) = softStep prior true ∧
      readout (lexRev evidence (lexRev evidence ranking)) =
        softStep (softStep prior) true := by
  intro ⟨ranking, hone, htwo⟩
  apply soft_repetition_changes_readout
  calc
    softStep (softStep prior) true =
        readout (lexRev evidence (lexRev evidence ranking)) := htwo.symm
    _ = readout (lexRev evidence ranking) := congrArg readout (lexRev_idempotent _ _)
    _ = softStep prior true := hone

/-- If the readout hides everything, the two mechanisms produce the same
observations for every finite input word, despite the state-level obstruction.
Thus nonconjugacy alone is not evidence of observational distinguishability. -/
def silentMachine {X : Type*} (step : X → X) : Machine X Unit Unit Unit where
  step x _ := step x
  read _ _ := ()

theorem silent_behaviors_equal {α : Type*} (evidence : α → Bool)
    (w : Bool → ℚ) (ranking : List α) (events : List Unit) (q : Unit) :
    (silentMachine softStep).read ((silentMachine softStep).run w events) q =
      (silentMachine (lexRev evidence)).read
        ((silentMachine (lexRev evidence)).run ranking events) q := rfl

end SoftVsLex

end Resymbol.Distinguish
