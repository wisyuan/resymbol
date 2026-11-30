module

public import Mathlib.Data.Quot

/-!
# Future behaviour as a carrier-independent state

The input alphabet includes whichever operations and interventions the model permits.
Time here counts these operations, not tokens, physical time, or network layers.
All results concern deterministic total systems with a fixed query and input family.
-/

@[expose] public section

namespace Resymbol.Motion

universe u v w z u' u''

/-- A controlled system with a query-indexed observation interface. -/
structure Machine (S : Type u) (A : Type v) (Q : Type w) (O : Type z) where
  step : S → A → S
  read : S → Q → O

variable {S : Type u} {A : Type v} {Q : Type w} {O : Type z}
variable {Z : Type u'} {W : Type u''}

/-- Execute a finite word of operations from left to right. -/
def Machine.run (D : Machine S A Q O) (s : S) : List A → S
  | [] => s
  | a :: as => D.run (D.step s a) as

@[simp] theorem Machine.run_nil (D : Machine S A Q O) (s : S) :
    D.run s [] = s := rfl

@[simp] theorem Machine.run_cons (D : Machine S A Q O) (s : S) (a : A) (as : List A) :
    D.run s (a :: as) = D.run (D.step s a) as := rfl

theorem Machine.run_append (D : Machine S A Q O) (s : S) (as bs : List A) :
    D.run s (as ++ bs) = D.run (D.run s as) bs := by
  induction as generalizing s with
  | nil => rfl
  | cons a as ih => exact ih (D.step s a)

/-- Equality of all future operation-query responses, including the empty word. -/
def FutureEq (D : Machine S A Q O) (s t : S) : Prop :=
  ∀ (as : List A) (q : Q), D.read (D.run s as) q = D.read (D.run t as) q

theorem FutureEq.refl (D : Machine S A Q O) (s : S) : FutureEq D s s :=
  fun _ _ => rfl

theorem FutureEq.symm {D : Machine S A Q O} {s t : S}
    (h : FutureEq D s t) : FutureEq D t s := fun as q => (h as q).symm

theorem FutureEq.trans {D : Machine S A Q O} {s t r : S}
    (hst : FutureEq D s t) (htr : FutureEq D t r) : FutureEq D s r :=
  fun as q => (hst as q).trans (htr as q)

theorem FutureEq.read {D : Machine S A Q O} {s t : S}
    (h : FutureEq D s t) (q : Q) : D.read s q = D.read t q := h [] q

/-- The future equivalence is automatically a transition congruence. -/
theorem FutureEq.step {D : Machine S A Q O} {s t : S}
    (h : FutureEq D s t) (a : A) : FutureEq D (D.step s a) (D.step t a) :=
  fun as q => h (a :: as) q

/-- Every observation-preserving transition relation lies inside future equivalence.
No equivalence-relation assumptions on `R` are needed. -/
theorem relation_implies_futureEq (D : Machine S A Q O) (R : S → S → Prop)
    (hread : ∀ s t, R s t → ∀ q, D.read s q = D.read t q)
    (hstep : ∀ s t, R s t → ∀ a, R (D.step s a) (D.step t a))
    {s t : S} (hst : R s t) : FutureEq D s t := by
  intro as q
  induction as generalizing s t with
  | nil => exact hread s t hst q
  | cons a as ih => exact ih (hstep s t hst a)

def behavioralSetoid (D : Machine S A Q O) : Setoid S where
  r := FutureEq D
  iseqv := ⟨FutureEq.refl D, FutureEq.symm, FutureEq.trans⟩

/-- Minimal states relative to the specified operations and queries. -/
abbrev BehavioralState (D : Machine S A Q O) := Quotient (behavioralSetoid D)

def project (D : Machine S A Q O) (s : S) : BehavioralState D :=
  Quotient.mk (behavioralSetoid D) s

/-- Both the transition and the readout descend to the behavioural quotient. -/
def quotientMachine (D : Machine S A Q O) : Machine (BehavioralState D) A Q O where
  step x a := Quotient.lift (fun s => project D (D.step s a))
    (fun _ _ h => Quotient.sound (FutureEq.step h a)) x
  read x q := Quotient.lift (fun s => D.read s q)
    (fun _ _ h => FutureEq.read h q) x

@[simp] theorem quotientMachine_step_project (D : Machine S A Q O) (s : S) (a : A) :
    (quotientMachine D).step (project D s) a = project D (D.step s a) := rfl

@[simp] theorem quotientMachine_read_project (D : Machine S A Q O) (s : S) (q : Q) :
    (quotientMachine D).read (project D s) q = D.read s q := rfl

/-- An exact abstraction preserves both updates and the declared observations. -/
structure Abstraction (D : Machine S A Q O) (E : Machine Z A Q O) where
  map : S → Z
  step_commute : ∀ s a, map (D.step s a) = E.step (map s) a
  read_commute : ∀ s q, D.read s q = E.read (map s) q

/-- A single commuting transition square entails every finite transition word. -/
theorem Abstraction.map_run {D : Machine S A Q O} {E : Machine Z A Q O}
    (f : Abstraction D E) (s : S) (as : List A) :
    f.map (D.run s as) = E.run (f.map s) as := by
  induction as generalizing s with
  | nil => rfl
  | cons a as ih =>
    change f.map (D.run (D.step s a) as) = E.run (E.step (f.map s) a) as
    rw [ih, f.step_commute]

theorem Abstraction.behavior_preserved {D : Machine S A Q O} {E : Machine Z A Q O}
    (f : Abstraction D E) (s : S) (as : List A) (q : Q) :
    D.read (D.run s as) q = E.read (E.run (f.map s) as) q := by
  rw [f.read_commute, f.map_run]

/-- An exact representation cannot merge futures that the original system distinguishes. -/
theorem Abstraction.kernel_refines_futureEq {D : Machine S A Q O}
    {E : Machine Z A Q O} (f : Abstraction D E) {s t : S}
    (h : f.map s = f.map t) : FutureEq D s t := by
  intro as q
  rw [f.behavior_preserved, f.behavior_preserved, h]

theorem Abstraction.futureEq_iff {D : Machine S A Q O} {E : Machine Z A Q O}
    (f : Abstraction D E) (s t : S) :
    FutureEq D s t ↔ FutureEq E (f.map s) (f.map t) := by
  constructor
  · intro h as q
    rw [← f.behavior_preserved, ← f.behavior_preserved]
    exact h as q
  · intro h as q
    rw [f.behavior_preserved, f.behavior_preserved]
    exact h as q

def Abstraction.comp {D : Machine S A Q O} {E : Machine Z A Q O}
    {F : Machine W A Q O} (f : Abstraction D E) (g : Abstraction E F) :
    Abstraction D F where
  map := g.map ∘ f.map
  step_commute s a := by
    change g.map (f.map (D.step s a)) = F.step (g.map (f.map s)) a
    rw [f.step_commute, g.step_commute]
  read_commute s q := (f.read_commute s q).trans (g.read_commute (f.map s) q)

def quotientAbstraction (D : Machine S A Q O) : Abstraction D (quotientMachine D) where
  map := project D
  step_commute _ _ := rfl
  read_commute _ _ := rfl

theorem project_eq_iff_futureEq (D : Machine S A Q O) (s t : S) :
    project D s = project D t ↔ FutureEq D s t := by
  constructor
  · exact Quotient.exact
  · intro h
    exact @Quotient.sound S (behavioralSetoid D) s t h

/-- An encoding is sufficient when each of its fibers has a single future behavior. -/
def FutureSufficient (D : Machine S A Q O) (encode : S → Z) : Prop :=
  ∀ s t, encode s = encode t → FutureEq D s t

theorem Abstraction.futureSufficient {D : Machine S A Q O} {E : Machine Z A Q O}
    (f : Abstraction D E) : FutureSufficient D f.map :=
  fun _ _ h => f.kernel_refines_futureEq h

def encodingSetoid (encode : S → Z) : Setoid S where
  r s t := encode s = encode t
  iseqv := ⟨fun _ => rfl, Eq.symm, Eq.trans⟩

/-- The realized encodings, expressed without making choices for unreachable codes. -/
abbrev EncodedState (encode : S → Z) := Quotient (encodingSetoid encode)

/-- Every sufficient encoding has a canonical map onto minimal behavioral states. -/
def minimizeEncoding (D : Machine S A Q O) (encode : S → Z)
    (h : FutureSufficient D encode) : EncodedState encode → BehavioralState D :=
  Quotient.lift (project D) (fun s t hst => Quotient.sound (h s t hst))

theorem minimizeEncoding_surjective (D : Machine S A Q O) (encode : S → Z)
    (h : FutureSufficient D encode) :
    ∀ y, ∃ x, minimizeEncoding D encode h x = y := by
  intro y
  refine Quotient.inductionOn y ?_
  intro s
  exact ⟨Quotient.mk (encodingSetoid encode) s, rfl⟩

/-- The canonical map is unique among maps agreeing with the state projections. -/
theorem minimizeEncoding_unique (D : Machine S A Q O) (encode : S → Z)
    (h : FutureSufficient D encode) (g : EncodedState encode → BehavioralState D)
    (hg : ∀ s, g (Quotient.mk (encodingSetoid encode) s) = project D s) :
    g = minimizeEncoding D encode h := by
  funext x
  refine Quotient.inductionOn x ?_
  intro s
  exact hg s

/-- The quotient has no distinct states with identical declared futures. -/
theorem quotient_behaviorally_separated (D : Machine S A Q O)
    (x y : BehavioralState D) : FutureEq (quotientMachine D) x y ↔ x = y := by
  induction x using Quotient.inductionOn with
  | h s =>
    induction y using Quotient.inductionOn with
    | h t =>
      exact ((quotientAbstraction D).futureEq_iff s t).symm.trans
        (project_eq_iff_futureEq D s t).symm

/-- Query-only representations can merge states with different future behavior. -/
inductive HiddenState where
  | quiet
  | armed
  | revealed

def hiddenMachine : Machine HiddenState Unit Unit Bool where
  step s _ := match s with
    | .quiet => .quiet
    | .armed => .revealed
    | .revealed => .revealed
  read s _ := match s with
    | .quiet => false
    | .armed => false
    | .revealed => true

theorem current_read_does_not_determine_future :
    (∀ q, hiddenMachine.read .quiet q = hiddenMachine.read .armed q) ∧
      ¬ FutureEq hiddenMachine .quiet .armed := by
  constructor
  · intro q; rfl
  · intro h
    have bad := h [()] ()
    change false = true at bad
    cases bad

end Resymbol.Motion
