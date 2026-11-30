module

public import Reasoning.Core

/-!
# Composition of reasoning systems and the boundary of independence

An asynchronous product tags component operations and queries. A fixed operation
updates exactly one component. Its commutation theorem concerns fixed operations;
state-dependent operation selection is a separate controller and can destroy
commutation even when the two local update mechanisms are unchanged.
-/

@[expose] public section

namespace Resymbol.Composition

open Motion

universe uS uT uA uB uQ uR uO uP uS' uT'

variable {S : Type uS} {T : Type uT} {A : Type uA} {B : Type uB}
variable {Q : Type uQ} {R : Type uR} {O : Type uO} {P : Type uP}
variable {S' : Type uS'} {T' : Type uT'}

/-- A tagged event changes its own component; a tagged query reads its own component. -/
def asyncProduct (D : Machine S A Q O) (E : Machine T B R P) :
    Machine (S × T) (Sum A B) (Sum Q R) (Sum O P) where
  step st event := match event with
    | .inl a => (D.step st.1 a, st.2)
    | .inr b => (st.1, E.step st.2 b)
  read st query := match query with
    | .inl q => .inl (D.read st.1 q)
    | .inr r => .inr (E.read st.2 r)

/-- The left component's local invariant survives events of either kind. -/
theorem left_invariant_step (D : Machine S A Q O) (E : Machine T B R P)
    (I : S → Prop) (hI : ∀ s a, I s → I (D.step s a))
    (st : S × T) (event : Sum A B) (h : I st.1) :
    I ((asyncProduct D E).step st event).1 := by
  cases event with
  | inl a => exact hI st.1 a h
  | inr _ => exact h

theorem right_invariant_step (D : Machine S A Q O) (E : Machine T B R P)
    (I : T → Prop) (hI : ∀ t b, I t → I (E.step t b))
    (st : S × T) (event : Sum A B) (h : I st.2) :
    I ((asyncProduct D E).step st event).2 := by
  cases event with
  | inl _ => exact h
  | inr b => exact hI st.2 b h

/-- Independent local invariants compose over arbitrary finite interleavings. -/
theorem product_invariant_run (D : Machine S A Q O) (E : Machine T B R P)
    (I : S → Prop) (J : T → Prop)
    (hI : ∀ s a, I s → I (D.step s a)) (hJ : ∀ t b, J t → J (E.step t b))
    (st : S × T) (events : List (Sum A B)) (h : I st.1 ∧ J st.2) :
    I ((asyncProduct D E).run st events).1 ∧
      J ((asyncProduct D E).run st events).2 := by
  induction events generalizing st with
  | nil => exact h
  | cons event events ih =>
    exact ih ((asyncProduct D E).step st event)
      ⟨left_invariant_step D E I hI st event h.1,
       right_invariant_step D E J hJ st event h.2⟩

/-- Fixed operations on different components commute. -/
theorem independent_events_commute (D : Machine S A Q O) (E : Machine T B R P)
    (st : S × T) (a : A) (b : B) :
    (asyncProduct D E).step ((asyncProduct D E).step st (.inl a)) (.inr b) =
      (asyncProduct D E).step ((asyncProduct D E).step st (.inr b)) (.inl a) := rfl

/-- The exchange remains valid inside any finite prefix and suffix. -/
theorem independent_swap_in_context (D : Machine S A Q O) (E : Machine T B R P)
    (st : S × T) (a : A) (b : B) (before after : List (Sum A B)) :
    (asyncProduct D E).run st (before ++ (.inl a :: .inr b :: after)) =
      (asyncProduct D E).run st (before ++ (.inr b :: .inl a :: after)) := by
  simp only [Machine.run_append, Machine.run_cons]
  rfl

def leftEvents : List (Sum A B) → List A
  | [] => []
  | .inl a :: events => a :: leftEvents events
  | .inr _ :: events => leftEvents events

def rightEvents : List (Sum A B) → List B
  | [] => []
  | .inl _ :: events => rightEvents events
  | .inr b :: events => b :: rightEvents events

/-- A product trajectory factors into the two component words, preserving each
component's internal event order while forgetting the interleaving. -/
theorem product_run_factors (D : Machine S A Q O) (E : Machine T B R P)
    (st : S × T) (events : List (Sum A B)) :
    (asyncProduct D E).run st events =
      (D.run st.1 (leftEvents events), E.run st.2 (rightEvents events)) := by
  induction events generalizing st with
  | nil => rfl
  | cons event events ih =>
    cases event with
    | inl a => exact ih (D.step st.1 a, st.2)
    | inr b => exact ih (st.1, E.step st.2 b)

/-- Exact abstractions compose componentwise, including both updates and queries. -/
def productAbstraction {D : Machine S A Q O} {E : Machine T B R P}
    {D' : Machine S' A Q O} {E' : Machine T' B R P}
    (f : Abstraction D D') (g : Abstraction E E') :
    Abstraction (asyncProduct D E) (asyncProduct D' E') where
  map st := (f.map st.1, g.map st.2)
  step_commute st event := by
    cases event with
    | inl a => exact Prod.ext (f.step_commute st.1 a) rfl
    | inr b => exact Prod.ext rfl (g.step_commute st.2 b)
  read_commute st query := by
    cases query with
    | inl q => exact congrArg (Sum.inl : O → Sum O P) (f.read_commute st.1 q)
    | inr r => exact congrArg (Sum.inr : P → Sum O P) (g.read_commute st.2 r)

/-- A controller chooses the left action using the current right state. -/
def leftPolicyStep (D : Machine S A Q O) (E : Machine T B R P)
    (policy : T → A) (st : S × T) : S × T :=
  (asyncProduct D E).step st (.inl (policy st.2))

/-- A controller chooses the right action using the current left state. -/
def rightPolicyStep (D : Machine S A Q O) (E : Machine T B R P)
    (policy : S → B) (st : S × T) : S × T :=
  (asyncProduct D E).step st (.inr (policy st.1))

/-- A sufficient, pointwise condition for two cross-state policies to commute:
each selected action remains unchanged by the other component's update. -/
theorem policies_commute_of_stable_choices
    (D : Machine S A Q O) (E : Machine T B R P)
    (leftPolicy : T → A) (rightPolicy : S → B) (st : S × T)
    (hleft : leftPolicy (E.step st.2 (rightPolicy st.1)) = leftPolicy st.2)
    (hright : rightPolicy (D.step st.1 (leftPolicy st.2)) = rightPolicy st.1) :
    rightPolicyStep D E rightPolicy (leftPolicyStep D E leftPolicy st) =
      leftPolicyStep D E leftPolicy (rightPolicyStep D E rightPolicy st) := by
  change (D.step st.1 (leftPolicy st.2),
      E.step st.2 (rightPolicy (D.step st.1 (leftPolicy st.2)))) =
    (D.step st.1 (leftPolicy (E.step st.2 (rightPolicy st.1))),
      E.step st.2 (rightPolicy st.1))
  rw [hleft, hright]

theorem product_map_leftPolicyStep
    {D : Machine S A Q O} {E : Machine T B R P}
    {D' : Machine S' A Q O} {E' : Machine T' B R P}
    (f : Abstraction D D') (g : Abstraction E E')
    (policy : T → A) (policy' : T' → A)
    (hpolicy : ∀ t, policy' (g.map t) = policy t) (st : S × T) :
    (productAbstraction f g).map (leftPolicyStep D E policy st) =
      leftPolicyStep D' E' policy' ((productAbstraction f g).map st) := by
  change (f.map (D.step st.1 (policy st.2)), g.map st.2) =
    (D'.step (f.map st.1) (policy' (g.map st.2)), g.map st.2)
  rw [hpolicy, f.step_commute]

theorem product_map_rightPolicyStep
    {D : Machine S A Q O} {E : Machine T B R P}
    {D' : Machine S' A Q O} {E' : Machine T' B R P}
    (f : Abstraction D D') (g : Abstraction E E')
    (policy : S → B) (policy' : S' → B)
    (hpolicy : ∀ s, policy' (f.map s) = policy s) (st : S × T) :
    (productAbstraction f g).map (rightPolicyStep D E policy st) =
      rightPolicyStep D' E' policy' ((productAbstraction f g).map st) := by
  change (f.map st.1, g.map (E.step st.2 (policy st.1))) =
    (f.map st.1, E'.step (g.map st.2) (policy' (f.map st.1)))
  rw [hpolicy, g.step_commute]

/-- One global operation is a left update followed by a right update. The second
policy sees the already updated left state, so this permits directed coupling. -/
def sweepMachine (D : Machine S A Q O) (E : Machine T B R P)
    (leftPolicy : T → A) (rightPolicy : S → B) :
    Machine (S × T) Unit (Sum Q R) (Sum O P) where
  step st _ := rightPolicyStep D E rightPolicy (leftPolicyStep D E leftPolicy st)
  read := (asyncProduct D E).read

/-- Coupled sweeps also preserve exact abstraction when action selection respects
the component encodings. No commutation of the two policies is assumed. -/
def sweepAbstraction
    {D : Machine S A Q O} {E : Machine T B R P}
    {D' : Machine S' A Q O} {E' : Machine T' B R P}
    (f : Abstraction D D') (g : Abstraction E E')
    (leftPolicy : T → A) (leftPolicy' : T' → A)
    (rightPolicy : S → B) (rightPolicy' : S' → B)
    (hleft : ∀ t, leftPolicy' (g.map t) = leftPolicy t)
    (hright : ∀ s, rightPolicy' (f.map s) = rightPolicy s) :
    Abstraction (sweepMachine D E leftPolicy rightPolicy)
      (sweepMachine D' E' leftPolicy' rightPolicy') where
  map := (productAbstraction f g).map
  step_commute st _ := by
    change (productAbstraction f g).map
        (rightPolicyStep D E rightPolicy (leftPolicyStep D E leftPolicy st)) =
      rightPolicyStep D' E' rightPolicy'
        (leftPolicyStep D' E' leftPolicy' ((productAbstraction f g).map st))
    rw [product_map_rightPolicyStep f g rightPolicy rightPolicy' hright,
      product_map_leftPolicyStep f g leftPolicy leftPolicy' hleft]
  read_commute := (productAbstraction f g).read_commute

/-- Each bit accepts a local assignment action and exposes its current value. -/
def bitMachine : Machine Bool Bool Unit Bool where
  step _ action := action
  read state _ := state

def copyRightToLeft : Bool × Bool → Bool × Bool :=
  leftPolicyStep bitMachine bitMachine id

def copyLeftToRight : Bool × Bool → Bool × Bool :=
  rightPolicyStep bitMachine bitMachine id

theorem left_then_right_copy :
    copyLeftToRight (copyRightToLeft (false, true)) = (true, true) := rfl

theorem right_then_left_copy :
    copyRightToLeft (copyLeftToRight (false, true)) = (false, false) := rfl

/-- Noncommutation comes from adaptive action selection across components, even
though every selected event still updates only its own component. -/
theorem coupled_policy_order_effect :
    copyLeftToRight (copyRightToLeft (false, true)) ≠
      copyRightToLeft (copyLeftToRight (false, true)) := by
  decide

end Resymbol.Composition
