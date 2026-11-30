module

public import Reasoning.Core

/-!
# Adaptive finite interaction

A policy sees only the declared query answers. Its next action and query may
depend on all visible history through the continuation selected at each node.
The index bounds the number of action/query nodes on every branch.
-/

@[expose] public section

namespace Resymbol.Interaction

open Resymbol.Motion

universe u v w z r u'

inductive Policy (A : Type v) (Q : Type w) (O : Type z) (V : Type r) : Nat → Type _ where
  | stop {n : Nat} (value : V) : Policy A Q O V n
  | act {n : Nat} (action : A) (next : Policy A Q O V n) : Policy A Q O V (n + 1)
  | ask {n : Nat} (query : Q) (next : O → Policy A Q O V n) : Policy A Q O V (n + 1)

inductive Event (A : Type v) (Q : Type w) (O : Type z) where
  | input (a : A)
  | answer (q : Q) (o : O)

def prepend {A Q O V : Type*} (event : Event A Q O)
    (outcome : List (Event A Q O) × V) : List (Event A Q O) × V :=
  (event :: outcome.1, outcome.2)

def evaluate {S : Type u} {A : Type v} {Q : Type w} {O : Type z} {V : Type r}
    (D : Machine S A Q O) : {n : Nat} → Policy A Q O V n → S → List (Event A Q O) × V
  | _, .stop value, _ => ([], value)
  | _, .act action next, s =>
      prepend (.input action) (evaluate D next (D.step s action))
  | _, .ask query next, s =>
      prepend (.answer query (D.read s query)) (evaluate D (next (D.read s query)) s)

/-- Equal futures entail equal transcripts and returned values for any bounded
adaptive policy using only the specified interface. -/
theorem futureEq_preserves_interaction
    {S : Type u} {A : Type v} {Q : Type w} {O : Type z} {V : Type r}
    (D : Machine S A Q O) {n : Nat} (policy : Policy A Q O V n)
    {s t : S} (h : FutureEq D s t) :
    evaluate D policy s = evaluate D policy t := by
  induction policy generalizing s t with
  | stop value => rfl
  | act action next ih =>
    simp only [evaluate]
    rw [ih (h.step action)]
  | ask query next ih =>
    simp only [evaluate]
    rw [h.read query]
    rw [ih (D.read t query) h]

/-- Exact abstract execution remains valid when later operations are chosen
after seeing previous query answers, rather than fixed in advance. -/
theorem abstraction_preserves_interaction
    {S : Type u} {Z : Type u'} {A : Type v} {Q : Type w} {O : Type z} {V : Type r}
    {D : Machine S A Q O} {E : Machine Z A Q O}
    (f : Abstraction D E) {n : Nat} (policy : Policy A Q O V n) (s : S) :
    evaluate D policy s = evaluate E policy (f.map s) := by
  induction policy generalizing s with
  | stop value => rfl
  | act action next ih =>
    simp only [evaluate]
    rw [ih, f.step_commute]
  | ask query next ih =>
    simp only [evaluate]
    rw [f.read_commute]
    rw [ih]

end Resymbol.Interaction
