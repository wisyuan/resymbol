module

public import Reasoning.Models

/-!
# Equal one-time marginals do not determine a stochastic trajectory

A fair Boolean seed is sampled once and retained for two outputs. Both systems
first reveal the seed. For an action fixed before seeing that output, their
second-output marginals agree, but the joint output laws differ. A policy that
chooses the action from the observed first output exposes the difference.

This is a finite boundary counterexample, not a general stochastic model. It
does not claim that equality of complete joint open-loop laws is insufficient.
-/

@[expose] public section

namespace Resymbol.RandomWitness

open Resymbol.Models.Evidence

/-- Push forward one fair Boolean seed through a deterministic function.
Repeated evaluations of `f` use that same initial seed, not fresh randomness. -/
def law {Y : Type*} [DecidableEq Y] (f : Bool → Y) (y : Y) : ℚ :=
  (if f false = y then 1 / 2 else 0) +
    (if f true = y then 1 / 2 else 0)

theorem law_nonnegative {Y : Type*} [DecidableEq Y] (f : Bool → Y) (y : Y) :
    0 ≤ law f y := by
  unfold law
  split_ifs <;> norm_num

/-- This elementary push-forward is a normalized finite probability law,
including Boolean outputs and pairs of Boolean outputs. -/
theorem law_is_probability {Y : Type*} [Fintype Y] [DecidableEq Y]
    (f : Bool → Y) : IsProbability (law f) := by
  constructor
  · exact law_nonnegative f
  · norm_num [mass, law, Finset.sum_add_distrib]

/-- First output of both processes. -/
def first (seed : Bool) : Bool := seed

/-- The action may be fixed in advance or chosen after observing `first`. -/
def secondP (seed action : Bool) : Bool := Bool.xor seed action

def secondQ (seed action : Bool) : Bool := Bool.xor (!seed) action

/-- The complete two-output trajectories under a fixed action. -/
def traceP (action seed : Bool) : Bool × Bool := (first seed, secondP seed action)

def traceQ (action seed : Bool) : Bool × Bool := (first seed, secondQ seed action)

theorem first_is_fair (y : Bool) : law first y = 1 / 2 := by
  cases y <;> norm_num [law, first]

theorem secondP_is_fair (action y : Bool) :
    law (fun seed => secondP seed action) y = 1 / 2 := by
  cases action <;> cases y <;> norm_num [law, secondP]

theorem secondQ_is_fair (action y : Bool) :
    law (fun seed => secondQ seed action) y = 1 / 2 := by
  cases action <;> cases y <;> norm_num [law, secondQ]

/-- For every action fixed before seeing the seed, both one-time output
marginals are identical. This compares marginals, not complete trajectories. -/
theorem fixed_action_marginals_agree (action : Bool) :
    law (fun seed => (traceP action seed).1) =
      law (fun seed => (traceQ action seed).1) ∧
    law (fun seed => (traceP action seed).2) =
      law (fun seed => (traceQ action seed).2) := by
  constructor
  · rfl
  · funext y
    change law (fun seed => secondP seed action) y =
      law (fun seed => secondQ seed action) y
    rw [secondP_is_fair, secondQ_is_fair]

/-- A joint event distinguishes the systems even before any adaptive policy
is introduced: the first output and second output have different dependence. -/
theorem joint_event_probability (action : Bool) :
    law (traceP action) (false, action) = 1 / 2 ∧
    law (traceQ action) (false, action) = 0 := by
  cases action <;> norm_num [law, traceP, traceQ, first, secondP, secondQ]

theorem joint_trajectory_laws_differ (action : Bool) :
    law (traceP action) ≠ law (traceQ action) := by
  intro h
  have hevent := congrFun h (false, action)
  rw [(joint_event_probability action).1, (joint_event_probability action).2] at hevent
  norm_num at hevent

/-- This policy is a function of the visible first output, so it does not
require access to a hidden seed or any future observation. -/
def visiblePolicy (observedFirst : Bool) : Bool := observedFirst

def controlledP (seed : Bool) : Bool := secondP seed (visiblePolicy (first seed))

def controlledQ (seed : Bool) : Bool := secondQ seed (visiblePolicy (first seed))

theorem visible_policy_separates (seed : Bool) :
    controlledP seed = false ∧ controlledQ seed = true := by
  cases seed <;> exact ⟨rfl, rfl⟩

theorem controlled_terminal_laws :
    law controlledP false = 1 ∧ law controlledQ false = 0 ∧
    law controlledP true = 0 ∧ law controlledQ true = 1 := by
  norm_num [law, controlledP, controlledQ, secondP, secondQ, visiblePolicy, first]

theorem controlled_terminal_laws_differ : law controlledP ≠ law controlledQ := by
  intro h
  have hevent := congrFun h false
  rw [controlled_terminal_laws.1, controlled_terminal_laws.2.1] at hevent
  norm_num at hevent

end Resymbol.RandomWitness
