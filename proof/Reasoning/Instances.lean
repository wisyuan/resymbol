module

public import Reasoning.Core
public import Reasoning.Models
public import Reasoning.Revision
public import Reasoning.Stability

/-! Concrete candidates share the same controlled-machine interface.
Velocity memory and two-position memory give different, exactly equivalent
coordinates for the particular constant-velocity dynamics defined here. -/

@[expose] public section

namespace Resymbol.Instances

open Resymbol.Motion

inductive SymbolicEvent where
  | execute (action : Models.Symbolic.Action)
  | revise
  | restart

def symbolic : Machine Models.Symbolic.State SymbolicEvent Unit Models.Symbolic.Node where
  step s event := match event with
    | .execute action => Models.Symbolic.execute s action
    | .revise => Models.Symbolic.revise s
    | .restart => Models.Symbolic.restart s
  read s _ := s.position

def ranked {α : Type*} : Machine (List α) (α → Bool) Unit (Option α) where
  step ranking evidence := Revision.lexRev evidence ranking
  read ranking _ := ranking.head?

/-- A strict, nonempty ranking of every world, with validity kept in its type. -/
def validRanked {α : Type*} :
    Machine {ranking : List α // Revision.RankingInvariant ranking}
      (α → Bool) Unit (Option α) where
  step ranking evidence :=
    ⟨Revision.lexRev evidence ranking.val,
      Revision.lexRev_preserves_ranking evidence ranking.val ranking.property⟩
  read ranking _ := ranking.val.head?

def rankingAbstraction {α : Type*} :
    Abstraction (@validRanked α) ranked where
  map := Subtype.val
  step_commute _ _ := rfl
  read_commute _ _ := rfl

def initialValidRanking : {ranking : List Revision.World // Revision.RankingInvariant ranking} :=
  ⟨Revision.initial, Revision.initial_is_ranking⟩

theorem ranked_step_idempotent {α : Type*} (ranking : List α) (evidence : α → Bool) :
    ranked.step (ranked.step ranking evidence) evidence = ranked.step ranking evidence :=
  Revision.lexRev_idempotent evidence ranking

def affine (rate : ℝ) : Machine ℝ ℝ Unit ℝ where
  step x target := Stability.relax rate target x
  read x _ := x

/-- The event selects a target; the rate is a fixed model parameter. -/
theorem affine_update_distance (rate target x y : ℝ) (hr : 0 ≤ rate) :
    |(affine rate).step x target - (affine rate).step y target| = rate * |x - y| :=
  Stability.relax_distance rate target x y hr

/-- Distinct target events are generally noncommuting even for a contraction. -/
theorem affine_order_difference (rate first second x : ℝ) :
    (affine rate).step ((affine rate).step x first) second -
      (affine rate).step ((affine rate).step x second) first =
        (1 - rate) ^ 2 * (second - first) := by
  simp only [affine, Stability.relax]
  ring

theorem affine_repetition_difference (rate target x : ℝ) :
    (affine rate).step ((affine rate).step x target) target -
      (affine rate).step x target = rate * (rate - 1) * (x - target) := by
  simp only [affine, Stability.relax]
  ring

theorem contractive_events_noncommute :
    (affine (1 / 2)).step ((affine (1 / 2)).step 0 0) 1 ≠
      (affine (1 / 2)).step ((affine (1 / 2)).step 0 1) 0 := by
  norm_num [affine, Stability.relax]

def velocityMemory : Machine (ℤ × ℤ) Unit Unit ℤ where
  step s _ := Stability.memoryStep s
  read s _ := s.1

def delayMemory : Machine (ℤ × ℤ) Unit Unit ℤ where
  step s _ := (s.2, 2 * s.2 - s.1)
  read s _ := s.2

def toDelay (s : ℤ × ℤ) : ℤ × ℤ := (s.1 - s.2, s.1)

def toVelocity (s : ℤ × ℤ) : ℤ × ℤ := (s.2, s.2 - s.1)

theorem velocity_delay_inverse (s : ℤ × ℤ) : toVelocity (toDelay s) = s := by
  rcases s with ⟨x, v⟩
  simp [toVelocity, toDelay]

theorem delay_velocity_inverse (s : ℤ × ℤ) : toDelay (toVelocity s) = s := by
  rcases s with ⟨old, current⟩
  simp [toVelocity, toDelay]

def memoryAbstraction : Abstraction velocityMemory delayMemory where
  map := toDelay
  step_commute s a := by
    rcases s with ⟨x, v⟩
    apply Prod.ext <;> simp [toDelay, velocityMemory, delayMemory, Stability.memoryStep]
    ring
  read_commute _ _ := rfl

/-- The memory encoding is a bijection, not just a lossy projection. -/
theorem memory_encoding_bijective : Function.Bijective toDelay := by
  constructor
  · intro s t h
    have hh := congrArg toVelocity h
    simpa only [velocity_delay_inverse] using hh
  · intro t
    exact ⟨toVelocity t, delay_velocity_inverse t⟩

/-- Every finite future position response agrees between the two realizations. -/
theorem memory_responses_agree (s : ℤ × ℤ) (events : List Unit) :
    velocityMemory.read (velocityMemory.run s events) () =
      delayMemory.read (delayMemory.run (toDelay s) events) () :=
  memoryAbstraction.behavior_preserved s events ()

end Resymbol.Instances
