module

public import Reasoning.Core
public import Mathlib.Data.Nat.Basic

/-!
# A finite observation window does not determine every future response

The countdown machine has one operation and one query. For every finite horizon
N, two states agree on every operation word of length at most N, but disagree at
length N + 1. This is an exact counterexample, not a claim about statistical
estimation or a general identifiability theorem.
-/

@[expose] public section

namespace Resymbol.FiniteTesting

def countdown : Motion.Machine ℕ Unit Unit Bool where
  step n _ := n - 1
  read n _ := n == 0

/-- Each operation removes one unit, stopping at zero. -/
theorem run_word (n : ℕ) (as : List Unit) :
    countdown.run n as = n - as.length := by
  induction as generalizing n with
  | nil => rfl
  | cons a as ih =>
    change countdown.run (n - 1) as = n - (as.length + 1)
    rw [ih]
    omega

theorem run_replicate (n k : ℕ) :
    countdown.run n (List.replicate k ()) = n - k := by
  rw [run_word, List.length_replicate]

theorem read_before_zero (n k : ℕ) (hk : k < n) :
    countdown.read (countdown.run n (List.replicate k ())) () = false := by
  rw [run_replicate]
  have hn : n - k ≠ 0 := by omega
  simp [countdown, hn]

/-- The two states agree at every tested depth from zero through N. -/
theorem bounded_depth_agreement (N k : ℕ) (hk : k ≤ N) :
    countdown.read (countdown.run (N + 1) (List.replicate k ())) () =
      countdown.read (countdown.run (N + 2) (List.replicate k ())) () := by
  rw [read_before_zero (N + 1) k (by omega),
    read_before_zero (N + 2) k (by omega)]

/-- Agreement holds for every word of bounded length, not only a selected list
of tests; there is only one operation in this machine. -/
theorem bounded_word_agreement (N : ℕ) (as : List Unit) (hlen : as.length ≤ N)
    (q : Unit) :
    countdown.read (countdown.run (N + 1) as) q =
      countdown.read (countdown.run (N + 2) as) q := by
  rw [run_word, run_word]
  have h₁ : N + 1 - as.length ≠ 0 := by omega
  have h₂ : N + 2 - as.length ≠ 0 := by omega
  simp [countdown, h₁, h₂]

/-- One additional operation separates the states. -/
theorem separating_next_step (N : ℕ) :
    countdown.read (countdown.run (N + 1) (List.replicate (N + 1) ())) () = true ∧
      countdown.read (countdown.run (N + 2) (List.replicate (N + 1) ())) () = false := by
  rw [run_replicate, run_replicate]
  have h₂ : N + 2 - (N + 1) = 1 := by omega
  simp [countdown, h₂]

theorem not_future_equivalent (N : ℕ) :
    ¬ Motion.FutureEq countdown (N + 1) (N + 2) := by
  intro heq
  have bad := heq (List.replicate (N + 1) ()) ()
  rw [(separating_next_step N).1, (separating_next_step N).2] at bad
  cases bad

/-- No finite test horizon makes bounded response agreement entail full future
equivalence, even for this fixed deterministic machine and its sole operation. -/
theorem finite_agreement_does_not_imply_future_equivalence (N : ℕ) :
    (∀ (as : List Unit), as.length ≤ N → ∀ q,
      countdown.read (countdown.run (N + 1) as) q =
        countdown.read (countdown.run (N + 2) as) q) ∧
    ¬ Motion.FutureEq countdown (N + 1) (N + 2) := by
  exact ⟨bounded_word_agreement N, not_future_equivalent N⟩

end Resymbol.FiniteTesting
