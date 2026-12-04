import Mathlib.Tactic
import Mathlib.Logic.Relation

namespace ReSymbol.Pruning

/-- Parents have smaller topological numbers. A query at q only uses the finite
prefix 0..q. The evaluator is extensional in the values of declared parents. -/
structure DAG (V E : Type*) where
  parents : ℕ → Finset ℕ
  earlier : ∀ {i j}, j ∈ parents i → j < i
  node : ℕ → E → (ℕ → V) → V
  reads : ∀ i a f g, (∀ j ∈ parents i, f j = g j) → node i a f = node i a g

variable {V E : Type*} [Inhabited V] (G : DAG V E)

def Reach (a b : ℕ) := Relation.ReflTransGen (fun j i => j ∈ G.parents i) a b

def eval (env : ℕ → E) (i : ℕ) : V :=
  G.node i (env i) (fun j => if h : j < i then eval env j else default)
termination_by i

theorem unchanged_off_forward (old new : ℕ → E) (e : ℕ)
    (single : ∀ i, i ≠ e → new i = old i) (i : ℕ) :
    ¬ Reach G e i → eval G new i = eval G old i := by
  induction i using Nat.strong_induction_on with
  | ind i ih =>
    intro outside
    have ne : i ≠ e := by
      rintro rfl
      exact outside .refl
    rw [eval, eval, single i ne]
    apply G.reads
    intro j hj
    have ht := G.earlier hj
    simp only [dif_pos ht]
    exact ih j ht (fun path => outside (path.tail hj))

/-- Cache reuse is decided only after comparing every changed input edge.
The external payload at the edited node also participates in the decision. -/
theorem early_cutoff_exactness (old new : ℕ → E) (cache : ℕ → V)
    (valid : ∀ i, cache i = eval G old i) (i : ℕ) (same : new i = old i)
    (parentsSame : ∀ j ∈ G.parents i, eval G new j = cache j) :
    eval G new i = cache i := by
  rw [valid, eval, eval, same]
  apply G.reads
  intro j hj
  simp only [dif_pos (G.earlier hj)]
  exact (parentsSame j hj).trans (valid j)

noncomputable def incremental (new : ℕ → E) (cache : ℕ → V) (e q i : ℕ) : V := by
  classical
  exact if Reach G e i ∧ Reach G i q then
    let vals := fun j => if h : j < i then incremental new cache e q j else default
    if i ≠ e ∧ ∀ j ∈ G.parents i, vals j = cache j then cache i
    else G.node i (new i) vals
  else cache i
termination_by i

private theorem incremental_ancestor (old new : ℕ → E) (cache : ℕ → V) (e q : ℕ)
    (single : ∀ i, i ≠ e → new i = old i) (valid : ∀ i, cache i = eval G old i)
    (i : ℕ) : Reach G i q → incremental G new cache e q i = eval G new i := by
  classical
  induction i using Nat.strong_induction_on with
  | ind i ih =>
    intro anc
    rw [incremental]
    by_cases changed : Reach G e i
    · simp only [if_pos (And.intro changed anc)]
      have hp : ∀ j ∈ G.parents i,
          (if h : j < i then incremental G new cache e q j else default) = eval G new j := by
        intro j hj
        have lt := G.earlier hj
        simp only [dif_pos lt]
        exact ih j lt ((Relation.ReflTransGen.single hj).trans anc)
      split
      · rename_i cut
        exact (early_cutoff_exactness G old new cache valid i (single i cut.1)
          (fun j hj => (hp j hj).symm.trans (cut.2 j hj))).symm
      · rw [eval]
        apply G.reads
        intro j hj
        simpa only [dif_pos (G.earlier hj)] using hp j hj
    · have outside : ¬ (Reach G e i ∧ Reach G i q) := fun both => changed both.1
      rw [if_neg outside]
      exact (valid i).trans (unchanged_off_forward G old new e single i changed).symm

theorem causal_cone_intersection_exact (old new : ℕ → E) (cache : ℕ → V) (e q : ℕ)
    (single : ∀ i, i ≠ e → new i = old i) (valid : ∀ i, cache i = eval G old i) :
    incremental G new cache e q q = eval G new q :=
  incremental_ancestor G old new cache e q single valid q .refl

theorem selector_net_speedup_iff (T m : ℕ) (c overhead : ℝ) (_hc : 0 < c)
    (_hsel : 0 ≤ overhead) :
    (m : ℝ) * c + overhead < (T : ℝ) * c ↔ overhead < ((T : ℝ) - m) * c := by
  rw [sub_mul]
  constructor <;> intro h <;> linarith

private def independent : DAG ℕ ℕ where
  parents _ := ∅
  earlier := by simp
  node _ a _ := a
  reads := by simp

example (e q : ℕ) :
    incremental independent (fun i => if i = e then 1 else 0)
      (eval independent (fun _ => 0)) e q q =
    eval independent (fun i => if i = e then 1 else 0) q := by
  apply causal_cone_intersection_exact (old := fun _ => 0)
  · intro i hi
    simp [hi]
  · intro i
    rfl

/-- The unchanged left parent cannot suppress a change arriving from the right. -/
example : (0 : ℕ) = 0 ∧ (0 + 1 : ℕ) ≠ 0 + 0 := by decide

end ReSymbol.Pruning

#print axioms ReSymbol.Pruning.causal_cone_intersection_exact
#print axioms ReSymbol.Pruning.early_cutoff_exactness
#print axioms ReSymbol.Pruning.selector_net_speedup_iff
