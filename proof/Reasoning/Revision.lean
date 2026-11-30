module

public import Mathlib.Data.List.Basic

/-!
# Stable lexicographic revision and a delayed order effect

A list orders worlds from most to least plausible. Revision moves all worlds
satisfying the evidence to the front, preserving their prior relative order and
the relative order of the remaining worlds. The finite example uses a strict
total ranking. The general algebraic laws do not require distinct list entries.
-/

@[expose] public section

namespace Resymbol.Revision

universe u

/-- Lexicographic revision by Boolean evidence, implemented by stable filtering. -/
def lexRev {α : Type u} (evidence : α → Bool) (ranking : List α) : List α :=
  ranking.filter evidence ++ ranking.filter (fun w => !evidence w)

/-- Revision preserves the prior ordering within the evidence-satisfying block. -/
theorem lexRev_filter_positive {α : Type u} (evidence : α → Bool) (ranking : List α) :
    (lexRev evidence ranking).filter evidence = ranking.filter evidence := by
  simp [lexRev]

/-- Revision also preserves the ordering within the evidence-falsifying block. -/
theorem lexRev_filter_negative {α : Type u} (evidence : α → Bool) (ranking : List α) :
    (lexRev evidence ranking).filter (fun w => !evidence w) =
      ranking.filter (fun w => !evidence w) := by
  simp [lexRev]

/-- Repeating the same evidence has no further effect on the entire ranking. -/
theorem lexRev_idempotent {α : Type u} (evidence : α → Bool) (ranking : List α) :
    lexRev evidence (lexRev evidence ranking) = lexRev evidence ranking := by
  simp [lexRev]

/-- This revision reorders possible worlds; it does not delete them. -/
theorem mem_lexRev {α : Type u} (evidence : α → Bool) (ranking : List α) (w : α) :
    w ∈ lexRev evidence ranking ↔ w ∈ ranking := by
  cases h : evidence w <;> simp [lexRev, List.mem_filter, h]

/-- Revision is a permutation, so it preserves multiplicity as well as membership. -/
theorem lexRev_perm {α : Type u} (evidence : α → Bool) (ranking : List α) :
    (lexRev evidence ranking).Perm ranking :=
  List.filter_append_perm evidence ranking

theorem lexRev_length {α : Type u} (evidence : α → Bool) (ranking : List α) :
    (lexRev evidence ranking).length = ranking.length :=
  (lexRev_perm evidence ranking).length_eq

theorem lexRev_nodup_iff {α : Type u} (evidence : α → Bool) (ranking : List α) :
    (lexRev evidence ranking).Nodup ↔ ranking.Nodup :=
  (lexRev_perm evidence ranking).nodup_iff

theorem lexRev_ne_nil {α : Type u} (evidence : α → Bool) (ranking : List α)
    (h : ranking ≠ []) : lexRev evidence ranking ≠ [] := by
  intro hempty
  have hlength := lexRev_length evidence ranking
  rw [hempty, List.length_nil] at hlength
  exact h (List.eq_nil_of_length_eq_zero hlength.symm)

/-- A finite strict ranking of a nonempty world universe: every world occurs
exactly once. List order supplies the strict order, with the best world first. -/
structure RankingInvariant {α : Type u} (ranking : List α) : Prop where
  nodup : ranking.Nodup
  nonempty : ranking ≠ []
  complete : ∀ world : α, world ∈ ranking

/-- The valid finite-ranking state space is closed under every evidence revision. -/
theorem lexRev_preserves_ranking {α : Type u} (evidence : α → Bool)
    (ranking : List α) (h : RankingInvariant ranking) :
    RankingInvariant (lexRev evidence ranking) where
  nodup := (lexRev_nodup_iff evidence ranking).mpr h.nodup
  nonempty := lexRev_ne_nil evidence ranking h.nonempty
  complete world := (mem_lexRev evidence ranking world).mpr (h.complete world)

inductive World where
  | a
  | b
  | c
  deriving DecidableEq, Repr

def initial : List World := [.a, .b, .c]

theorem initial_is_ranking : RankingInvariant initial where
  nodup := by decide
  nonempty := by decide
  complete world := by cases world <;> simp [initial]

def evidenceA : World → Bool
  | .a | .b => true
  | .c => false

def evidenceB : World → Bool
  | .b | .c => true
  | .a => false

def evidenceC : World → Bool
  | .a | .c => true
  | .b => false

def afterAB : List World := lexRev evidenceB (lexRev evidenceA initial)

def afterBA : List World := lexRev evidenceA (lexRev evidenceB initial)

theorem afterAB_is_ranking : RankingInvariant afterAB :=
  lexRev_preserves_ranking evidenceB _
    (lexRev_preserves_ranking evidenceA _ initial_is_ranking)

theorem afterBA_is_ranking : RankingInvariant afterBA :=
  lexRev_preserves_ranking evidenceA _
    (lexRev_preserves_ranking evidenceB _ initial_is_ranking)

/-- The first history yields `b < c < a`. -/
theorem afterAB_ranking : afterAB = [.b, .c, .a] := rfl

/-- Reversing the same two revisions yields `b < a < c`. -/
theorem afterBA_ranking : afterBA = [.b, .a, .c] := rfl

theorem same_current_best : afterAB.head? = afterBA.head? := rfl

theorem current_best_is_b : afterAB.head? = some .b := rfl

/-- The hidden ranking difference is exposed by a later common revision. -/
theorem afterABC_ranking : lexRev evidenceC afterAB = [.c, .a, .b] := rfl

theorem afterBAC_ranking : lexRev evidenceC afterBA = [.a, .c, .b] := rfl

/-- An equal current answer can hide order-dependent dispositions to later evidence. -/
theorem delayed_order_effect :
    afterAB.head? = afterBA.head? ∧
      (lexRev evidenceC afterAB).head? ≠ (lexRev evidenceC afterBA).head? := by
  constructor
  · exact same_current_best
  · decide

theorem lexRev_not_commutative :
    lexRev evidenceB (lexRev evidenceA initial) ≠
      lexRev evidenceA (lexRev evidenceB initial) := by
  decide

/-- Even for the fixed later evidence `C`, the current best world alone cannot
support a closed deterministic update matching every ranking. -/
theorem no_best_only_revision_rule :
    ¬ ∃ update : Option World → Option World,
      ∀ ranking : List World,
        (lexRev evidenceC ranking).head? = update ranking.head? := by
  intro ⟨update, hupdate⟩
  apply delayed_order_effect.2
  calc
    (lexRev evidenceC afterAB).head? = update afterAB.head? := hupdate afterAB
    _ = update afterBA.head? := congrArg update same_current_best
    _ = (lexRev evidenceC afterBA).head? := (hupdate afterBA).symm

end Resymbol.Revision
