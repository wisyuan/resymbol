import Mathlib.Data.Finset.Disjoint
import Mathlib.Basic.Real.Basic
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.NormNum

namespace ReSymbol.B3

/-- A rule sees only its declared inputs. Frame preservation is enforced by applyOp. -/
structure LocalRewriteOp (E V : Type*) where
  reads : Finset E
  writes : Finset E
  action : ({i // i ∈ reads} → V) → E → V

variable {E V : Type*} [DecidableEq E]

def applyOp (op : LocalRewriteOp E V) (s : E → V) (i : E) : V :=
  if i ∈ op.writes then op.action (fun j => s j.1) i else s i

theorem b3_frame_zero_spillover (op : LocalRewriteOp E V) (s : E → V)
    {i : E} (hi : i ∉ op.writes) : applyOp op s i = s i := by
  simp [applyOp, hi]

theorem b3_disjoint_ops_commute (a b : LocalRewriteOp E V)
    (ww : Disjoint a.writes b.writes) (ar : Disjoint a.reads b.writes)
    (br : Disjoint b.reads a.writes) (s : E → V) :
    applyOp b (applyOp a s) = applyOp a (applyOp b s) := by
  have viewA : (fun j : {i // i ∈ a.reads} => applyOp b s j.1) = (fun j => s j.1) := by
    funext j
    exact b3_frame_zero_spillover b s (Finset.disjoint_left.mp ar j.2)
  have viewB : (fun j : {i // i ∈ b.reads} => applyOp a s j.1) = (fun j => s j.1) := by
    funext j
    exact b3_frame_zero_spillover a s (Finset.disjoint_left.mp br j.2)
  funext i
  by_cases ha : i ∈ a.writes
  · have hb := Finset.disjoint_left.mp ww ha
    rw [b3_frame_zero_spillover b _ hb]
    simp only [applyOp, ha, ite_true]
    exact congrArg (fun f => a.action f i) viewA.symm
  · by_cases hb : i ∈ b.writes
    · rw [b3_frame_zero_spillover a _ ha]
      simp only [applyOp, hb, ite_true]
      exact congrArg (fun f => b.action f i) viewB
    · simp only [applyOp, ha, hb, ite_false]

def writeValue (i : Fin 4) (v : Bool) : LocalRewriteOp (Fin 4) Bool :=
  ⟨∅, {i}, fun _ _ => v⟩

/-- A nonconstant rule reads the current bit and then flips it. -/
def flipBit (i : Fin 4) : LocalRewriteOp (Fin 4) Bool :=
  ⟨{i}, {i}, fun get _ => !(get ⟨i, Finset.mem_singleton_self _⟩)⟩

example (s : Fin 4 → Bool) : applyOp (flipBit 1) s 0 = s 0 :=
  b3_frame_zero_spillover _ _ (by decide)

example (s : Fin 4 → Bool) :
    applyOp (flipBit 1) (applyOp (flipBit 0) s) =
      applyOp (flipBit 0) (applyOp (flipBit 1) s) :=
  b3_disjoint_ops_commute _ _ (by decide) (by decide) (by decide) _

theorem b3_overlapping_ops_noncomm (s : Fin 4 → Bool) :
    applyOp (writeValue 0 false) (applyOp (writeValue 0 true) s) ≠
      applyOp (writeValue 0 true) (applyOp (writeValue 0 false) s) := by
  intro h
  have atZero := congrFun h 0
  simp [applyOp, writeValue] at atZero

/-- Nearest of the two standard orthogonal unit vectors; ties go to (1,0).
Comparing the squared Euclidean distances cancels the common squared norm. -/
noncomputable def decode (x y : ℝ) : Bool := decide (x < y)

theorem decode_nearest (x y : ℝ) :
    decode x y = true ↔ x ^ 2 + (y - 1) ^ 2 < (x - 1) ^ 2 + y ^ 2 := by
  simp only [decode, decide_eq_true_eq]
  constructor <;> intro h <;> linarith

/-- Half the code distance √2 has squared radius 1/2. Both code cells
are stable inside this open ball. Arbitrarily small crossings of the
midpoint along the code segment induce distinct decoded states. -/
theorem b3_attractor_threshold_step :
    (∀ u v : ℝ, u^2 + v^2 < 1/2 →
      decode (1 + u) v = false ∧ decode u (1 + v) = true) ∧
    (∀ t : ℝ, 0 < t →
      decode (1/2+t) (1/2-t) = false ∧ decode (1/2-t) (1/2+t) = true) := by
  constructor
  · intro u v h
    have ha : ¬ 1 + u < v := by
      intro bad
      nlinarith [sq_nonneg (u + v), sq_nonneg (v - u - 1)]
    have hb : u < 1 + v := by
      by_contra! bad
      nlinarith [sq_nonneg (u + v), sq_nonneg (u - v - 1)]
    exact ⟨decide_eq_false ha, decide_eq_true hb⟩
  · intro t ht
    have ha : ¬ (1/2:ℝ) + t < 1/2 - t := by linarith
    have hb : (1/2:ℝ) - t < 1/2 + t := by linarith
    exact ⟨decide_eq_false ha, decide_eq_true hb⟩

example : (1/4 : ℝ)^2 + (1/4 : ℝ)^2 < 1/2 ∧ (0:ℝ) < 1/100 := by norm_num

end ReSymbol.B3

#print axioms ReSymbol.B3.b3_frame_zero_spillover
#print axioms ReSymbol.B3.b3_disjoint_ops_commute
#print axioms ReSymbol.B3.b3_overlapping_ops_noncomm
#print axioms ReSymbol.B3.decode_nearest
#print axioms ReSymbol.B3.b3_attractor_threshold_step
