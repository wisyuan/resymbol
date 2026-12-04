import ReSymbol.Basic
import Mathlib.Algebra.Group.Basic
import Mathlib.Tactic.Abel
import Mathlib.Tactic.NormNum

namespace ReSymbol

/-- Independent transitions advance corresponding factors. At every boundary,
visible positions read the second factor and blank positions ignore it. -/
theorem factorized_product_semiconj {A B X Y U V P : Type*}
    (r : A → X) (s : B → Y) (f : A → U → A) (g : B → V → B)
    (F : X → U → X) (G : Y → V → Y)
    (hf : ∀ a u, r (f a u) = F (r a) u) (hg : ∀ b v, s (g b v) = G (s b) v)
    (visible : P → Bool) (gate : P → Y → Option Y)
    (hgate : ∀ p y, gate p y = if visible p then some y else none)
    (actions : List (U × V)) (initial : A × B) (p : P) :
    let concrete := actions.foldl (fun (z : A × B) uv => (f z.1 uv.1, g z.2 uv.2)) initial
    let abstract := actions.foldl (fun (z : X × Y) uv => (F z.1 uv.1, G z.2 uv.2))
      (r initial.1, s initial.2)
    (r concrete.1, gate p (s concrete.2)) =
      (abstract.1, if visible p then some abstract.2 else none) := by
  have h := semiconj_foldl (fun (z : A × B) => (r z.1, s z.2))
    (fun z (uv : U × V) => (f z.1 uv.1, g z.2 uv.2))
    (fun z uv => (F z.1 uv.1, G z.2 uv.2))
    (by intro z uv; simp [hf, hg]) actions initial
  dsimp only
  rw [hgate]
  exact congrArg (fun (z : X × Y) => (z.1, if visible p then some z.2 else none)) h

/-- The translation channel shares its scalar sensor with a binary offset.
Write the translation from -d to +d at fixed bit 0; the threshold decoder
responds on the non-target bit channel. The two latent states also alias. -/
def sharedSensor (a : ℝ) (b : Bool) : ℝ := a + if b then 1 else 0
def thresholdBit (x : ℝ) : Prop := 0 ≤ x

theorem unfactored_aliasing_obstruction (d : ℝ) (hd : 0 < d) :
    sharedSensor 0 true = sharedSensor 1 false ∧
    ¬ thresholdBit (sharedSensor (-d) false) ∧ thresholdBit (sharedSensor d false) := by
  simp [sharedSensor, thresholdBit, hd, hd.le]

/-- Exact contrasts concern the four measured values in an additive group. -/
theorem factorial_2x2_recovery {Y : Type*} [AddCommGroup Y] (y00 y01 y10 y11 : Y)
    (h : y11 - y10 - y01 + y00 = 0) :
    y11 - y01 = y10 - y00 ∧ y11 - y10 = y01 - y00 := by
  constructor
  · apply sub_eq_zero.mp
    calc _ = y11 - y10 - y01 + y00 := by abel
         _ = 0 := h
  · apply sub_eq_zero.mp
    calc _ = y11 - y10 - y01 + y00 := by abel
         _ = 0 := h

example : ∀ a b : ℤ, (a + b) - a - b + 0 = 0 := by intros; abel
example (acts : List (Nat × Nat)) (init : Nat × Nat) (p : Bool) :
    let z := acts.foldl (fun (x : Nat × Nat) uv => (x.1 + uv.1, x.2 + uv.2)) init
    (z.1, if p then some z.2 else none) = (z.1, if p then some z.2 else none) :=
  factorized_product_semiconj id id (· + ·) (· + ·) (· + ·) (· + ·)
    (fun _ _ => rfl) (fun _ _ => rfl) id (fun showBit y => if showBit then some y else none)
    (fun _ _ => rfl) acts init p
example : (1*1 - 1*0 - 0*1 + 0*0 : ℤ) = 1 := by decide
example : sharedSensor 0 true = sharedSensor 1 false := (unfactored_aliasing_obstruction 1 (by norm_num)).1

end ReSymbol

#print axioms ReSymbol.factorized_product_semiconj
#print axioms ReSymbol.unfactored_aliasing_obstruction
#print axioms ReSymbol.factorial_2x2_recovery
