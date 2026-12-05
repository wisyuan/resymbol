import ReSymbol.Branches.B1ContinuousFlow
import Mathlib.Data.ZMod.Basic
import Mathlib.Data.Fintype.Card

namespace ReSymbol.Phase3

open Finset

/-! Finite observations and equal-prior tests. The hypotheses on total mass are
explicit. A Boolean classifier returning true selects the second hypothesis. -/

theorem collision_error {W V Y : Type*} [PseudoMetricSpace Y]
    (view : W → V) (target : W → Y) (predict : V → Y) {a b : W}
    (same : view a = view b) :
    dist (target a) (target b) / 2 ≤
      max (dist (target a) (predict (view a))) (dist (target b) (predict (view b))) := by
  rw [same]
  have t := dist_triangle (target a) (predict (view b)) (target b)
  rw [dist_comm (predict (view b)) (target b)] at t
  have h₁ := le_max_left (dist (target a) (predict (view b))) (dist (target b) (predict (view b)))
  have h₂ := le_max_right (dist (target a) (predict (view b))) (dist (target b) (predict (view b)))
  linarith

theorem proper_subview_no_decoder {W V Z Y : Type*}
    (large : W → V) (forget : V → Z) (target : W → Y)
    (a b : W) (collision : large a = large b) (different : target a ≠ target b) :
    ¬ ∃ decode : Z → Y, ∀ w, decode (forget (large w)) = target w := by
  rintro ⟨decode, h⟩
  exact different ((h a).symm.trans ((congrArg (decode ∘ forget) collision).trans (h b)))

noncomputable def errorMass {V : Type*} [Fintype V] (p q : V → ℝ) (choose : V → Bool) : ℝ :=
  (∑ v, if choose v then p v else q v) / 2

theorem equal_prior_optimal_error {V : Type*} [Fintype V] (p q : V → ℝ)
    (hp : ∑ v, p v = 1) (hq : ∑ v, q v = 1) :
    IsLeast (Set.range (errorMass p q))
      ((1 - (∑ v, |p v - q v|) / 2) / 2) := by
  classical
  have localMass (x y : ℝ) : 2 * min x y = x + y - |x-y| := by
    rcases le_total x y with h | h
    · rw [min_eq_left h, abs_of_nonpos (sub_nonpos.mpr h)]; ring
    · rw [min_eq_right h, abs_of_nonneg (sub_nonneg.mpr h)]; ring
  have identity : (∑ v, min (p v) (q v)) / 2 =
      (1 - (∑ v, |p v - q v|) / 2) / 2 := by
    have h := Finset.sum_congr (s₁ := (Finset.univ : Finset V)) rfl
      (fun v _ => localMass (p v) (q v))
    rw [← Finset.mul_sum, Finset.sum_sub_distrib, Finset.sum_add_distrib, hp, hq] at h
    linarith
  rw [← identity]
  constructor
  · refine ⟨fun v => decide (p v ≤ q v), ?_⟩
    unfold errorMass
    congr 1
    apply Finset.sum_congr rfl
    intro v hv
    by_cases h : p v ≤ q v
    · simp [h]
    · simp [h, le_of_not_ge h]
  · rintro _ ⟨test, rfl⟩
    unfold errorMass
    apply div_le_div_of_nonneg_right _ (by norm_num)
    apply Finset.sum_le_sum
    intro v _
    cases test v <;> simp

/-! At each event the valid binary share tables form the fiber of the parity
map. Translating only an omitted column gives a bijection of entire transcripts
for arbitrary secret words, preserving every statistic of the retained blocks. -/

abbrev Shares (T M : ℕ) := Fin T → Fin M → ZMod 2

def parity {T M : ℕ} (x : Shares T M) (t : Fin T) : ZMod 2 := ∑ j, x t j

def erase {T M : ℕ} (i : Fin M) (x : Shares T M) : Shares T M :=
  fun t j => if j = i then 0 else x t j

def shift {T M : ℕ} (i : Fin M) (δ : Fin T → ZMod 2) (x : Shares T M) : Shares T M :=
  fun t j => x t j + if j = i then δ t else 0

private theorem erase_shift {T M : ℕ} (i : Fin M) (d) (x : Shares T M) :
    erase i (shift i d x) = erase i x := by
  funext t j
  by_cases h : j = i <;> simp [erase, shift, h]

private theorem parity_shift {T M : ℕ} (i : Fin M) (d) (x : Shares T M) (t) :
    parity (shift i d x) t = parity x t + d t := by
  simp [parity, shift, Finset.sum_add_distrib]

private theorem shift_cancel {T M : ℕ} (i : Fin M) (s r : Fin T → ZMod 2)
    (x : Shares T M) : shift i (s-r) (shift i (r-s) x) = x := by
  funext t j
  by_cases h : j = i <;> simp [shift, h]
  abel

def compatible {T M : ℕ} (s : Fin T → ZMod 2) (x : Shares T M) : Prop := parity x = s

def shareFiberEquiv {T M : ℕ} (i : Fin M) (a b : Fin T → ZMod 2)
    (event : Shares T M → Prop) :
    {x : Shares T M // compatible a x ∧ event (erase i x)} ≃
      {x : Shares T M // compatible b x ∧ event (erase i x)} where
  toFun x := ⟨shift i (b-a) x.val, by
    constructor
    · funext t
      rw [parity_shift, congrFun x.property.1 t]
      simp
    · rw [erase_shift]; exact x.property.2⟩
  invFun x := ⟨shift i (a-b) x.val, by
    constructor
    · funext t
      rw [parity_shift, congrFun x.property.1 t]
      simp
    · rw [erase_shift]; exact x.property.2⟩
  left_inv x := Subtype.ext (shift_cancel i a b x.val)
  right_inv x := Subtype.ext (shift_cancel i b a x.val)

/-- Cardinalities of every erased event agree. Taking the event True gives
equal normalization factors under uniform independent encodings at each time. -/
theorem xor_erased_transcript_counts {T M : ℕ} (missing : Fin M)
    (a b : Fin T → ZMod 2) (event : Shares T M → Prop) :
    Nat.card {x : Shares T M // compatible a x ∧ event (erase missing x)} =
    Nat.card {x : Shares T M // compatible b x ∧ event (erase missing x)} :=
  Nat.card_congr (shareFiberEquiv missing a b event)

theorem xor_full_recovers {T M : ℕ} (s : Fin T → ZMod 2) (x : Shares T M)
    (h : compatible s x) : ∀ t, (∑ j, x t j) = s t := congrFun h

theorem xor_all_words_realizable {T M : ℕ} (i : Fin M) (s : Fin T → ZMod 2) :
    ∃ x : Shares T M, compatible s x := by
  refine ⟨shift i s 0, ?_⟩
  funext t
  rw [parity_shift]; simp [parity]

/-- Every deterministic readout of any further coarsening of a maximal proper
view fails somewhere, even on a single selected event with two valid records. -/
theorem xor_proper_view_fails {T M : ℕ} {V : Type*} (i : Fin M) (t : Fin T)
    (coarsen : Shares T M → V) :
    ¬ ∃ f : V → ZMod 2, ∀ x : Shares T M, f (coarsen (erase i x)) = parity x t := by
  let a : Shares T M := 0
  let b := shift i (fun _ => 1) a
  apply proper_subview_no_decoder (erase i) coarsen (fun x => parity x t) a b
  · exact (erase_shift i _ a).symm
  · rw [show parity b t = parity a t + 1 from parity_shift i _ a t]
    simp

/-! Observable invariants on the registered branch domains. -/

theorem affine_word_response {E U : Type*} [AddCommGroup E] [Module ℝ E]
    (A : U → E →ₗ[ℝ] E) (offset : U → E) (word : List U) (x v : E) :
    word.foldl (fun y u => A u y + offset u) (x+v) =
      word.foldl (fun y u => A u y + offset u) x + word.foldl (fun d u => A u d) v := by
  induction word generalizing x v with
  | nil => rfl
  | cons u rest ih =>
    simp only [List.foldl_cons, map_add]
    rw [show A u x + A u v + offset u = (A u x + offset u) + A u v by abel]
    exact ih _ _

theorem field_rank_obstruction {n d : ℕ} {Y : Type*} (small : d < n)
    (encode : (Fin n → ℝ) →ₗ[ℝ] (Fin d → ℝ)) (readout : (Fin d → ℝ) → Y)
    (field : (Fin n → ℝ) → Y) (independent : Function.Injective field) :
    ¬ ∀ v, readout (encode v) = field v := by
  intro h
  apply ReSymbol.ContinuousFlowSystem.b1_fixed_dim_capacity_obstruction small
  refine ⟨encode, fun a b hab => independent ?_⟩
  exact (h a).symm.trans ((congrArg readout hab).trans (h b))

theorem response_rank_with_noise {E Y : Type*} [NormedAddCommGroup E] [NormedAddCommGroup Y]
    [NormedSpace ℝ E] [NormedSpace ℝ Y] (sample candidate : E →L[ℝ] Y) (v : E)
    (invisible : candidate v = 0) (unit : ‖v‖ ≤ 1) :
    ‖sample v‖ ≤ ‖sample - candidate‖ := by
  have h := (sample - candidate).le_opNorm v
  simp only [sub_apply, invisible, sub_zero] at h
  exact h.trans ((mul_le_mul_of_nonneg_left unit (norm_nonneg _)).trans_eq (mul_one _))

/-- A gain floor on an (d+1)-dimensional probed subspace rules out every
linear encoding through d coordinates within an operator-norm error budget. -/
theorem robust_field_bottleneck {d : ℕ} {E Y : Type*}
    [NormedAddCommGroup E] [NormedSpace ℝ E] [FiniteDimensional ℝ E]
    [NormedAddCommGroup Y] [NormedSpace ℝ Y] (small : d < Module.finrank ℝ E)
    (sample : E →L[ℝ] Y)
    (encode : E →L[ℝ] (Fin d → ℝ)) (decode : (Fin d → ℝ) →L[ℝ] Y)
    (floor ε : ℝ) (gain : ∀ v, floor * ‖v‖ ≤ ‖sample v‖)
    (gap : ε < floor) : ε < ‖sample - decode.comp encode‖ := by
  by_contra! smallError
  apply (not_le_of_gt small)
  rw [← Module.finrank_fin_fun ℝ (n := d)]
  apply LinearMap.finrank_le_finrank_of_injective (f := encode.toLinearMap)
  apply (LinearMap.ker_eq_bot.mp ?_)
  apply LinearMap.ker_eq_bot'.mpr
  intro v vanishes
  change encode v = 0 at vanishes
  by_contra nz
  have h := (sample - decode.comp encode).le_opNorm v
  simp only [sub_apply, ContinuousLinearMap.comp_apply, vanishes, map_zero, sub_zero] at h
  have lower := gain v
  have upper := mul_le_mul_of_nonneg_right smallError (norm_nonneg v)
  exact (not_lt_of_ge (lower.trans (h.trans upper))) (mul_lt_mul_of_pos_right gap (norm_pos_iff.mpr nz))

theorem noisy_four_corner (a b c d x y z w σ : ℝ) (affine : a-b-c+d=0)
    (ha : |x-a| ≤ σ) (hb : |y-b| ≤ σ) (hc : |z-c| ≤ σ) (hd : |w-d| ≤ σ) :
    |x-y-z+w| ≤ 4*σ := by
  rcases abs_le.mp ha with ⟨_, _⟩; rcases abs_le.mp hb with ⟨_, _⟩
  rcases abs_le.mp hc with ⟨_, _⟩; rcases abs_le.mp hd with ⟨_, _⟩
  apply abs_le.mpr; constructor <;> linarith

theorem parity_excludes_affine (offset gain₁ gain₂ σ : ℝ) (noise : σ < 1/2) :
    ¬ (|0-(offset+gain₁+gain₂)| ≤ σ ∧ |1-(offset+gain₁)| ≤ σ ∧
       |1-(offset+gain₂)| ≤ σ ∧ |0-offset| ≤ σ) := by
  rintro ⟨a,b,c,d⟩
  have h := noisy_four_corner _ _ _ _ 0 1 1 0 σ (by ring) a b c d
  norm_num at h
  linarith

theorem noisy_guard_margin (f : ℝ → ℝ) (l r yl yr L σ : ℝ)
    (variation : |f r - f l| ≤ L*(r-l))
    (left : |yl - f l| ≤ σ) (right : |yr - f r| ≤ σ) :
    |yr-yl| ≤ L*(r-l) + 2*σ := by
  rcases abs_le.mp variation with ⟨_, _⟩; rcases abs_le.mp left with ⟨_, _⟩
  rcases abs_le.mp right with ⟨_, _⟩
  apply abs_le.mpr; constructor <;> linarith

/-- On an equally spaced grid this is the difference of consecutive slopes
multiplied by their spacing. A bound C*h² on the noiseless second difference
allows at most the additional 4σ of measurement uncertainty. -/
theorem noisy_kink_margin (a b c x y z C h σ : ℝ)
    (curvature : |a-2*b+c| ≤ C*h^2)
    (left : |x-a| ≤ σ) (center : |y-b| ≤ σ) (right : |z-c| ≤ σ) :
    |x-2*y+z| ≤ C*h^2 + 4*σ := by
  rcases abs_le.mp curvature with ⟨_, _⟩; rcases abs_le.mp left with ⟨_, _⟩
  rcases abs_le.mp center with ⟨_, _⟩; rcases abs_le.mp right with ⟨_, _⟩
  apply abs_le.mpr; constructor <;> linarith

theorem matched_history_response (a b offset current previous δ : ℝ) :
    (a*current + b*(previous+δ) + offset) - (a*current + b*previous + offset) = b*δ := by ring

/-- Ordinary actions and state interventions are letters in the same alphabet. -/
theorem conjugate_queries {X Z U Y : Type*} (e : X ≃ Z) (f : X → U → X)
    (g : Z → U → Z) (q : X → Y) (r : Z → Y)
    (step : ∀ x u, e (f x u) = g (e x) u) (read : ∀ x, r (e x) = q x)
    (x : X) (word : List U) : r (word.foldl g (e x)) = q (word.foldl f x) := by
  induction word generalizing x with
  | nil => exact read x
  | cons u rest ih =>
    simp only [List.foldl_cons]
    rw [← step]; apply ih

inductive LagAction where
  | advance
  | replaceCurrent (value : ℝ)
  | replacePrevious (value : ℝ)

def lagStep (ab : ℝ × ℝ) (oldNow : ℝ × ℝ) : LagAction → ℝ × ℝ
  | .advance => (oldNow.2, ab.1 * oldNow.2 + ab.2 * oldNow.1)
  | .replaceCurrent v => (oldNow.1, v)
  | .replacePrevious v => (v, oldNow.2)

def companionStep (ab : ℝ × ℝ) (nowOld : ℝ × ℝ) : LagAction → ℝ × ℝ
  | .advance => (ab.1 * nowOld.1 + ab.2 * nowOld.2, nowOld.1)
  | .replaceCurrent v => (v, nowOld.2)
  | .replacePrevious v => (nowOld.1, v)

theorem companion_intervention_equivalence (ab init : ℝ × ℝ) (word : List LagAction) :
    (word.foldl (companionStep ab) init.swap).1 = (word.foldl (lagStep ab) init).2 := by
  apply conjugate_queries (Equiv.prodComm ℝ ℝ) (lagStep ab) (companionStep ab)
    Prod.snd Prod.fst _ _ init word
  · intro x u; cases u <;> rfl
  · intro x; rfl

example : ((4/5 : ℝ)*0 - 3/20*(1+2)) - ((4/5 : ℝ)*0 - 3/20*1) = -3/10 := by norm_num
example : (∃ x : Shares 2 3, compatible (fun _ => 1) x) :=
  xor_all_words_realizable (0 : Fin 3) _

end ReSymbol.Phase3
