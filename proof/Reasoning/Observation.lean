module

public import Mathlib.Topology.MetricSpace.Basic
public import Mathlib.Basic.Real.Basic
public import Mathlib.Tactic.Linarith

/-!
Observation bridges for approximate reasoning states.

A bound on latent-state error controls a readout only when the readout has
appropriate regularity. A bound on a real score controls a discrete threshold
answer only away from its decision boundary. These are conditional mathematical
results and make no empirical claim about the existence of a good readout.
-/

@[expose] public section

namespace Resymbol.Observation

/-- A nonnegative Lipschitz bound transfers state error to readout error.
The readout and its metric are fixed in both evaluations. -/
theorem readout_error_bound {X Y : Type*} [PseudoMetricSpace X] [PseudoMetricSpace Y]
    (readout : X → Y) (K B : ℝ) (hK : 0 ≤ K)
    (hlip : ∀ x y, dist (readout x) (readout y) ≤ K * dist x y)
    (x y : X) (hstate : dist x y ≤ B) :
    dist (readout x) (readout y) ≤ K * B := by
  exact (hlip x y).trans (mul_le_mul_of_nonneg_left hstate hK)

/-- Any pointwise trajectory error envelope transfers to the same readout.
The envelope may come from a separate abstraction or stability theorem. -/
theorem readout_trajectory_error {X Y : Type*}
    [PseudoMetricSpace X] [PseudoMetricSpace Y]
    (readout : X → Y) (K : ℝ) (hK : 0 ≤ K)
    (hlip : ∀ x y, dist (readout x) (readout y) ≤ K * dist x y)
    (actual candidate : ℕ → X) (bound : ℕ → ℝ)
    (hstate : ∀ n, dist (actual n) (candidate n) ≤ bound n) :
    ∀ n, dist (readout (actual n)) (readout (candidate n)) ≤ K * bound n := by
  intro n
  exact readout_error_bound readout K (bound n) hK hlip
    (actual n) (candidate n) (hstate n)

/-- A positive score margin survives a strictly smaller perturbation. -/
theorem positive_score_of_margin (a b margin : ℝ)
    (_hmargin : 0 < margin) (hscore : margin ≤ a)
    (herror : |a - b| < margin) : 0 < b := by
  have hu := (abs_lt.mp herror).2
  linarith

/-- The corresponding result for a negative score. -/
theorem negative_score_of_margin (a b margin : ℝ)
    (_hmargin : 0 < margin) (hscore : a ≤ -margin)
    (herror : |a - b| < margin) : b < 0 := by
  have hl := (abs_lt.mp herror).1
  linarith

/-- A reference score above a threshold by a positive margin stays above it. -/
theorem above_threshold_of_margin (a b threshold margin : ℝ)
    (_hmargin : 0 < margin) (hscore : threshold + margin ≤ a)
    (herror : |a - b| < margin) : threshold < b := by
  have hu := (abs_lt.mp herror).2
  linarith

/-- A reference score below a threshold by a positive margin stays below it. -/
theorem below_threshold_of_margin (a b threshold margin : ℝ)
    (_hmargin : 0 < margin) (hscore : a ≤ threshold - margin)
    (herror : |a - b| < margin) : b < threshold := by
  have hl := (abs_lt.mp herror).1
  linarith

/-- A separated reference score has the same strict-threshold answer after
a perturbation smaller than its margin. No regularity of a score map is needed
when its output error is already known directly. -/
theorem threshold_answer_preserved (a b threshold margin : ℝ)
    (hmargin : 0 < margin) (hseparated : margin ≤ |a - threshold|)
    (herror : |a - b| < margin) :
    (threshold < a ↔ threshold < b) := by
  by_cases ha : threshold < a
  · have hgap : threshold + margin ≤ a := by
      rw [abs_of_pos (sub_pos.mpr ha)] at hseparated
      linarith
    have hb := above_threshold_of_margin a b threshold margin hmargin hgap herror
    exact ⟨fun _ => hb, fun _ => ha⟩
  · have hgap : a ≤ threshold - margin := by
      rw [abs_of_nonpos (sub_nonpos.mpr (le_of_not_gt ha))] at hseparated
      linarith
    have hb := below_threshold_of_margin a b threshold margin hmargin hgap herror
    exact ⟨fun h => False.elim (ha h), fun h => False.elim (not_lt_of_ge hb.le h)⟩

/-- State error implies equality of threshold answers when the score is
Lipschitz and the transferred error is strictly below the reference margin. -/
theorem threshold_answer_of_state_error {X : Type*} [PseudoMetricSpace X]
    (score : X → ℝ) (K B threshold margin : ℝ) (hK : 0 ≤ K)
    (hlip : ∀ x y, |score x - score y| ≤ K * dist x y)
    (x y : X) (hstate : dist x y ≤ B)
    (hmargin : 0 < margin) (hseparated : margin ≤ |score x - threshold|)
    (hbudget : K * B < margin) :
    (threshold < score x ↔ threshold < score y) := by
  apply threshold_answer_preserved (score x) (score y) threshold margin hmargin hseparated
  exact lt_of_le_of_lt
    ((hlip x y).trans (mul_le_mul_of_nonneg_left hstate hK)) hbudget

/-- Arbitrarily close real states can give opposite threshold answers,
even for the identity score, which is continuous and 1-Lipschitz. -/
theorem arbitrarily_close_opposite_answers (ε : ℝ) (hε : 0 < ε) :
    ∃ x y : ℝ, 0 < x ∧ y < 0 ∧ dist x y < ε := by
  refine ⟨ε / 4, -(ε / 4), ?_, ?_, ?_⟩
  · linarith
  · linarith
  · rw [Real.dist_eq, abs_of_pos (by linarith : 0 < ε / 4 - -(ε / 4))]
    linarith

/-- There is no global positive state-error tolerance guaranteeing equality
of all strict-zero-threshold answers. A margin assumption is essential. -/
theorem no_uniform_threshold_tolerance :
    ¬ ∃ ε : ℝ, 0 < ε ∧
      ∀ x y : ℝ, dist x y < ε → (0 < x ↔ 0 < y) := by
  rintro ⟨ε, hε, hstable⟩
  obtain ⟨x, y, hx, hy, hdist⟩ := arbitrarily_close_opposite_answers ε hε
  exact (not_lt_of_ge hy.le) ((hstable x y hdist).mp hx)

/-- The strict perturbation budget cannot generally be weakened to a
nonstrict one: equality can place the perturbed score on the boundary. -/
theorem equality_at_margin_can_change_answer (margin : ℝ) (hmargin : 0 < margin) :
    |margin - (0 : ℝ)| = margin ∧ ¬ ((0 : ℝ) < margin ↔ (0 : ℝ) < 0) := by
  constructor
  · simpa using abs_of_pos hmargin
  · intro h
    exact lt_irrefl (0 : ℝ) (h.mp hmargin)

/-- A deterministic update descends to the encoding's realized image exactly
when it preserves encoding fibers. This does not assign behavior to unrealized
abstract states. The witness uses a choice of representative, not an algorithm. -/
theorem image_update_exists_iff {S Z : Type*} (encode : S → Z) (step : S → S) :
    (∃ update : Set.range encode → Set.range encode,
      ∀ s : S,
        update ⟨encode s, ⟨s, rfl⟩⟩ =
          ⟨encode (step s), ⟨step s, rfl⟩⟩) ↔
    (∀ s t : S, encode s = encode t → encode (step s) = encode (step t)) := by
  constructor
  · rintro ⟨update, hupdate⟩ s t hst
    have hinput : (⟨encode s, ⟨s, rfl⟩⟩ : Set.range encode) =
        ⟨encode t, ⟨t, rfl⟩⟩ := Subtype.ext hst
    have hout := congrArg update hinput
    rw [hupdate s, hupdate t] at hout
    exact congrArg Subtype.val hout
  · intro hpreserve
    classical
    let representative : Set.range encode → S := fun z => Classical.choose z.property
    have hrepresentative : ∀ z : Set.range encode,
        encode (representative z) = z.val := fun z => Classical.choose_spec z.property
    let update : Set.range encode → Set.range encode := fun z =>
      ⟨encode (step (representative z)), ⟨step (representative z), rfl⟩⟩
    refine ⟨update, ?_⟩
    intro s
    apply Subtype.ext
    exact hpreserve (representative ⟨encode s, ⟨s, rfl⟩⟩) s
      (hrepresentative ⟨encode s, ⟨s, rfl⟩⟩)

end Resymbol.Observation
