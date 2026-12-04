import ReSymbol.Branches.B5CausalPruning
import ReSymbol.Equations.B1Generator
import ReSymbol.Equations.B2OperatorField
import ReSymbol.Equations.B4HybridAutomaton
import ReSymbol.Equations.B5MoriZwanzig
import Mathlib.Analysis.InnerProductSpace.PiL2

namespace ReSymbol.PhaseTwoExamples
open ReSymbol.Equations
noncomputable section

/-! Concrete nonvacuity checks for the registered phase-II hypotheses. -/

private abbrev ScalarMatrix := Matrix (Fin 1) (Fin 1) ℝ
private def maps : Bool → ScalarMatrix := fun u => if u then 2 else 3
private def shifts : Bool → Fin 1 → ℝ := fun u _ => if u then -2 else 1
private def flipChart : ScalarMatrixˣ := -1

/-- Two different affine actions, nonzero offsets, and a common sign reversal. -/
example :
    let w := [false,true]
    let x : Fin 1 → ℝ := fun _ => 3
    let G := fun u => flipChart.val * maps u * (flipChart⁻¹).val
    let initialOrder := w.foldl (fun v u => (maps u).mulVec v + shifts u) x
    let inOtherChart := w.foldl (fun v u => (G u).mulVec v + flipChart.val.mulVec (shifts u))
      (flipChart.val.mulVec x)
    ((flipChart⁻¹).val.mulVec inOtherChart) 0 = initialOrder 0 ∧
    (linearWord G w).trace = (linearWord maps w).trace ∧
    (linearWord G w).charpoly = (linearWord maps w).charpoly :=
  b1_gauge_conjugacy_invariance maps shifts flipChart (fun v => v 0) [false,true] (fun _ => 3)

example :
    ‖NormedSpace.exp ((1/4 : ℝ) • (2 : ℝ)) - (1+(1/4 : ℝ) • (2 : ℝ))‖ ≤
      Real.exp 1 * (1/4)^2 * 2^2 / 2 :=
  b1_euler_discretization_bound (2 : ℝ) (1/4) 2 (by norm_num)
    (by norm_num [Real.norm_eq_abs]) (by norm_num)

private def scalarRate : Bool → ℝ := fun u => if u then 2 else -1

/-- Four quarter-time samples of two generators give a fixed total time of one. -/
example :
    let w := [true,false,true,false]
    ‖linearWord (fun u => NormedSpace.exp ((1/4 : ℝ) • scalarRate u)) w -
      linearWord (fun u => 1+(1/4 : ℝ) • scalarRate u) w‖ ≤
      (Real.exp 1/2)*1*(1/4)*2^2*Real.exp (1*2) :=
  b1_fixed_horizon_euler_bound scalarRate [true,false,true,false] (1/4) 2 1
    (by norm_num) (by norm_num) (by intro u; cases u <;> norm_num [scalarRate, Real.norm_eq_abs])
    (by norm_num) (by norm_num)

private abbrev Plane := EuclideanSpace ℝ (Fin 2)
private def e₁ : Plane := EuclideanSpace.single 0 1
private def e₂ : Plane := EuclideanSpace.single 1 1
private def firstAxis : Submodule ℝ Plane := Submodule.span ℝ {e₁}
private def support (n : ℕ) : Submodule ℝ Plane := if n = 0 then firstAxis else ⊤
private def sendToSecond : Plane →ₗ[ℝ] Plane :=
  (innerSL ℝ e₁).toLinearMap.smulRight e₂
private theorem supported (n : ℕ) (x : Plane) (_ : x ∈ support n) :
    sendToSecond x ∈ support (n+1) := by simp [support]
private def start : support 0 := ⟨e₁, by simp [support, firstAxis]⟩

/-- Transfer from the first axis; the registered support expands before the step. -/
example : (restrictedField support (fun _ => sendToSecond) supported start 1 : Plane) =
    fullField (fun _ => sendToSecond) start 1 :=
  b2_galerkin_projection_exact support (fun _ => sendToSecond) supported start 1

example :
    let K := ContinuousLinearMap.id ℝ Plane
    ‖K e₂ - firstAxis.starProjection (K e₁)‖ ≤
      ‖K‖ * ‖e₂-e₁‖ + ‖K e₂ - firstAxis.starProjection (K e₂)‖ :=
  b2_dynamic_truncation_bound firstAxis (ContinuousLinearMap.id ℝ Plane) e₂ e₁

example :
    let observations : Bool → ℝ := fun k => if k then 2 else -3
    let U := (LinearIsometryEquiv.neg ℝ : ℝ ≃ₗᵢ[ℝ] ℝ).toLinearIsometry
    labelledGram (U ∘ observations) = labelledGram observations ∧
    (labelledGram (U ∘ observations)).charpoly = (labelledGram observations).charpoly :=
  b2_gram_spectrum_gauge_invariant (LinearIsometryEquiv.neg ℝ : ℝ ≃ₗᵢ[ℝ] ℝ).toLinearIsometry _

private def counter : SampledHybrid Bool ℕ Unit where
  flowDomain s _ := s.2 < 2
  jumpDomain s _ := ¬ s.2 < 2
  partition _ _ := Iff.rfl
  flow s _ _ := s.2+1
  reset s _ _ := (!s.1,0)

/-- An actual flow reaches the guard, a reset toggles the mode, then flow resumes. -/
example :
    IsSampledPath counter (false,1) [(),(),()] [(false,2),(true,0),(true,1)] ∧
      ∃! path, IsSampledPath counter (false,1) [(),(),()] path := by
  constructor
  · norm_num [IsSampledPath, sampledStep, counter]
  · exact b4_hybrid_trajectory_unique counter (false,1) [(),(),()]

private def visible : Module.End ℝ (ℝ × ℝ) :=
  LinearMap.inl ℝ ℝ ℝ ∘ₗ LinearMap.fst ℝ ℝ ℝ
private def exchange : Module.End ℝ (ℝ × ℝ) :=
  (LinearMap.snd ℝ ℝ ℝ).prod (LinearMap.fst ℝ ℝ ℝ)

/-- Both resolved and unresolved initial components are nonzero, and transport swaps them. -/
example :
    let h : ℝ × ℝ := (2,3)
    let Q : Module.End ℝ (ℝ × ℝ) := 1-visible
    let x := fun k : ℕ => visible ((exchange^k) h)
    x 2 = visible (exchange (visible (x 1))) +
      (∑ j ∈ Finset.range 1, visible (exchange (((Q*exchange)^j) ((Q*exchange) (visible (x (1-1-j))))))) +
      visible (exchange (((Q*exchange)^1) (Q h))) :=
  b5_discrete_mori_zwanzig_identity exchange visible (by intro z; rfl) (2,3) 1

private def half : Module.End ℝ ℝ := (1/2 : ℝ) • LinearMap.id
private def unitMap : Module.End ℝ ℝ := LinearMap.id
private def state : ℕ → ℝ × ℝ × ℝ
  | 0 => (1,0,3)
  | n+1 => let s := state n
           (s.1+s.2.1+s.2.2, half s.2.1+s.1, s.2.2/2)
private def signal (n : ℕ) : ℝ := (state n).1
private def residual (n : ℕ) : ℝ := (state n).2.2

/-- One geometric memory mode, plus an independently initialized residual of size three. -/
example :
    let augmented := fun n => (signal n, lagSum half unitMap signal n, residual n)
    augmented 0 = (signal 0,0,3) ∧
    ∀ n, augmented (n+1) =
      ((augmented n).1+(augmented n).2.1+(augmented n).2.2,
       half (augmented n).2.1+(augmented n).1,(augmented n).2.2/2) := by
  obtain ⟨m, h0, step, output⟩ := b5_finite_rank_markov_embedding half unitMap unitMap signal
  have computed (n : ℕ) : m n = (state n).2.1 := by
    induction n with
    | zero => exact h0
    | succ n ih => rw [step, ih]; rfl
  have equals (n : ℕ) : lagSum half unitMap signal n = (state n).2.1 := by
    exact (output n).symm.trans (computed n)
  apply b5_augmented_residual_step half unitMap unitMap id (fun z : ℝ => z/2) id
    signal residual 3 rfl (fun _ => rfl)
  intro n
  rw [equals]
  rfl

/-- When both predecessor values and this node's input agree, the cache is valid even after
an edit elsewhere. This graph has the edge 0→1 and a disjoint edited source at 2. -/
private def smallGraph : Pruning.DAG ℕ ℕ where
  parents i := if i = 1 then {0} else ∅
  earlier := by
    intro i j hj
    split at hj <;> simp_all
  node i payload values := if i = 1 then payload + values 0 else payload
  reads := by
    intro i a f g h
    by_cases hi : i = 1
    · subst i
      simp [h 0 (by simp)]
    · simp [hi]

example :
    let before := fun _ : ℕ => 4
    let after := fun i : ℕ => if i = 2 then 7 else 4
    Pruning.eval smallGraph after 1 = Pruning.eval smallGraph before 1 := by
  apply Pruning.early_cutoff_exactness smallGraph (fun _ => 4) (fun i => if i = 2 then 7 else 4)
    (Pruning.eval smallGraph (fun _ => 4)) (fun _ => rfl) 1 (by decide)
  intro j hj
  have hj0 : j = 0 := by simpa [smallGraph] using hj
  subst j
  rw [Pruning.eval, Pruning.eval]
  rfl

end
end ReSymbol.PhaseTwoExamples
