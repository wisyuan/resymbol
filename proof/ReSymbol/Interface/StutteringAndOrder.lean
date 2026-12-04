import ReSymbol.Basic

namespace ReSymbol

/-- A packet contains internal transitions followed by one emitted event. -/
theorem stuttering_semiconj_compose {H S G E : Type*} (read : H → S)
    (idle : H → G → H) (emit : H → E → H) (step : S → E → S)
    (silent : ∀ h g, read (idle h g) = read h)
    (event : ∀ h e, read (emit h e) = step (read h) e)
    (packets : List (List G × E)) (h : H) :
    read (packets.foldl (fun x p => emit (p.1.foldl idle x) p.2) h) =
      packets.foldl (fun s p => step s p.2) (read h) := by
  have idleList (gs : List G) (x : H) : read (gs.foldl idle x) = read x := by
    induction gs generalizing x with
    | nil => rfl
    | cons g gs ih => exact (ih (idle x g)).trans (silent x g)
  apply semiconj_foldl
  intro x p
  rw [event, idleList]

/-- Only the adjacent independent events are exchanged. The prefix fixes the
initial state at the exchange and the suffix is replayed identically. -/
theorem commuting_adjacent_events {H E : Type*} (step : H → E → H)
    (independent : E → E → Prop) (a b : E) (hab : independent a b)
    (comm : ∀ u v, independent u v → ∀ x, step (step x u) v = step (step x v) u)
    (before after : List E) (h : H) :
    (before ++ a :: b :: after).foldl step h = (before ++ b :: a :: after).foldl step h := by
  simp only [List.foldl_append, List.foldl_cons]
  rw [comm a b hab]

inductive StarToken where
  | center
  | leaf (bit : Bool)
  deriving DecidableEq

/-- The forward protocol consumes a choice at the centre, then returns from
the leaf. A reverse report consumes a fixed tick and reveals a past choice. -/
def starForward (_ : StarToken) (choice : Option Bool) : StarToken :=
  match choice with
  | some b => .leaf b
  | none => .center

theorem order_mismatch_pseudo_b5 :
    (∀ b : Bool, starForward .center (some b) = .leaf b ∧
                  starForward (.leaf b) none = .center) ∧
    ¬ ∃ next : StarToken → Unit → StarToken,
        ∀ b : Bool, next (starForward (.leaf b) none) () = .leaf b := by
  refine ⟨fun _ => ⟨rfl, rfl⟩, ?_⟩
  rintro ⟨next, h⟩
  have h' : StarToken.leaf false = StarToken.leaf true := (h false).symm.trans (h true)
  cases h'

example : (([([(), ()], 1), ([], 2)] : List (List Unit × Nat)).foldl
    (fun x p => (p.1.foldl (fun n _ => n) x) + p.2) 3) = 6 := by decide

example (ps : List (List Unit × Nat)) (n : Nat) :
    ps.foldl (fun x p => (p.1.foldl (fun i _ => i) x) + p.2) n =
      ps.foldl (fun x p => x + p.2) n :=
  stuttering_semiconj_compose id (fun x _ => x) (· + ·) (· + ·)
    (fun _ _ => rfl) (fun _ _ => rfl) ps n

example (u v : Nat) (rest : List Nat) : (u :: v :: rest).foldl (· + ·) 0 =
    (v :: u :: rest).foldl (· + ·) 0 :=
  commuting_adjacent_events (· + ·) (fun _ _ => True) u v trivial
    (fun a b _ x => Nat.add_right_comm x a b) [] rest 0

example : ((0 + 1) * 2 : Nat) ≠ 0 * 2 + 1 := by decide

end ReSymbol

#print axioms ReSymbol.stuttering_semiconj_compose
#print axioms ReSymbol.commuting_adjacent_events
#print axioms ReSymbol.order_mismatch_pseudo_b5
