import Mathlib.SetTheory.Cardinal.Basic

namespace ReSymbol.B5

universe u v

abbrev History (U : Type u) := List U

variable {U : Type u} {S : Type v}

/-- A collision with different successors rules out every total memoryless update. -/
theorem b5_no_markov_closure (obs : History U → S) (a b : History U) (u : U)
    (same : obs a = obs b) (split : obs (a ++ [u]) ≠ obs (b ++ [u])) :
    ¬ ∃ phi : S → U → S, ∀ h t, obs (h ++ [t]) = phi (obs h) t := by
  rintro ⟨phi, hphi⟩
  exact split ((hphi a u).trans ((congrArg (fun s => phi s u) same).trans (hphi b u).symm))

/-- Histories are equivalent when every finite continuation has the same response. -/
def futureSetoid (obs : History U → S) : Setoid (History U) where
  r a b := ∀ w : History U, obs (a ++ w) = obs (b ++ w)
  iseqv := ⟨fun _ _ => rfl, fun h w => (h w).symm, fun h g w => (h w).trans (g w)⟩

abbrev Memory (obs : History U → S) := Quotient (futureSetoid obs)

def tag (obs : History U → S) (h : History U) : Memory obs := Quotient.mk _ h

def readTag (obs : History U → S) : Memory obs → S :=
  Quotient.lift obs fun _ _ h => by simpa using h []

def nextTag (obs : History U → S) (q : Memory obs) (t : U) : Memory obs :=
  Quotient.lift (fun h => tag obs (h ++ [t])) (fun _ _ h => Quotient.sound
    (fun w => by simpa [List.append_assoc] using h (t :: w))) q

def augmentedStep (obs : History U → S) (p : S × Memory obs) (t : U) : S × Memory obs :=
  let q := nextTag obs p.2 t
  (readTag obs q, q)

/-- A closed representation with a decoder predicts every suffix from its current code. -/
private theorem same_future {T : Type u} (encode : History U → T) (step : T → U → T)
    (closed : ∀ h t, encode (h ++ [t]) = step (encode h) t)
    {a b : History U} (same : encode a = encode b) (w : History U) :
    encode (a ++ w) = encode (b ++ w) := by
  induction w using List.reverseRecOn with
  | nil => simpa using same
  | append_singleton xs t ih =>
    simp only [← List.append_assoc, closed, ih]

/-- Augmentation closes exactly. The tag is itself a sufficient state, and has
no more classes than the *reachable* states of any other exact realization.
Only pairs (readTag q, q) are reachable in the product presentation. -/
theorem b5_minimal_memory_restoration (obs : History U → S) :
    (∀ h t, (obs (h ++ [t]), tag obs (h ++ [t])) =
      augmentedStep obs (obs h, tag obs h) t) ∧
    (∀ h t, nextTag obs (tag obs h) t = tag obs (h ++ [t]) ∧
      readTag obs (tag obs h) = obs h) ∧
    ∀ (T : Type u) (encode : History U → T) (step : T → U → T) (decode : T → S),
      (∀ h t, encode (h ++ [t]) = step (encode h) t) →
      (∀ h, decode (encode h) = obs h) →
      Cardinal.mk (Memory obs) ≤ Cardinal.mk (Set.range encode) := by
  refine ⟨fun _ _ => rfl, fun _ _ => ⟨rfl, rfl⟩, ?_⟩
  intro T encode step decode closed decoded
  let f (q : Memory obs) : Set.range encode := ⟨encode q.out, q.out, rfl⟩
  apply Cardinal.mk_le_of_injective (f := f)
  intro a b hab
  have codes : encode a.out = encode b.out := congrArg Subtype.val hab
  have eqv : (futureSetoid obs).r a.out b.out := fun w =>
    (decoded _).symm.trans ((congrArg decode (same_future encode step closed codes w)).trans (decoded _))
  simpa only [Quotient.out_eq] using Quotient.sound eqv

/-- Depositing a value leaves the visible bit blank. A later query reveals the
latest deposit, including a retroactive correction that replaces that deposit. -/
inductive Event
  | deposit (v : Bool)
  | correct (v : Bool)
  | query

def ledgerStep (st : Bool × Bool) : Event → Bool × Bool
  | .deposit v | .correct v => (v, false)
  | .query => (st.1, st.1)

def ledger (h : History Event) : Bool × Bool := h.foldl ledgerStep (false, false)
def visible (h : History Event) : Bool := (ledger h).2

example : ¬ ∃ phi : Bool → Event → Bool, ∀ h t, visible (h ++ [t]) = phi (visible h) t :=
  b5_no_markov_closure visible [.deposit false, .correct true] [.deposit false] .query rfl
    (by decide)

example : Cardinal.mk (Memory visible) ≤ Cardinal.mk (Set.range ledger) :=
  (b5_minimal_memory_restoration visible).2.2 _ ledger ledgerStep Prod.snd
    (by intro h t; simp [ledger, List.foldl_append]) (fun _ => rfl)

end ReSymbol.B5

#print axioms ReSymbol.B5.b5_no_markov_closure
#print axioms ReSymbol.B5.b5_minimal_memory_restoration
