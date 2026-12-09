/-!
# VSE's exploration bonus is ORL's perseverance, turned upside down

Decks are any type `ι`; numbers live in any commutative ring `R` (the reals included).
A session is the list of choices made so far, latest first.
-/

variable {R : Type} [Lean.Grind.CommRing R] {ι : Type} [DecidableEq ι]

/-- ORL's perseverance with decay `d = 1/(1+K)`: the deck just chosen is set to `d`;
every other deck is multiplied by `d`. All decks start at 0. -/
def persev (d : R) : List ι → ι → R
  | [],      _ => 0
  | c :: cs, j => if j = c then d else d * persev d cs j

/-- VSE's exploration value: the deck just chosen is reset to 0; every other deck moves
toward `φ` at rate `η`. All decks start at `φ`. -/
def explore (φ η : R) : List ι → ι → R
  | [],      _ => φ
  | c :: cs, j => if j = c then 0 else explore φ η cs j + η * (φ - explore φ η cs j)

/-- When VSE's recovery rate is `η = 1 - d`, the gap `φ - explore` is perseverance scaled
by `φ / d`. Multiplied by VSE's consistency `C`, the exploration term is therefore
`C·φ` (the same for every deck, so the softmax ignores it) plus ORL's perseverance with
weight `-C·φ/d = -C·φ·(1+K)`. -/
theorem explore_is_perseverance (φ d : R) (cs : List ι) (j : ι) :
    d * (φ - explore φ (1 - d) cs j) = φ * persev d cs j := by
  induction cs with
  | nil => simp only [explore, persev]; grind
  | cons c cs ih =>
    simp only [explore, persev]
    split
    · grind                                   -- chosen: d·(φ - 0) = φ·d
    · calc d * (φ - (explore φ (1 - d) cs j + (1 - d) * (φ - explore φ (1 - d) cs j)))
            = d * (d * (φ - explore φ (1 - d) cs j)) := by grind
          _ = d * (φ * persev d cs j)              := by rw [ih]
          _ = φ * (d * persev d cs j)              := by grind
