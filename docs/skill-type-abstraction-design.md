# Skill type abstraction: design notes

> Recorded: 2026-11-01
> Status: idea stage, not implemented
> Purpose: reserve architectural room for "extend from 2v1 to an 8-player identity game + 500 generals"

---

## 1. Why this is needed

There are only a few generals today, and each skill is a token holding a **concrete name**, such as `SKILL:paoxiao`.

When extending to 500 generals, three problems appear:

1. **Vocabulary explosion**: 500 skill names = 500 tokens
2. **No generalisation**: any general the model has not trained on becomes UNK
3. **Data explosion**: every general needs its own data collection

**Goal**: let the model learn "what type of effect a skill has" rather than "the name of the skill". New generals then need no retraining.

---

## 2. The first idea (incomplete)

Split skills into 20–30 classes:

```
draw / discard / damage / judgement
conversion (use A as B) / range modification / usage-limit modification
```

**Problem (pointed out by the user)**:

> Learning only these types is not enough, because the model still does not know what using it will actually do.

Examples:

- `damage`: it may deal 1 point or 2; it may be dodgeable or forced to hit
- `conversion`: it may turn a sha into a shan, or a shan into a sha

**With type labels alone, the model cannot judge whether using the skill is worth it.**

---

## 3. Revised design: type + parameters

Encode a skill as **type + key parameters**, so the model knows "what happens if I use it".

### 3.1 Effect vector

Each skill is decomposed into several "effect atoms", each described by fixed fields:

```
effect:
  who:    self | enemy | all_enemies | all | chosen
  what:   damage | heal | draw | discard | judge | convert | modify_range | modify_limit
  amount: int          # magnitude: damage points, number of cards drawn
  dodge:  bool         # can it be dodged / cancelled
  cost:   int          # price: cards discarded, HP lost
  once:   bool         # limited to once per turn
```

**Examples:**

```
[Paoxiao]   →  modify_limit(what=sha_count, amount=inf, once=false)
[Jianxiong] →  draw(who=self, amount=1, trigger=on_damaged)
[Kurou]     →  cost(lose_hp=1) + draw(who=self, amount=2)
```

### 3.2 Tokenisation

Instead of `SKILL:paoxiao`, emit:

```
SKILL:modify_limit LIMIT:sha AMOUNT:inf ONCE:0
SKILL:draw AMOUNT:1 TRIGGER:on_damaged
```

**Key point**: this token scheme also encodes generals never seen before — as long as their effects can be described with these atoms.

### 3.3 What the model can learn

| Learnable | Not learnable |
|---|---|
| "draw-type skills are worth more at low HP" | a specific general's obscure combo |
| "damage-type skills are more effective against wounded targets" | special interactions between generals |
| "once-per-turn skills should be saved for key rounds" | |

**The latter needs data; the former generalises.**

---

## 4. Honest limits of this design

**What it solves:**

- New generals need no retraining (as long as effects decompose into existing atoms)
- The vocabulary does not grow with the number of generals
- The model can make reasonable estimates for "unseen skills"

**What it does not solve:**

- **Combos**: special interactions between certain generals (e.g. "this skill works differently against this identity")
- **Complex conditions**: some skills have extremely specific triggers that do not decompose into atoms
- **Temporal dependence**: some skills depend on "what happened last round", which the model must infer from history itself

**So: this design covers 80% of skills; the remaining 20% need special cases.**

---

## 5. Roll-out path (when to do it)

**Not now.** Reasons:

1. Only a few generals exist; encoding concrete names is sufficient
2. The RL stage is unfinished; changing the tokenizer voids all historical results
3. This design needs a "skill library" first (annotating the effects of 500 skills is weeks of work)

**When to do it:**

```
When "adding one general requires new data collection + retraining" becomes the bottleneck
```

Expected at: the 8-player identity-game extension stage (more than 50 generals).

**Prerequisite work (can be done opportunistically now):**

- Build a "skill effect classification table" and sort known generals by atom
- That table is the input to a future DSL

---

## 6. References

- **Magic: The Gathering rule engines (XMage / Forge)**: describe tens of thousands of cards with "triggered abilities + replacement effects"; the gold standard for this kind of system
- **OpenSpiel**: expresses rules as extensive-form games but has no skill system
- Combining the two gives "an imperfect-information game engine that can express skills"

---

## 7. One line

**The type tells the model roughly what this class of skill does; the parameters tell it how strong this particular skill is.**

**Both are required — with only one, the model cannot judge whether it is worth it.**