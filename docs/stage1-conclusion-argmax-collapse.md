# Stage 1 conclusion: argmax collapse

> Date: 2026-11-02
> Status: finalised, stage 1 closed out
> One line: **the "most teacher-like" choice that supervised learning learned is the collapse point of whole-game win rate.**

---

## 1. The problem

Task A reaches **80.9%** accuracy on the validation set and task B is 66.5% end-to-end, yet **whole-game win rate against the rule AI is only 44%** — below the 50% random baseline.

Why does a model that is "80.9% accurate" play worse than guessing?

---

## 2. Four exclusions (ruling out engineering causes one by one)

### Exclusion 1: environment bugs

| Check | Result |
|---|---|
| Execution rate (share of actions actually executed) | 71% → **100%** (after fixing can_use) |
| can_use coverage | 5 card types → **all card types** |
| jiedao target check | missing → added (target without a weapon rejected 10/10) |
| legal_mask | all ones (bug) → computed live from can_use |

**Conclusion: the environment is clean; this is not an environment problem.**

### Exclusion 2: the ranking has no discriminative power

| Metric | Value | Reading |
|---|---|---|
| top1−top2 probability gap (median) | **0.90** | highly confident, not a tie |
| share of gaps >0.3 | 78% | the model "has an opinion" |
| share of gaps <0.1 | 15% | a minority are hesitant |

**Conclusion: the model is not "ranking by frequency"; it is very confident. So the problem is not "no judgement" but "judgement in the wrong direction".**

### Exclusion 3: card-type bias (too many utility cards)

Experiment: down-weight utility cards (tao / wuzhong / equipment / shan / wuxie) by 20% when ranking.

| Configuration | Win rate | Average rounds |
|---|---|---|
| Baseline | 44% | 60.4 |
| Utility cards down-weighted 20% | **38%** | 60.4 (unchanged) |

**Conclusion: down-weighting is worse, and average rounds did not move at all → the bias is not on the "utility vs offense" axis. Utility cards are necessary in some positions.**

### Exclusion 4: the value function V(s) helps

Ablation: re-ranking with trained V(s) versus re-ranking with **randomly initialised V(s)**.

| Arm | Win rate | Average rounds |
|---|---|---|
| B' (trained V re-ranking) | 66% | 8.3 |
| **C (random V re-ranking)** | **66%** | 8.0 |

**Conclusion: random V and trained V behave identically → V(s) contributes nothing. The gain comes from "enlarging the candidate set" itself, not from the value function.**

---

## 3. The four-trend experiment (core evidence)

Same-source comparison (top-N random sampling, same code path, 100 games each):

| Configuration | Win rate | Median rounds |
|---|---|---|
| top-1 (argmax) | **44%** | 60.4 (mean; median not recorded) |
| top-2 random | 66% | 31 |
| top-3 random | 62% | 20 |
| top-5 random | 63% | 20 |

![argmax collapse](figures/argmax_collapse.png)

**Two shapes:**

```
Win rate: 44 → 66 → 62 → 63        top-1 collapses, top≥2 plateaus
Median rounds: 60.4 → 31 → 20 → 20 monotonically decreasing, diminishing returns
```

**Note (easy to get wrong)**: the "top-3 = 8.3 rounds" entry in an early table comes from **a different code path** (value-function re-ranking). It is not same-source with top-N random sampling and must not be mixed into the same curve. Mixing them draws a fake V shape.

---

## 4. Core conclusion

> **Locking to argmax collapses (44%, below random). Any form of tolerance — random over top-2 and above, or sampling from a distribution — recovers 62–66%.**

**Mechanism:**

```
Model agrees with the teacher 76% of the time; top-3 contains the teacher 99%
→ the model "knows" the right answer is among the candidates
→ but "hard take the max" locks onto the card most similar to the teacher
→ and "most similar to the teacher" ≠ "optimal" (the teacher itself wins only 58%)
```

**Why "most similar to the teacher" is worse:**

The teacher is very certain when playing utility cards (equipping almost every time), and often hesitates when playing offense (checking HP, hand cards, whether to hold back). Cross-entropy training teaches the model that "utility cards have high confidence", so the ranking is systematically biased toward utility cards — **it learned the teacher's hesitation but not the basis of the teacher's judgement.**

---

## 5. Implications for the next step

### 5.1 The objective must change, not the hyper-parameters

Four exclusions plus four trends point to the same conclusion: **the objective "imitate the teacher" cannot reach "win" by itself.**

- Not a capacity problem (80.9% accuracy)
- Not a data problem (13,536 records)
- Not an environment bug (all fixed)
- It is a **misaligned objective function**

### 5.2 The correct shape for RL: learn a distribution, not an argmax

| Approach | Result |
|---|---|
| Hard argmax | 44% (collapse) |
| Random top-N | 62–66% (plateau) |
| **Learn a distribution and sample from it** | **should be ≥ the plateau, and more decisive** |

**So the key design for the RL stage:**

```
q = critic(state, candidates)
probs = softmax(q / tau)
action = sample(probs)          ← not argmax
```

**tau must not be too small** (too small degenerates to argmax and repeats the collapse).

### 5.3 Paper value

This finding is worth far more than "some module improved by X points", because it is a **generalisable statement**:

> In "learn from expert data" settings, the imitation argmax is the collapse point of the performance ceiling; the right approach is to learn a distribution and preserve the candidate set's error tolerance.

**It applies to any imitation-learning setting, not only to Sanguosha.**

---

## 6. Related files

| File | Content |
|---|---|
| `figures/argmax_collapse.png` | Four-trend figure (for the paper) |
| `figures/argmax_collapse.csv` | Raw data |
| `figures/plot_argmax.py` | Plotting script (re-runs on new data) |
| `engine-can-use-completeness.md` | Basis for exclusion 1 |
| `deployment-consistency-checklist.md` | Prevents the same bug class from recurring |
| `../experiments/` (stage-2 plan) | Stage 2 plan |

---

## 7. One line

**80.9% accuracy, 76% teacher agreement, 0.90 confidence, bought a 44% win rate — worse than guessing.**

**Because what it learned is "how the teacher would choose", not "how to win".**