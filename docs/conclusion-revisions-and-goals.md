# Conclusion revisions and goal statement (2026-11-05)

> Documents under `docs/results/` are **historical records**: kept in their original form in chronological order, never retro-edited.
> This file contains later revisions to some of their **directional judgements**. Read this before the result documents.

---

## 1. Project goal (fixed once and for all)

**Train a strong Sanguosha AI, on the DouZero / AlphaZero route: full action space + self-play + scale.**

It is not "deliver a runnable system", and not "hit a pretty metric". The 48% of stage 2 is the **starting point** of this long goal, not the end.

---

## 2. Withdrawn judgements

These lines at the end of the stage-2 progress/measure-calibration R3 document were judgements of that moment and are **now withdrawn**:

```
x "response stage (1-2 weeks): hold off for now"
x "before results: no 1-2 week push, no 8h training run"
x "both flat -> v6 is the ceiling of this action space, wrap up"
```

**Why withdrawn**: these lines turned the execution order "spend half a day on pre-validation before acting" into the directional judgement "the project should wrap up".

**"v6 is the ceiling of this action space" holds only under the premise that the agent controls just 1 of the 9 decision interfaces**; it cannot be generalised into "AI capability has peaked" — in fact it shows the action space should be extended.

---

## 3. Current characterisation of the 48%

```
v6 48.0%  vs  rule AI 46.7%
diff -1.3pt, CI [-7.7, +5.1], t = -0.41
-> statistically indistinguishable. Writing "beats the rule AI" is forbidden.
```

**A bigger limitation**: the agent takes over only 1 of the 9 decision interfaces in `engine/ai.py` (`use_phase_action`: which card to play + pass). The other 8 all go through the rule AI:

```
respond / save / wuxie / choose_discard / choose_card_from /
choose_one_of / choose_effect_option / choose_steal_targets
```

**So "catching up with the rule AI" is close to a tautology: the replaced slice caught up with the slice it replaced, while the body is still the rule AI.**

This is not a performance ceiling, it is an **architecture ceiling**. More training time will not break through it.

---

## 4. Two routes already falsified

| Control | Result | Meaning |
|---|---|---|
| taskB pure imitation on the field | 8.3% | supervised imitation is exposed under adversarial evaluation |
| taskC replace seat ordering when picking targets | -6.3pt (CI all negative, significantly harmful) | same, and worse than a simple stable rule |

**Conclusion: not "these decisions do not matter" but "supervised imitation modules are unreliable under adversarial evaluation".** Extending the action space later must go through end-to-end RL.

---

## 5. Current route (milestones)

> **This section is superseded by section 7 (2026-11-07)**: M1's "interface-by-interface takeover" implementation path has been falsified and M2 started early. For the route, read section 7 directly.

```
M0  establish baseline: fix one set of strong opponents + a unified evaluation protocol
M1  full action space: take over the remaining 8 interfaces, opponents still the fixed rule AI
    exit criterion: significantly > 48% under the unified measure
M2  self-play / PFSP: opponent pool = historical self + current self
    exit criterion: win rate against fixed anchor opponents rises monotonically, no collapse
M3  scale: CPU multi-process actors + GPU learner, ~1M games
```

**Every report answers only two things: which milestone we are in, and whether its exit criterion is met.** Unless an exit criterion is explicitly falsified, the direction is not reopened.

---

## 6. Paper framing reminder

> **This section is superseded by section 7.4 (2026-11-07)**: the v2 skeleton has been reordered around the methodological spine as `paper/v2-methods-outline.md`.

`v2-outline.md` is the 2026-11-02 skeleton; its **section 4.4 method description is obsolete** (tau, reward, pass, n-step and penalties all changed), and **section 5.5 is still marked "to be filled"**.

The core narrative also needs unifying:

```
Stage 1 (supervised): argmax 44% < sampled 66%  -> locking argmax collapses
Stage 2 (RL):         argmax 48% > sampled      -> for Q values argmax is the correct usage
```

**Unified explanation**: the supervised objective learns the "teacher's action distribution", so taking the max locks onto the card most similar to the teacher; RL learns Q values, where taking the max is correct by construction. The same operation acts in opposite directions under the two training objectives — this is not a contradiction, it is a layer that must be stated explicitly in the main text.

**The 44% / 66% pair has not been re-measured under this protocol (paired / argmax / stall / A/A), and must not be used as a v2 core conclusion before re-measurement.**

---

# 7. 2026-11-07 revision (M1b closed -> M2 in progress)

> This section supersedes sections 5 and 6. Sections 1-6 above keep their 2026-11-05 original; they are not retro-edited.
> The full experiment record is in the R3 document, sections 17-27 (under `../experiments/`).

## 7.1 The 48% characterisation stands, but "what was matched" must be stated

```
v6 48.0%  vs  rule AI 46.7%, diff -1.3pt, CI [-7.7, +5.1]
```

**Statistically indistinguishable.** Section 3 says it is close to a tautology, which still holds; the screening stage added one more layer: across the 9 decision interfaces the teacher's behaviour is almost entirely **constant or deterministically hard-coded** (`choose_one_of -> cards[0]`, `wuxie` always plays when effective, `save` always saves allies). **The 48% matched a pile of if-else statements, not a strong rule set.**

Do not infer from this that "there is nothing learnable" — that is a conclusion about the imitation measure. A constant teacher actually means that point is crude, and it is exactly the place where RL should learn from win/loss itself.

## 7.2 M1b: an architecture-level negative result, closed

```
exit criterion (significantly >48% under unified argmax) not met in ten rounds R1-R9''
C-A all within -2.2 ~ -4.3pt, CIs overlap; cross-generation same-deal paired slope -0.23 +- 0.58, CI contains 0
```

**The root cause is a three-layer architectural problem, not tuning, not variance, not the wrong interface:**

1. the return has no action term (R6 whole-game constant alpha*z / R7 time-position function)
2. `q_sa = mean(selected slots)` gives zero gradient with respect to inter-slot ordering (R8 gradient diagnosis confirmed: gradients of the discarded slots are exactly equal, kept slots are constantly 0)
3. successor value is monopolised by a frozen, non-branching v6 head, so most targets are constant background scores

**Three reusable assets kept**: the R8 gradient diagnosis / the R9'' counterfactual protocol / ten rounds of negative-result data.
**Revisit condition kept**: M2 self-play takes shape, or the action space is extended so that more trainable parameters exist, or the per-slot loss form is validated as effective — any one of these allows reopening discard. The archive label reads "architecture-level negative result", not "failure".

## 7.3 The M1 goal is retained, its implementation path has changed (this is the most easily misread point)

```
x  "no state-dependent candidates / the bottleneck is the engine opponent / M1 shelved or merged into M2"  <- withdrawn
v  "the teacher is fully deterministic => no signal under the imitation measure; the path of
    interface-by-interface, single-variable, fixed-opponent, single-trajectory TD does not hold as a whole;
    the M1 goal is retained, its path becomes a prerequisite of M2"
```

**M1 and M2 are not parallel alternatives, they are ordered dependencies**: if 8 of the 9 interfaces are still hand-written hard-coding, self-play merely amplifies if-else self-play to a million games.

```
Directional anchors unchanged: M0 baseline -> M1 full action space -> M2 self-play/PFSP -> M3 scale
M1 goal retained: the agent takes over all 9 decision classes
M1 implementation path: from "interface-by-interface takeover + single-variable training"
                     -> "bring in the full action space at once, as the prerequisite input to M2"
```

**We are currently in the M2 minimal loop** (keeping the v6 body, the 9 interfaces moved later). The M2 exit criterion is hard-coded: win rate against the fixed rule anchor **rises monotonically with generation and does not collapse**, 600 paired games + six mandatory reported figures + A/A 100%.

As of this revision, M2 has completed the framework switch (MC return replacing TD bootstrap), fixed four layers of implementation defects (sign / unboundedness / temperature / anchor construction), and confirmed that "the gated objective learns only won games, within-generation rho is about 1, and after single-anchor the drop against the anchor is significantly -8.5pt"; **the exit criterion is not met yet and iteration continues**.

## 7.4 Paper framing (supersedes section 6)

`paper/v2-methods-outline.md` is the reordered **methodological spine skeleton** (2026-11-07); `paper/v2-outline.md` is kept as the 11-02 historical skeleton. Two key changes:

- **The main contribution changed**: from "discovered argmax collapse -> fixed it by learning a distribution" to "decomposed the phenomenon + a reproducible evaluation methodology + a batch of architecture-level negative results". The original ending does not hold up (the end result is a tie, and argmax is in fact the correct usage).
- **The whole Method section was rewritten**: the 11-02 skeleton's `softmax(q/tau), tau in [0.5, 1.0]` and `reward = z + 0.1*dhp + 0.05*dhand` are entirely obsolete; the final configuration is `tau=0 argmax` / `z*2 + 0.1*(down + denemy)` / hand term deleted / n-step 3 / pass action / stall penalty always a farmer win / gradient-density fix. The skeleton does not even contain pass, and pass is the single largest contributor at +7.3pt paired.

**The supervised/RL argmax contrast must be unified explicitly** (the same operation acts in opposite directions under the two objectives), otherwise Introduction and Results contradict each other:

```
Stage 1 (supervised): argmax 44% < sampled 66% -> taking the max locks onto the card most like the teacher
Stage 2 (RL):         argmax 48% > sampled     -> for Q values, argmax is the correct usage
```

**44% / 66% is still the old measure from 11-01 (100 games each, self-described path mixing, incomplete median-round records) and has not been re-measured under this protocol (paired / argmax / stall / A-A). It must not be used as a v2 core conclusion before re-measurement.**
The Results table uses only the unified argmax measure `19.3 / 13.3 / 35.7 / 48.0`; the v4 inversion is annotated as a "Q inflation artifact"; 48.0 vs 46.7 is written only as "statistically indistinguishable", with the full CI and t reported. M2 has not converged, 5.5 stays open, and drawing conclusions early is forbidden.

## 7.5 Protocol reinforcement

See `evaluation-protocol-stage2-pitfalls.md`: cross-generation deal changes, guardrail self-comparison, sign/unboundedness, anchor mis-construction, gating that drops negative samples, small-sample per-anchor readings, within-generation rho passed off as cumulative rho, and deterministic recomputation passed off as independent reproduction — 8 new items.

**The one to remember**: this project has now had nine instances of "acceptance passed, but what was verified was something else". Any automated interpretation text must be mechanically checkable against the numbers on the same screen; directional assertions (single-step gradient sign) take priority over output-magnitude comparisons.