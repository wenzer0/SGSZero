# Evaluation protocol - stage 2 additional pitfalls (2026-11-07)

> Continues the earlier "six pitfalls" protocol note (kept with the stage-2 planning notes; not part of this folder). Those six came from the RL tuning period of 11/02-11/05;
> the eight below come from the M1b ten-round ablation and the M2 framework switch of 11/06-11/07.
>
> **Common theme**: it is not "measured inaccurately", it is "what was verified was not the thing we thought".
> This project has so far had nine instances of "acceptance passed but something else was verified"; this file records the last eight.

---

## Pitfall 7: cross-generation evaluation changes the deals, and adding pairs does not suppress it

**Symptom**: `eval_vs_rule(..., seed0 + gen, ...)`, while inside evaluation each deal is
`random.Random(seed * 10000 + pair)`. 5 generations = 5 completely different sets of deals.

**Measured**: 44.3 / 48.0 / 48.0 / 47.3 / 44.0 was read as "flat";
in reality deal-strength variance is mixed in between generations, so the trend criterion was never measured accurately.

**Why 600 pairs cannot save it**: going from 300 to 600 pairs only compresses binomial noise from +-5.7pt to +-4.0pt;
it cannot remove the systematic variance of "new deals every generation". Running 6000 pairs is the same.

**Fix**:
```
all generations + the eval-only baseline fix the same seed0
eval returns a per-pair win list (not an aggregate win rate)
the criterion becomes cross-generation pairing: paired diff of gen_k - gen_0 + CI, linear slope over 5 points
"rises with generation" only counts if the slope CI lower bound > 0
```
After the fix, measured: slope -0.23 +- 0.58 pt/generation, gen4-gen0 -1.3pt (inside the all-negative CI),
so "no gain" was clean this time.

---

## Pitfall 8: guardrail compared against itself -> tautologically true (the most thorough false pass in this project)

**Symptom A (rho self-comparison)**:
```python
for sel_logs, z in game_logs:
    ... opt.step()                      # this generation's training done
prev_net = copy.deepcopy(qnet)          # copied only AFTER training
qc = qnet(...); qp = prev_net(...)      # the same weights
rho = spearman_rho(qc, qp)              # necessarily 1.0000
```
62 states x 5 generations: rho was exactly 1.0000 every generation, not even the decimals moved - this is not "stable ranking", it is A compared with itself.
Fix: put `gen_start = deepcopy(qnet)` after the `for gen` loop and before any `opt.step()`.

**Symptom B (loss guardrail identity)**: `w = max(A,0) >= 0` and `CE >= 0` implies `loss = w*CE >= 0`,
which is a mathematical identity. `if mean_loss < 0: exit(4)` can never fire, so
"loss always positive OK" proves nothing about "no unbounded term slipped through".

**Symptom C (held-out fully masked)**: the early guardrail built only 1 state, and `legal_mask` had 1 only in the pass slot;
the other 24 slots were filled to the same constant by `masked_fill(..., -1e9)` - the 25-way ranking was pinned, so rho was identically 1.
Fix: at least 40 real decision states, constructed one by one via `compute_legal_mask`, reporting mean and minimum rho.

**Criterion**: any guardrail must first answer "under what circumstances would it fail". A guardrail that is always true or always false is no guardrail at all.

---

## Pitfall 9: sign flipped / objective unbounded below (same family, three occurrences)

| Version | Form | Actual behaviour |
|---|---|---|
| R1 | `(-z)*CE` | winning games push chosen down, losing games push chosen up = actively learning to lose (48% -> 10.7%) |
| R2 | `(+z)*CE` | direction right, but on lost games `-CE` is unbounded below; the positive side self-limits while the negative side presses harder -> all logits shift down systematically |
| Candidate formula | `-A*log(1-pi_a)` (A<0) | numerically verified: as pi->1 the loss -> -inf, and minimising it **raises** the action in lost games |

**Fix**: the bounded form for the negative side should be `A*log(1-pi_a)` (positive when A<0, lower bound 0, minimising lowers pi_a).

**Hard assertion (more reliable than any output-magnitude comparison)**:
```
single-step gradient sign: won game  d(loss)/d(q_chosen) < 0 (descent raises chosen)
                          lost game  > 0 (descent lowers chosen)
exit immediately on failure, do not look at the loss curve
```

**Criterion**: check two things about the objective first - direction (single-step gradient sign) and boundedness (numerically scan pi->1).
Do not judge training health by "loss is going down": when `-CE` is unbounded below the loss falls fictitiously while the model collapses.

---

## Pitfall 10: anchor mis-construction -> the opponent dismantles itself, misread as "the policy got stronger"

**Symptom**: among the three anchors, the `v6` / `gen` anchors took a **QNet trained only on the landlord perspective** and used it to play farmers
(`[SELF]` becomes a farmer inside `_snapshot(game, p)`). Per-anchor win rates showed v6/gen rising from 64% to 79% while the
rule anchor stayed flat, which was read as "the policy gets stronger on weak anchors = self-cloning confirmed".

**Measured (300 same-deal zero-training check)**:
```
A: v6 anchor as farmer vs rule landlord   farmer win 31.3% +- 5.2
B: rule AI as farmer vs rule landlord     farmer win 53.3% +- 5.6
A-B = -22.0pt, CI [-29.7, -14.3] significant
```
**The truth is that the farmer anchor was dismantling itself, not that the policy got stronger.** The whole set of "per-anchor win rates" is void.

**Criterion**: before using any "opponent pool / strength gradient", run an anchor-validity A/B test
(the anchor as opponent vs a stable baseline opponent, 300 same-deal games). A difference >10pt means the anchor is invalid.

**Related lesson**: the only strength knob of `RuleAI`, `aggression`, only takes effect in the single response branch where `need=='sha'`,
so its reach is extremely narrow. Statements such as "the three-anchor gradient is preserved" do not hold before the gradient is measured to exist.

---

## Pitfall 11: gating drops negative samples + a global baseline mixes anchors

**Symptom**:
```python
z = +-1
b = statistics.mean(zs)          # global, not per anchor
w = max(z - b, 0)                # entire lost games discarded
if w <= 0: return None, 0
```
- all won games get **exactly the same** weight (`1-b`), so winning against a hard anchor teaches as much as winning against a soft anchor
- only 65-88 of 200 games per generation enter the gradient (single-anchor measurement), and each game carries just 1 bit of win/loss information
- `b` drifts with win rate: +0.25 -> -0.35, won-game weight 0.75 -> 1.35, forming a
  degenerate positive feedback loop "win rate down -> b down -> w up -> stronger gradient -> win rate down"
- when the three anchors differ hugely (rule ~43%, v6 ~79%, gen ~72%), the global `b` biases the gradient toward weak anchors

**What item 4 should have measured is "effective sample size + per-anchor breakdown", not "return variance"** -
with `z` discrete at +-1 and constant won-game weights, there is almost no return variance to talk about under this gate.

**Fix direction**: per-anchor baseline (`b_k` = mean z within that anchor), zero hand-written shaping;
or let the lost-game signal return in a bounded form.

---

## Pitfall 12: small-sample per-anchor readings treated as trends

**Symptom**: 200 games per generation split across three anchors, about 67 games per anchor. The binomial CI at 67 games is about **+-12pt**.

```
rule  43.3 -> 50.7 -> 36.4    (down 7pt, within noise)
v6    64.2 -> 78.8 -> 79.1    (up 15pt, barely outside a single cell, still unstable across two)
gen   60.6 -> 64.2 -> 71.6    (up 11pt, within noise)
```

Using this as a "key interpretive input" to conclude "self-cloning confirmed" is severely underpowered.

**Criterion**: per-anchor win rate needs N >= 300 per cell (evaluation measure, argmax, same deals with fixed seed),
and both N and CI must be reported (both required). Training-game per-anchor is not the same as evaluation-game per-anchor (the former carries epsilon exploration and online weights).

---

## Pitfall 13: within-generation rho masquerading as cumulative rho

**Symptom**: the guardrail rho compares `gen_start` (start of this generation) against the end of the generation, **re-stored every generation**.
Each of the 5 generations has rho about 0.9992, which is not the rho of gen4 against gen0; small changes accumulate.

**Logical self-check**: if the argmax ranking really never changed in a single generation, deployment behaviour would not change either,
and the win rate could not drop 8.5pt with an all-negative CI. Only one of the two can hold - when such a contradiction appears,
suspect the measurement first, do not build a theory first.

**Criterion**: report the guardrail (within-generation rho) separately from the policy measurement (cumulative rho, gen_k vs gen0),
annotating what each compares. A guardrail only prevents divergence; it is not evidence of validity.

---

## Pitfall 14: deterministic recomputation masquerading as independent reproduction

**Symptom**: after fixing the `pickC` random seed, two "independent full" logs were byte-identical
(`collect=2053 snap=1979 trials=183`, even `pickC` the same) -
that is deterministic recomputation, not independent reproduction. Fixing the drift source is correct, but once fixed, running it ten thousand times necessarily gives the same answer.

**Same family**: A/A at 100% only verifies determinism within the same copy of the code; it cannot verify cross-version correctness
(the A/A 100% run on 11/05 verified a bad policy that "always plays the first card").

**Protocol fix**:
```
"independent across runs" requires a different set of states or a different seed set, not a deterministic rerun of the same batch
proxy-quantity conclusions must be reconciled against whole-game paired results from the same control; on conflict, whole-game pairing wins
```

---

## Summary: the three new pre-checks

In addition to the three in the earlier standard protocol note (not part of this folder), after changing a training objective or a guardrail, add:

1. **Single-step gradient sign assertion** (raise won, lower lost, exit on failure) - priority above any output-magnitude comparison
2. **Boundedness numerical scan** (both ends, pi->0 / pi->1; the loss must not tend to +-inf)
3. **Guardrail falsifiability check** (answer "under what circumstances would it fire"; always-true or always-false is invalid)

**Plus one meta-rule**: any automated interpretation text must be mechanically checkable against the numbers on the same screen.
This project three times had a script print "not a pure penalty, there is positive room" while the actual values were `max=0.000 / mean=-0.022`,
and print "single-class collapse" while the reality was mixed candidate counts - automated conclusion branches should report numbers only, with no directional action suggestions.

---

*Sources: R3 sections 17-27, code reviews of `m2_min.py` / `diag_anchor_validity.py` /
`diag_counterfactual_signal.py`, and the raw logs of each round under `data_rl/`.*