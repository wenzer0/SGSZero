# Documentation Index

> [中文](README.md) | **English**

> This repository publishes the **research process and conclusions**. Training and evaluation code will be added once the training objective is settled and the deployment consistency check passes.
> A fresh `clone` **cannot run training** today — this is known, see the note at the end.

**Read these first:**

| Document | Why first |
|---|---|
| [P119–P126 Gauge calibration / Q1 signal / real-engine engineering](results/训练结果-P119至P126-尺子校准与真引擎工程.md) | **Latest entry (2026-11-29)**: binglin gauge contamination (round-3 "landlord alive = win", 31/120), all seven variables on the Python carrier exhausted with no direction detected (clean evidence: Rule−actor +29.2pt), Q1 data supervision signal positive (0.456 vs 0.277, necessary but not sufficient), CDP engineering gate passed, real-engine same-carrier baseline 0.619 with a completion-rate defect. Strictly separate the Python carrier from the real engine; never compare win rates across carriers |
| [P101–P106 Q2 signal probe closed out](results/训练结果-P101至P106-Q2信号探针收口.md) | **2026-11-26**: four carriers, no "policy choice → win/loss" signal detected under Q2, each with a strict scope; P106 with all three DouZero ingredients showed loss decreasing while win rate did not rise → representation hypothesis ruled out. **Not detected ≠ absent**; this is not a project failure |
| [P53–P112 Real-engine environment reachability](results/训练结果-P53至P112-真引擎环境可达性.md) | **2026-11-23**: headless driving of the real engine, Q1 interface card-level causality 0.89, paired sampling feasible, negative result under candidate head/tail perturbation; this entry states explicitly that Q2 learnability was still untested at that time |
| [Conclusion revisions and goal statement](results/结论修订与目标说明.md) | **Section 11 (2026-11-17) is latest**: all `legacy` absolute win rates void, `legal` re-anchored, status table corrected, `P48` imitation gap retracted; Section 10 is the 11-13 status correction; Sections 1–9 kept as originally written |
| [P16–P52 Action-space expansion and target dimension](results/训练结果-P16至P52-动作空间扩展与目标维度.md) | **Most recent of its series**: single-target card with multi-target settlement defect (−25.3pt), target selection as a 23.1pt lever, five recurrences of empty arms, slot misalignment, CV gate retraction, 12 new pitfalls |
| [M4 Training-side acceptance rig and direction re-estimation](results/训练结果-M4-训练侧验收床与方向重估.md) | Gauge positive control, Connect-4 pipeline checkup, supervision-path sanity, the "designer writes answers for branch-free positions" meta-pattern, 10 new pitfalls, direction retraction |
| [M3 Collapse layer and signal-density diagnostic chain](results/训练结果-M3-折叠层与信号密度诊断链.md) | Full decision chain of the M3 entry: collapse layer, two long runs, 35,000-game anchor, diagnostic chain, 13 new pitfalls |
| [Evaluation protocol — standard](protocol/评估协议-标准.md) | The basis of every win-rate number; six mandatory reports |
| [Evaluation protocol — six pitfalls](protocol/评估协议-六个陷阱.md) | The six pitfalls of 11/02–11/05 |
| [Evaluation protocol — stage-2 supplementary pitfalls](protocol/评估协议-阶段2补充陷阱.md) | The eight pitfalls of 11/06–11/07 (cross-generation card swap, guardrail self-comparison, sign/unbounded, anchor construction misalignment, gating dropping negative samples, etc.); required reading before changing the training objective |

---

## By purpose

### Results (chronological, kept as written, not retro-edited)

| Document | Content |
|---|---|
| [Stage 1 final characterisation](results/训练结果-阶段1-最终定性.md) | Four-trend experiment, four exclusions, characterisation of argmax collapse |
| [Stage 1 conclusion](results/阶段1-结论-argmax塌陷.md) | Full reasoning chain and figures |
| [Stage 2 RL iteration log](results/训练结果-阶段2-RL迭代日志.md) | Purpose, root cause and outcome of each v1→v6 iteration |
| [Stage 2 pass-action R2 full record](results/训练结果-阶段2-pass动作-R2-完整记录.md) | Full pass-verification process (+7.3pt paired, significant) |
| [Stage 2 progress curve and gauge calibration R3](results/训练结果-阶段2-进步曲线与尺子校准-R3.md) | Final curve under the unified argmax basis + **Sections 17–27: M1b ten-round ablation, M1 interface screening, M2 framework switch and the implementation-defect sequence** |
| [M3 Collapse layer and signal-density diagnostic chain](results/训练结果-M3-折叠层与信号密度诊断链.md) | **Standalone entry · full chain**: three same-root audits and candidate-side audit, collapse layer, two 100k-game runs with three early stops, 35,000-game counterfactual main gauge, diagnostics A/B and follow-up, interface census, three-step environment pre-study, **Section 7: 13 pitfalls**; **Section 10: v3 counterfactual rerun with three-layer injection defect, final wording, 6 more pitfalls** (the "switch carrier direction" in that section was corrected and retracted by Section 10) |
| [M4 Training-side acceptance rig and direction re-estimation](results/训练结果-M4-训练侧验收床与方向重估.md) | **2026-11-13**: lever upper bound void, zero-distribution calibration, admission-threshold script, Connect-4 positive control and end-to-end acceptance, capability decomposition S/R, minimal sanity check, rig closed, **direction correction (switch of research object retracted / full ruleset untested)**, 10 new pitfalls (43 cumulative) |
| [P16–P52 Action-space expansion and target dimension](results/训练结果-P16至P52-动作空间扩展与目标维度.md) | **2026-11-15 ~ 11-17**: representation 60→451→459→624, true composition of 45 slots (33 are deterministic masks), **single-target card multi-target settlement defect**, 5 target-selection arms (`L3` −20.1 / `L4` +3.0), five recurrences of empty arms, slot misalignment, `P48` imitation gap retracted, **12 new pitfalls (55 cumulative)** |
| [P101–P106 Q2 signal probe closed out](results/训练结果-P101至P106-Q2信号探针收口.md) | **2026-11-24 ~ 11-26**: Q2 probed head-on to closure on a Python simplified Dou Dizhu carrier — linear probe / MLP self-play / GRU representation / 500k-game scale / value diagnostics / V-greedy / decisive DouZero three-ingredient training; **unified conclusion across four carriers: "learned to predict return, did not learn to control actions"**, P106 loss −0.055 with no win-rate gain, representation hypothesis ruled out; **~23 new pitfalls (~98 cumulative)** |
| [P53–P112 Real-engine environment reachability](results/训练结果-P53至P112-真引擎环境可达性.md) | **2026-11-18 ~ 11-23**: headless CDP driving of the real Noname engine (no port, no rewrite), L0 throughput and gym, online-play line and same-game dual-seat line both stopped with scope, **Q1 interface dual-arm verification (control-arm baseline holds + causal-arm hit rate 0.89)**, fixed-seed paired sampling, **negative result under candidate head/tail perturbation (non-tie 1/56, cross-class 0/30)**, three-layer conclusion (reachability holds / signal existence weak evidence / direction learnability untested), **~20 new pitfalls (~75 cumulative)** |
| [P119–P126 Gauge calibration / Q1 signal / real-engine engineering](results/训练结果-P119至P126-尺子校准与真引擎工程.md) | **2026-11-28 ~ 11-29**: binglin round-3 forced-win gauge contamination and normal re-anchoring, four-tier scoped negative results (opponent curriculum / shaping / oracle / P106-normal), clean evidence Rule−actor +29.2pt (carrier has room), Q1 data state→AI choice predictable (k=50, 0.456 vs 0.277, necessary but not sufficient), BC+RL engineering interrupted, CDP stability gate passed, real-engine same-carrier RuleAI baseline 0.619 (completion-rate defect, provisional), **claims 131–135** |

> The directional judgement at the end of R3 has been revised; see Sections 2 and 7 of "Conclusion revisions and goal statement". M2/M3 status follows Section 8.
> Result documents are preserved in chronological order and not retro-edited; later revisions are always added as separate notes.

### Evaluation protocol

- [Six pitfalls](protocol/评估协议-六个陷阱.md) (6 items)
- [Stage-2 supplementary pitfalls](protocol/评估协议-阶段2补充陷阱.md) (8 items)
- [M3 result document, Section 7](results/训练结果-M3-折叠层与信号密度诊断链.md) (13 new: cross-head denominator, trend without absolute lower bound, point estimate posing as CI upper bound, noise labels from 3 rollouts, etc.)
- [P16–P52 result document, Section 9](results/训练结果-P16至P52-动作空间扩展与目标维度.md) (12 new: empty arm with zero change rate, `logits>0` used as threshold, labels computed after the game, slice missing offset, column permutation as shuffle, `N=300` used for dual-seed argument, slot misalignment, MSE fitting one-hot, etc.)
- [P101–P106 result document, Section 2](results/训练结果-P101至P106-Q2信号探针收口.md) (~23 new: `not measured ≠ unmeasurable`, same-initialisation baseline, all four paired cells must be persisted, per-ckpt eval persisted separately, completion rate ≠ usable signal rate ≠ decision difference rate, cutting action space for done, argmax tie-break artefact, shared rng contaminating pairs, hand-computed pre-aggregation is not an artefact, log same-source, etc.)
- [P53–P112 result document, Section 7](results/训练结果-P53至P112-真引擎环境可达性.md) (~20 new: 2-step empty game posing as a full game, log same-source cross-contamination, `reason=-` is a success branch, `reason=ok` fallback label, hand-computed matrix posing as an artefact, cutting action space for done, empty auto control, candN=1 degenerate pairing, hand-order projection treated as policy action, relying on repeated runs instead of non-ties, etc.)
- [Standard v1](protocol/评估协议-标准.md)
- [Deployment consistency checklist](部署一致性检查清单.md)

### Figures

| File | Purpose |
|---|---|
| `figures/architecture.pdf` / `.png` | Training/deployment dual-head architecture (paper Fig. 1, PDF for LaTeX) |
| `figures/argmax_collapse.png` / `.csv` | Four trends (paper Fig. 2) |
| `figures/plot_arch.py` / `plot_argmax.py` | Plotting scripts, reproducible |

### English documents

The eight documents below are in English. The first four correspond to the Chinese documents above; the last four have no Chinese counterpart.

| English document | Chinese counterpart | Content |
|---|---|---|
| [deployment-consistency-checklist.md](deployment-consistency-checklist.md) | [Deployment consistency checklist](部署一致性检查清单.md) | 10-minute pre-deployment checklist, 8 items |
| [evaluation-protocol-stage2-pitfalls.md](evaluation-protocol-stage2-pitfalls.md) | [Stage-2 supplementary pitfalls](protocol/评估协议-阶段2补充陷阱.md) | The eight stage-2 pitfalls |
| [stage1-conclusion-argmax-collapse.md](stage1-conclusion-argmax-collapse.md) | [Stage 1 conclusion](results/阶段1-结论-argmax塌陷.md) | Full stage-1 reasoning chain |
| [conclusion-revisions-and-goals.md](conclusion-revisions-and-goals.md) | [Conclusion revisions and goal statement](results/结论修订与目标说明.md) | Revisions and goals (English covers the first 7.5 sections; the Chinese version also has Sections 8–15) |
| [training-report-main.md](training-report-main.md) | — | R3 series P1–P13 main report: objective, criteria chain, reading tables, key conclusions |
| [training-report-sub-P1-to-P13.md](training-report-sub-P1-to-P13.md) | — | P1–P13 per-generation detail: configuration, readings, verdicts, defects and lessons |
| [skill-type-abstraction-design.md](skill-type-abstraction-design.md) | — | Skill-type abstraction design (concept stage, not implemented) |
| [engine-can-use-completeness.md](engine-can-use-completeness.md) | — | Engine `can_use` completeness table (action-space consistency audit) |

### Design and technical references (early)

- [Small-model self-play training plan for Sanguosha](三国杀小模型自对弈训练方案.md)
- [Engineering implementation design for Sanguosha self-play](三国杀自对弈工程落地设计.md)

### Paper

- `paper/main.tex` / `main.pdf` — **v1** (task A + LUPI, 80.9%, published)
- `paper/v2-methods-outline.md` — **current v2 skeleton** (updated 2026-11-10, methodology mainline, body not yet written)
- `paper/v2-outline.md` — **historical skeleton of 2026-11-02, marked obsolete**; method section and narrative conclusions are both outdated

> The main contributions of v2 have expanded to four: "phenomenon decomposition + reproducible
> evaluation protocol + architecture-level negative result + equivalence-candidate collapse and
> signal-density diagnostic chain", no longer "discover collapse → fix with RL".
> See Section 0 of v2-methods-outline.md and Section 10.4 of the conclusion revisions.
> **What can be produced now is a methodology / negative-result paper**, and the scope of every
> negative result must be stated as "simplified 2v1 carrier"; it is **forbidden** to write
> "Sanguosha AI cannot be done" or "the Sanguosha environment has no strategy space".
> A positive-result paper on "training a stronger AI" requires readings from project-level
> attempts (full ruleset / human game records / self-play under the full ruleset).

---

## Reading order

```
Newcomer        → Conclusion revisions §10 (direction correction) → M4 §8, §10 → M3 §10 → six pitfalls → R3
Reproduce eval  → Evaluation protocol standard → both pitfall docs → M3 §7, §10.5 → M4 §9 (basis statement)
Continue work   → Conclusion revisions §10.3 (three routes within the topic) → M4 §7 (two hard constraints)
Write paper     → v2-methods-outline.md §0 (positioning) → Conclusion revisions §10.4 (narrative boundary)
```

---

## Repository contents

```
✓ engine/    Headless driving layer for the Noname rules engine (96 files, no port, no rewrite)
✓ src/       Tokenizer / training / evaluation code (343 files)
✓ docs/      Plans, protocols, results and figures
✗ checkpoint Weights not published
```

**Checkpoints will be released once the deployment consistency check passes.** The next tier brings the full ruleset in within the Sanguosha topic.

---

## Current status

| Stage | Status and readings |
|---|---|
| M2, M3 tier one, "change signal source" | Closed out; the 100k-game series stopped and will not be resumed; "change signal source" void due to a three-layer injection defect (the M3 tier-one main gauge is unaffected); the M4 training-side acceptance rig has been closed |
| P16–P52 action-space expansion and "whom to target" dimension | All `legacy` absolute win rates void (single-target card with multi-target settlement, −25.3pt); `legal` re-anchored (`prior 37.1/35.4`, `BC+A1+L1 40.4/38.2`); target selection is the only large lever measured (span 23.1pt, `L3` −20.1 / `L4` +3.0), net learning gain still 0 (`+0.70/+0.80`, CI includes 0) |
| P53–P112 real-engine reachability | Q1 achieved: policy action submission plus full games, card-level causal hit rate 0.89, fixed-seed paired sampling feasible; the online-play line and same-game dual-seat line both stopped with scope; return shows no direction under candidate head/tail perturbation (non-tie 1/56, cross-class 0/30; this negative result holds only under that perturbation). Three layers kept strictly separate: reachability holds / signal existence only weak evidence / direction learnability untested at the time |
| P101–P106 Q2 signal probe | On a Python simplified Dou Dizhu carrier, none of the four carriers (linear / MLP / GRU / DouZero three ingredients at 100k games) showed a "policy choice → win/loss" signal; unified reading "learned to predict return, did not learn to control actions", P106 loss fell while win rate did not rise → representation hypothesis ruled out. Not detected ≠ absent; not extrapolated to the real engine or to Sanguosha learnability; not a project failure |
| P119–P126 gauge calibration | The binglin rule "round-3 landlord alive = win" forced the verdict in 31/120 = 25.8% of games; after switching to normal the baseline was still 0.200 → "the low baseline is entirely a gauge problem" is refuted; all seven variable families on the Python carrier were exhausted with no direction detected, and clean pairing shows rule policy dominating the trained actor by **+29.2pt (p=3.11e-08)** → the carrier has strategy space, the bottleneck is learning / data |
| Q1 supervision signal (positive, necessary but not sufficient) | Over 153k real-engine decisions, "state → engine AI choice" is predictable (0.456 vs 0.277, k=50), but this is only fitting the teacher's behaviour; the pure-BC ceiling equals the teacher |
| Real-engine engineering | CDP stability gate passed (start 1.0 / completion 0.90 / 0 crashes); the same-carrier RuleAI baseline 0.619 carries a completion-rate defect (0.700<0.85) and is provisional only; P127 is the last bounded gate and has produced no readings |

**No policy stronger than the rule-based one has been trained in the real engine** (the real engine's full ruleset has never been trained). The research topic is Sanguosha AI; the full ruleset / human game records / self-play under the full ruleset have not been validly trained, which does not constitute a negative result. See [Conclusion revisions §11](results/结论修订与目标说明.md), [P16–P52](results/训练结果-P16至P52-动作空间扩展与目标维度.md), [P53–P112](results/训练结果-P53至P112-真引擎环境可达性.md), [P101–P106](results/训练结果-P101至P106-Q2信号探针收口.md) and [P119–P126](results/训练结果-P119至P126-尺子校准与真引擎工程.md).
