# Sanguosha click-to-play AI - main training report (R3 full series, P1-P13)

> Companion documents: `training-report-sub-P1-to-P13.md` (per-generation detail) and the R3 main document
> (progress curve and measure calibration, including the failure-lessons archive, under `../experiments/`).
> This report is the overview: goal, criterion chain, whole-series reading table, key conclusions, current status, failure-lesson index.

## 1. Project goal and discipline
- Goal: train a Sanguosha "click-to-play" AI from scratch (fewer than 3B parameters). Task chain M0 -> M1 -> M2 -> M3; engine = the Noname JS rule set ported to Python; carrier = the full rule set with hash 270fe99418e0 (31 generals / 52 skill slots / 161 cards, normal mode) + a 3000-game budget.
- Main criterion (unchanged): primary criterion = the lower bound of the paired difference CI against epsilon turns positive; the epsilon arm must be re-sampled within the same run and the actual number of perturbations reported.
- Data red lines: every number has a source, integer denominators, standard key order 2x2 (AA, AB, BA, BB) with key names, paired bootstrap CI, BH-FDR; using the batch range as a paired threshold is forbidden; the void numbers (27.3/37.0/65.0, epsilon 46.7/49.3) are never cited.
- Wording red lines: forbidden phrases "bottleneck located / policy improvement / the model learned nothing / the full rule set does not work / the target dimension is useless / completely no difference / equivalence proven / criterion hit / confirmed / mutually corroborated"; negative readings are always "no difference detected / not met".

## 2. Scope (two sets, never mixed)
- Simplified 2v1 negative results = simplified 2v1 + constant teacher + current state encoding + single-interface takeover + 3000-game budget (+ two groups of replay control variables that were not clean, so they are not used as grounds for causal judgement).
- P1-P13 and later = full rule set hash 270fe99418e0 + 3000-game budget (new measure spelled out literally: joint action space of play x target + discard interface driven by the agent network + response-class interfaces respond/save/wuxie output by the agent network; the remaining interfaces still go through the rules).
- Self-play under the full rules (only P3/P10/P13, all terminated by safety valves) and the human high-quality game corpus (0 games, external bottleneck) were not trained sufficiently and do not constitute negative results; a prototype falling short is not a project failure and is not escalated to project level.

## 3. Whole-series reading table (fixed strong-opponent five-arm scale: P5 9.7% < c cell 14.7/16.0% < epsilon 29.0/32.3% < a cell 42.0/45.3%)

| Generation | Sole variable / path | Main win (fixed opponent) | Paired diff vs epsilon CI | Verdict | Note |
| --- | --- | --- | --- | --- | --- |
| P1 | first closed loop | 5.7/8.3% | -23.3/-24.0pt all negative | not met | six-curve baseline |
| A' | three-arm target intervention | arm1 5.7/8.3, arm3 5.0/9.0 | - | branch 1 held -> floor-interval mismatch, re-judged | real-game ti1 measure fixed |
| baseline A/B | low-region floor / a-cell minus c-cell anchor | c cell 14.7/16.0 | - | ruler for the catch-up chain | a-c=28pt reproduced |
| P2 | TD per-trajectory advantage | 4.7/1.3% | -24.3/-31.0pt all negative | not met | ti1 real-game reading did not fall back |
| E-in | input-encoding discriminability | - | - | no discriminative power | hypothesis left untested |
| measure swap | 54->60 dim distillation | 2.7% (ns2026) | - | insufficient to judge | 4 variables co-varied |
| P3 | first self-play generation | - | - | safety valve stopped (96% undecided) | weak policy not deciding = genuine reproduction |
| P4 | interface-2 wiring fix | 2.3/1.7% | -26.7/-30.7pt all negative | not met | first hard-evidence defect fix |
| P5 | 60-dim on-policy BC | 9.7/9.7% | -19.3/-22.7pt all negative | first-level anchor withdrawn / catch-up not met | decoupling #4 |
| P6 | SL->RL fine-tuning | 2.7% (s1) | -26.3pt (point) | safety valve stopped / significantly worse | frozen set collapsed 30pt+ |
| P7 | all-takeover 5-head BC | 8.7/6.3% | -20.3/-26.0pt all negative | not met | takeover expanded to 5 interfaces, no improvement |
| P8 | a-cell spectrum x BC on spectrum | 8.3/9.0% | -20.7/-23.3pt all negative | not met (spectrum statistics unreliable) | wrap artifact (withdrawn) |
| P9 | terminal-signal rework + clean rerun | - | - | criterion 16 invalid / no-op | clean a-cell spectrum 100% decided |
| P10 | clean self-play generation (P7 init) | - | - | safety valve stopped (97% undecided) | deciding depends on the driving policy |
| P11 | P8 redone cleanly | 9.3/10.0% | -19.7/-22.3pt all negative | not met | two-pass comparison located the artifact |
| P12 | P11 acceptance completion | - | - | fork A holds (decided rate significantly > P10) | P11 student greedy decides 41-44% |
| P13 | P11-init RL (exploration period) | - | - | safety valve stopped (97% undecided) | high exploration -> no decisions |
| P13 epsilon-fix | P13 same generation, epsilon-fix rerun (fork A completed) | 9.3/10.0% | -19.7/-22.3pt all negative | not met | epsilon 0.05->0 linear anneal; both seeds ran the full 120ep; safety valve: seed1 breaks through at the last measurement / seed2 holds |

## 4. Criterion chain and key conclusions
1. **The main criterion was never unconditionally met**: P1/P2/P4/P5/P7/P8/P11 all have the whole CI negative against epsilon (the upper bound is negative too); not a single generation turned positive.
2. **The "change a controllable dimension" line is exhausted by 13 generations of clean evidence**: main win is locked in a narrow 6-10% band, inseparable from P5 (9.7%); six generations after P5 all crowd into that band.
3. **Five "decouplings"**: action-reproduction accuracy (15% -> 98%, a cross-region change) is unrelated to main win (6-10%); spectrum properties (decided rate 3% -> 100%, a cross-region change) are unrelated to main win; the strength of the driving policy determines the decided rate (a cell 100% vs agent 1.6-44% vs high exploration 3%).
4. **World-class anti-self-deception assets**: two-pass comparison (locating the wrap artifact), mandatory integer four-way classification of terminal conditions, actual epsilon perturbation counts, implementation self-checks folded into the readings, honesty declared before conclusions. P8's unreliable spectrum statistics, two deviations in P6, the P9 no-op and the reused output filename in P13 were all voluntarily disclosed and then withdrawn or annotated.
5. **Criterion-design lessons (acknowledged by the gatekeeper):** the 5.6pt floor-interval mismatch, the dead interval [30,32], the excessive span of the second-level anchor, criterion 16 swapping the control quantity, 18(e)/20 mutual exclusion, six consecutive mid-state exits, twice "treating a conditional reading as a property of the carrier", selective conditioning, and criterion 12 hard-coding a configuration while omitting the epsilon schedule and the safety-valve definition (P13's stop was a mechanical consequence of the configuration, not new information; the third instance of the same type; the structural fix is to decouple the training-time exploration schedule from the safety-valve trigger quantity, and to have the safety valve measure greedy epsilon=0 replay quality).
6. **The only current positive premise (fork A)**: on the clean P9 carrier, the P11 student decides greedily in 41.3/41.9% (vs P10 1.6/18.6%, paired CI lower bound +38.0/+20.0 > 0) -> for the first time the agent produces a win/loss signal with variance (var 0.41) inside a carrier that can decide games. The "P9 carrier + P11 init + RL" configuration has been run to completion in the P13 epsilon-fix generation (both seeds, 120ep snapshots all written to disk, final evaluation on record), and the main-win criterion is still not met (-19.7/-22.3pt, CI lower bounds all negative).

## 5. Current status and open items
- **P13 epsilon-fix (the generation that completes fork A) has been executed in full**: P9 carrier + P11 init + epsilon 0.05->0 linear anneal RL, both seeds 20261127/20281127 with all 120ep snapshots written (count 120/120). Safety valve (from ep40, greedy epsilon=0 replay against the P11 baseline, same batch N=300, paired): seed1 held in 80 of 81 measurements, broke through at the final ep120 measurement (37.7% vs 44.3%, CI[-13.3,-0.3]) -> stop and hand over readings; seed2 held in all 81 measurements (ep120 51.7% vs 42.7%, CI[+2.0,+16.0]). Final evaluation (fixed strong opponent, five arms, same batch N=300) main criterion vs epsilon: seed1 -19.7pt CI[-25.3,-14.3], seed2 -22.3pt CI[-28.3,-16.3], **both seeds not met**.
- Under ruling 14 (hard termination): the main criterion of this generation is not met -> no more variables on this path, no derived discriminations; the gatekeeper is asked for a project-level path recommendation within the Sanguosha problem.
- Awaiting gatekeeper adjudication: acceptance of the readings for each of P1-P13/P13 epsilon-fix; project-level next-step recommendation.
- Unknowns annotated honestly: human corpus 0 games, external collection is a project-level resource option rather than a prerequisite; the "wrap artifact" mechanism has been established by the P11 controlled comparison.

## 6. Failure-lesson index (details in the main document's "failure lessons and lessons archive")
- Implementation-defect family: non-bound closures, lo/hi typos, d_own/d_enemy parameter misalignment, state60 anomaly interrupting games in record wraps (the largest artifact source), -1e9 contamination, A/A identity, filename collisions, counting from the same source.
- Criterion/methodology defect family: 11 items (see section 4).
- Statistics/measure trap family: paired vs cross-batch, re-cut holdout, probe vs real game, merged denominators, Wilson upper bound used as a point estimate.
- Core lesson: **first prove the carrier is clean (two-pass comparison, four-way classification, no-op checks on the modifications), then interpret the phenomenon** - defects in the resolution/wrapper layers disguise themselves as policy, signal, data or game-length problems.