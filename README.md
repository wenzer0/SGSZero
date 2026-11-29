# SGSZero

A Sanguosha agent trained from scratch. 1.76M parameters, CPU inference in milliseconds, **80.9%** accuracy on play/pass decisions.

**English** | [中文](README.zh-CN.md)

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.23828678.svg)](https://doi.org/10.5281/zenodo.23828678)

| | |
|---|---|
| **Task** | Play or pass, at the play phase |
| **Accuracy** | **80.9%** (majority baseline 74.4%) |
| **Model** | 1,760,527 parameters / 6.72 MB |
| **Inference** | CPU, milliseconds, no GPU required |
| **Training** | 40 epochs / 70 s / a single RTX 4060 |
| **Data** | 13,536 self-collected games, zero human labels |

[Preprint](https://doi.org/10.5281/zenodo.23828678) · [PDF](paper/main.pdf) · [Reproduce](#reproduce)

---

## Why

Sanguosha has several hundred hero skills, chained effect resolution, and hidden hands — among the more complex card games — yet no open decision-making agent exists for it.

The name is a nod to [DouZero](https://github.com/kwai/DouZero): zero human data for DouDizhu. This time it is Sanguosha.

## What this is

A pipeline from collection to deployment:

1. **Collect** — `scripts/bot.js` injects into [Noname](https://github.com/libnoname/noname), letting its built-in rule engine (10,966 lines of hand-written rules) play itself, logging every (state, decision) pair.
2. **Train** — each state becomes a 561-token sequence, fed to a 3-layer Transformer that learns "should I play a card here?"
3. **Distill** — the rule engine scores every card in hand. Players cannot see those scores, but training uses them to supervise an auxiliary head that is discarded before deployment.
4. **Deploy** — 1.76M parameters, millisecond inference on CPU.

## Status

| Stage | Result |
|---|---|
| v1 — SFT + LUPI | **80.9%** play/pass accuracy ([preprint](https://doi.org/10.5281/zenodo.23828678)) |
| Stage 1 — diagnosis | **Argmax collapse**: a supervised top-1 policy wins only 44% of games; sampling from a candidate set recovers 62–66%. **⚠️ 44% / 66% is a 11-01 old-caliber figure (100 games each, mixed paths, median rounds not fully logged), not yet re-measured under this repo's protocol — must not be cited as a core conclusion.** See [§6/§7.4](docs/results/结论修订与目标说明.md) |
| Stage 2 — DQN RL | v6 **48.0%** vs a hand-written rule AI's 46.7% |
| M1b — discard ablation | **Architectural negative result**, closed: three root causes + three reusable assets |
| M1 — interface screening | Per-interface single-variable route falsified; **goal kept**, implementation moved to be an M2 precondition |
| M2 — closed | MC return + minimal self-play loop; **training-level negative result** (exit criterion not met; the four-layer defect sequence is documented) |
| M3 — closed | Equivalent-candidate folding + two 100k-game runs; **one-stage negative result** (below) |
| M4 — closed | Training-side test bed: positive control for the ruler, Connect-4 pipeline check → **methodology / diagnostics document**, [M4 results](docs/results/训练结果-M4-训练侧验收床与方向重估.md) |
| P16–P52 — action space | **`legacy` absolute win rates void** (single-target cards could resolve on multiple targets: −25.3pt); `legal` re-anchor in place; **target selection is the one large lever found** (span 23.1pt, `L3` −20.1 / `L4` +3.0); 5 no-op arms caught → [P16–P52 results](docs/results/训练结果-P16至P52-动作空间扩展与目标维度.md) |
| P53–P112 — real engine, environment reachability | Headless CDP control of the real 无名杀 engine (not ported / not rewritten). **Q1 (environment reachability) established**: policy action submission + full-game rollout via `chooseToUse` creation-time hook, card-level causal hit rate **0.89** (per-game mean 0.85, random baseline ≈1/\|hand\|); paired sampling works under fixed-seed reproduction. **Not Q2**: whether learning yields a directional signal on the full rules is **still unmeasured**. Scoped negative result: candidate-first/last (hand-order) perturbation gives no return direction (non-tie 1/56, cross-type 0/30) — confined to that perturbation. Same-game dual-seat control closed on this engine/route → [P53–P112 results](docs/results/训练结果-P53至P112-真引擎环境可达性.md) |
| P101–P106 — Q2 signal probe, closed | **Q2 (signal learnability) probed and not detected**, never "proven absent": four independent carriers from linear probe to full DouZero-style self-play (complete token-sequence LSTM + DMC + 100k games) all fail to turn action changes into win/loss differences. P106 is the decisive one: loss clearly drops (−0.055) yet win rate stays 0.142–0.150, below the 0.175 random init — **representation hypothesis excluded**. Scoped to the Python simplified Doudizhu carrier; no inference to the real engine or to Sanguosha learnability → [P101–P106 results](docs/results/训练结果-P101至P106-Q2信号探针收口.md) |
| P119–P126 — ruler calibration + Q1 signal + real-engine engineering | **Ruler fix**: `binglin` mode force-awards the landlord win at round ≥3 (31/120 = 25.8% of games decided by rule, not play); `normal` is the clean ruler, but its baseline stays 0.200 — the "low baseline was all ruler" hypothesis is refuted. **Python carrier exhausted**: opponent curriculum / potential shaping / oracle bound / DouZero-three-elements-on-normal all fail to detect a direction; a clean paired check shows the rule policy beats the trained actor by **+29.2pt (p=3.11e-08)** on the same opponent — the carrier *has* strategy space; the bottleneck is learning/data. **Q1 data signal (positive, necessary-not-sufficient)**: on 153k real-engine decisions, state → engine-AI choice is predictable (0.456 vs 0.277 majority, k=50) — fitting the teacher's behavior, **not** a strong policy. **Real-engine engineering**: CDP stability gate passed (start 1.0 / completion 0.90 / 0 crashes); same-carrier RuleAI baseline 0.619 with a completion-rate defect (0.700 < 0.85), used only as a **provisional** reference. No cross-carrier win-rate comparison → [P119–P126 results](docs/results/训练结果-P119至P126-尺子校准与真引擎工程.md) |
| Next stage | **Continue within Sanguosha**: Q1 is established but the full rule set has never been trained; the positive carrier is the real engine (interface card-level causal hit 0.89). Q1 data has a usable supervised signal (necessary, not sufficient; pure BC is capped at the teacher). Real-engine evaluation ruler still carries a completion-rate defect → P127 is the final bounded gate (three arms, same protocol, completion gate); if it fails, the real-engine line stops and effort returns to the Q1 offline route. Human records / self-play under full rules remain untrained and are not negative results. No new probe will be launched without the project owner's decision |

**The honest reading of Stage 2:** diff −1.3pt, 95% CI [−7.7, +5.1], t = −0.41 — **statistically indistinguishable, not a win over the rule AI**.

**The honest reading of M3:** the folding layer structurally fixed "identical-name candidates are indistinguishable in the encoder representation" (the third occurrence of the same root cause after M1b and M2), yet 35,000 games of training **did not translate into a measurable win-rate gain at the candidate-level decisions**: the paired counterfactual primary readout over 3,000 same-deal pairs gives `+0.4pt, CI ±0.8, upper bound +1.2pt`, i.e. the effect lies within ±1.5pt; the global secondary readout is **inconclusive (precision not reached)**; A/A 0/300 is clean. The 100k-game series is stopped and will not be resumed. **This is a negative result for one stage of training, not a directional failure, and not evidence that "the model learned nothing".** Full chain: [M3 results](docs/results/训练结果-M3-折叠层与信号密度诊断链.md). The agent controls only **1 of 9** decision interfaces in the engine (`use_phase_action`: which card to play, plus pass); the other eight still run the rule AI. **This is an architectural ceiling, not a capability ceiling.** Screening further showed that the teacher's decisions on those nine interfaces are almost all constants or deterministic hard-coded rules — 48% matches a pile of if-else statements, not a strong policy.

**Follow-up (revised 2026-11-13):** the "change the signal source within the same environment" starting point has been **retired** after the v3 counterfactual rerun. After fixing three layers of injection defects: `49/75` replayable points are identical-name equivalents; of the `26` non-equivalent points, `7` show deterministic candidate effects, but only `2/75` have a one-sided significantly unique best, predictable from card-face effects alone — **the candidate dimension has causal effects, but no choice requiring learning was detected**. Bounded to the replayable subset. M4 then added a positive control for the measurement ruler and a training-side test bed; see [M4 results](docs/results/训练结果-M4-训练侧验收床与方向重估.md).

> **Direction correction (2026-11-13 14:45):** a "change the research subject" ruling made earlier on 11-13 has been **withdrawn** — the user never approved it and it was a conceptual overreach. This repo has always been, and remains, a **Sanguosha AI** project: no rename, no deletion, no pivot. Furthermore, the earlier claim that "the full rule set is closed" was also an overreach: all 11-12~11-13 experiments ran on the **simplified 2v1 engine plus one added target interface and a 4-player extension**. The 31 generals / 52 skill slots / 161 cards already present in the engine were **never wired into training**. The M2 self-play, teacher-entropy, and hidden-identity negative results are likewise confined to "simplified substrate + deterministic if-else teacher + hand-written answers". **What failed so far is a downscaled prototype, not the Sanguosha AI project.** Full rule set / human records / self-play under full rules have never been trained and are not negative results.

**The goal has always been a strong Sanguosha AI along the DouZero / AlphaZero route, not delivering a runnable system.** Stage 2's 48% is the starting point, not the finish line. **This goal has not changed and has not been abandoned because of any negative result.**

See [conclusions and goal statement (§8 is current)](docs/results/结论修订与目标说明.md), [R3 §17–27](docs/results/训练结果-阶段2-进步曲线与尺子校准-R3.md), and the [M3 folding-layer and signal-density diagnostic chain](docs/results/训练结果-M3-折叠层与信号密度诊断链.md).

> Every win rate in this repo follows the [evaluation protocol](docs/protocol/评估协议-标准.md): paired same-deal runs, argmax, six mandatory fields, A/A check. **55** measurement pitfalls have been caught, each of which once invalidated a conclusion: 14 from Stage 2 ([six pitfalls](docs/protocol/评估协议-六个陷阱.md) + [stage-2 additions](docs/protocol/评估协议-阶段2补充陷阱.md)), 13 from M3 ([§7](docs/results/训练结果-M3-折叠层与信号密度诊断链.md)), 6 from the v3 rerun ([§10.5](docs/results/训练结果-M3-折叠层与信号密度诊断链.md)), 10 from M4 ([§9](docs/results/训练结果-M4-训练侧验收床与方向重估.md)), and 12 from P16–P52 ([§9](docs/results/训练结果-P16至P52-动作空间扩展与目标维度.md)).

## Results

Task A: decide whether to play a card or pass at the play phase.

| Version | Input | Val | Accuracy | Note |
|---|---|---|---|---|
| V5 | Full state + engine valuations | 819 | 83.9% | Collapses to 35.6% at deployment |
| V6 | Observable-only | 819 | 78.0–78.4% | True level without privileged input |
| V7 | Observable + value head | 819 | 80.8–81.8% | LUPI recovers most of the gap |
| **V8** | **All observable fields + value head** | 340 | **80.6–80.9%** | Most complete feature set |
| — | Majority baseline | 340 | 74.4% | |

**Three findings worth keeping:**

- **Capacity is not the bottleneck; data is.** Seven hyper-parameter configurations all plateaued at 72–73%. A 7.6% increase in data moved accuracy by 5.3 points.
- **Data quality beats data quantity.** 11k records with the complete feature set matched 30k mixed records (roughly 2.7×).
- **Averages hide local failures.** With no attack card in hand, the model was only 2.9 points above the majority baseline. The value head lifts that to +19.6.

## Method: why privileged information

The rule engine knows what each card is worth. Players do not, and neither does a deployed model. Feeding those numbers in as features teaches the model to read the number instead of the game — which is exactly how V5 collapsed from 83.9% to 35.6%.

So we use LUPI (Learning Using Privileged Information) instead:

```
train:   observable state → encoder → decision head (play/pass)
                                   └→ value head (per-card utility, 13 bins)
deploy:  observable state → encoder → decision head        (value head dropped)
```

The value head exists only during training. Its job is to force the encoder to internalize card utility rather than read it off an input feature.

> This differs from **PerfectDou** (arXiv:2203.16406). PerfectDou's privileged signal is the opponent's hand — information that exists but is hidden, so it closes an *observability* gap. Ours is a scalar valuation computed by a symbolic engine, which exists nowhere in the game state; it closes a *knowledge* gap. Revealing every card would not help: a network still has to learn what a card is worth.

## Repository layout

```
SGSZero/
├── scripts/
│   └── bot.js              # Noname injection: auto-play + per-decision logging
├── docs/
│   ├── README.md           # Documentation index (start here)
│   ├── results/            # Stage 1 / 2 / M3 result logs, kept as-is in time order
│   ├── protocol/           # Evaluation standard + 14 Stage-2 pitfalls (6 + 8)
│   ├── figures/            # Two paper figures + reproducible plot scripts
│   └── *.md                # Early design documents
├── paper/
│   ├── main.tex / main.pdf # v1 preprint (Task A + LUPI, 80.9%)
│   ├── v2-methods-outline.md  # v2 CURRENT outline (methodology-first, updated 2026-11-10)
│   └── v2-outline.md       # 2026-11-02 historical outline, marked superseded
└── CITATION.cff / LICENSE
```

**Paper status:** v1 is published. v2 has been re-scoped from "we found argmax collapse and fixed it" to "we dissected the phenomenon, provide a reproducible evaluation protocol, report a batch of architectural negative results, and document equivalent-candidate folding with a signal-density diagnostic chain". The original story does not survive the final result. §0 of the outline originally claimed independence from M2/M3 outcomes; both stages are now closed, so that claim can be cashed in: **what v2 can deliver today is a methodology / negative-results paper, not a "we trained a stronger AI" paper.** See [v2-methods-outline.md](paper/v2-methods-outline.md) §0.

**Known gap:** `src/` (tokenizer, training, evaluation) and `engine/` (ported rule engine) are **not public yet**, so a fresh clone cannot run training. They will be added once the training objective stabilizes and deployment-consistency checks pass — the next stage integrates the full rule set within the Sanguosha project, so publishing the code now would make it stale within weeks.

The commands below describe the v1 pipeline; the public repo currently ships the data-collection script plus the full set of research documents.

## Reproduce

```bash
# Rebuild the dataset
python src/tok/build.py

# Sanity checks (overfit / mask / shuffled labels)
python src/train/train.py --check
python src/train/train.py --quick

# Train (best configuration)
python src/train/train.py --d-model 256 --layers 3 --epochs 40 --seed 7
```

Environment: Python 3.13 + PyTorch 2.11 (cu128). 40 epochs take about 70 seconds on an RTX 4060 Laptop.

## Paper

**SGSzero: Training a Compact Sanguosha Agent via Privileged Rule-Based Supervision**
Evan Wen · Independent Researcher · [ORCID 0009-0005-7254-8002](https://orcid.org/0009-0005-7254-8002)

- **Preprint**: [10.5281/zenodo.23828678](https://doi.org/10.5281/zenodo.23828678) (Zenodo, 2026-10-31)
- **arXiv**: pending endorsement
- **PDF**: [paper/main.pdf](paper/main.pdf)

If you find this useful, please cite:

```bibtex
@misc{wen2026sgszero,
  title  = {SGSzero: Training a Compact Sanguosha Agent via Privileged Rule-Based Supervision},
  author = {Wen, Evan},
  year   = {2026},
  doi    = {10.5281/zenodo.23828678},
  url    = {https://doi.org/10.5281/zenodo.23828678}
}
```

## License

- The Noname engine is a third-party GPL-3.0 project ([libnoname/noname](https://github.com/libnoname/noname)). This repository uses it only as a training environment and does not redistribute the engine.
- This project's code is released under GPL-3.0, matching the upstream license to avoid conflicts.

## Disclaimer

This is an independent academic project, not affiliated with or endorsed by Yoka Games.

*Sanguosha* (Legends of the Three Kingdoms) is a registered trademark of Yoka Games. This project mentions the game only as a research subject, contains no proprietary game assets, and uses a third-party open-source implementation as its environment.

---

*Start from zero, then win the first game.*
