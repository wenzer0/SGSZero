# Documentation index

> The project has a lot of documents; this page groups them by **purpose**. If you cannot find something, start here.

---

## Read these three first

| Document | When to read it |
|---|---|
| [stage1-conclusion-argmax-collapse.md](stage1-conclusion-argmax-collapse.md) | **Most important.** Explains why an 80.9%-accurate model cannot win |
| [deployment-consistency-checklist.md](deployment-consistency-checklist.md) | Run before every deployment. Prevents train/deploy mismatch |
| [`../experiments/`](../experiments/) (stage-2 plan) | How stage 2 is done |

---

## Documents in this folder

| File | Content | Status |
|---|---|---|
| [stage1-conclusion-argmax-collapse.md](stage1-conclusion-argmax-collapse.md) | Stage 1 conclusion: argmax collapses whole-game win rate to 44%, below the 50% random baseline | finalised |
| [conclusion-revisions-and-goals.md](conclusion-revisions-and-goals.md) | Revisions to earlier directional judgements + the project goal statement (supersedes parts of the stage-2 plan) | **read before any result document** |
| [training-report-main.md](training-report-main.md) | Main training report: goal, criterion chain, whole-series reading table, key conclusions, failure-lesson index | overview |
| [training-report-sub-P1-to-P13.md](training-report-sub-P1-to-P13.md) | Per-generation detail for P1-P13: configuration, readings, verdict, artefacts | detail |
| [evaluation-protocol-stage2-pitfalls.md](evaluation-protocol-stage2-pitfalls.md) | Eight evaluation pitfalls added in stage 2 (cross-generation deal changes, guardrails compared with themselves, sign/unboundedness, anchor mis-construction, ...) | protocol |
| [deployment-consistency-checklist.md](deployment-consistency-checklist.md) | The 8-item pre-deployment checklist + the two known bug cases | protocol |
| [engine-can-use-completeness.md](engine-can-use-completeness.md) | Which cards have a complete `can_use` precondition check, and which are still missing | reference |
| [skill-type-abstraction-design.md](skill-type-abstraction-design.md) | Design notes for encoding skills as type + parameters, to scale to 500 generals | idea stage, not implemented |

---

## Figures and data

| File | Content |
|---|---|
| `figures/architecture.png` / `.pdf` | Pipeline architecture figure (for the paper) |
| `figures/argmax_collapse.png` | Four-trend figure: win rate and median rounds versus top-N (for the paper) |
| `figures/argmax_collapse.csv` | Raw data behind that figure |
| `figures/plot_argmax.py` | Plotting script (re-runs on new data) |
| `figures/plot_arch.py` | Architecture figure script |

---

## Recommended reading order

**If you are new here (or you come back in three months):**

```
1. docs/stage1-conclusion-argmax-collapse.md   <- where the project stands, and why
2. docs/conclusion-revisions-and-goals.md      <- which earlier judgements were withdrawn, and the route
3. docs/training-report-main.md                <- the whole-series reading table
4. docs/training-report-sub-P1-to-P13.md       <- per-generation detail and artefacts
5. docs/evaluation-protocol-stage2-pitfalls.md <- how not to fool yourself when reading numbers
```

---

## Where things live

| Location | Content |
|---|---|
| `../experiments/` | Plans (what we intend to do) and results (what came out), kept as a chronological log |
| `docs/` | Conclusions, checklists, protocols and design notes that stay valid long-term |
| `docs/figures/` | Figures and their raw data |

**Plans and results are kept apart because a plan gets overturned while a result does not.**

---

## Note on filenames

This folder was previously written in Chinese. The documents above are the English editions, and their file names were changed to the names shown in the tables. Cross-references inside these documents were updated to the new names; the eight previous file names are listed in the repository history. Some documents still refer to the R3 main document, the stage-2 planning notes and the earlier protocol note, which live under `../experiments/` and are not part of this folder.

---

*Last updated: 2026-11-02 (content) / English edition 2026-12.*