# Sanguosha click-to-play AI - training sub-report (per-generation detail, P1-P13)

> Companion to the main report `training-report-main.md` and to the main document (stage-2 progress curve and measure calibration, including the failure-lessons archive, under `../experiments/`).
> Each generation records: date / basis of adjudication, goal and sole variable, configuration, actual readings (integer denominators), verdict, defects and lessons, artefacts written.
> Data red lines: every number has a source; batch ranges must not be used as paired thresholds; standard key order 2x2 (AA, AB, BA, BB) with key names; the void numbers (27.3/37.0/65.0, epsilon 46.7/49.3) are never cited.

---

## Generation 0 handover baseline (simplified 2v1 negative results, early)
- Existing negative results (not mixed): simplified 2v1 + constant teacher + current state encoding + single-interface takeover + 3000-game budget; the two groups of replay control variables were not clean and are not used as grounds for causal judgement.
- Readings come from the successive handovers and the in-series R3 records; the full rule set / human corpus / self-play are not this generation.

## Generation P1 first full-rule-set generation (hash 270fe99418e0, nominal takeover on 2/11, 3000 games)
- Sole variable: the first training loop on the full rule set (DQN + replay + target, evaluation given by game outcome, opponent = strong rule baseline).
- Config: 120x25, dual seed 20261127/20281127, gamma 0.99, target every 300, td_adv not enabled (later generations keep the default), target_dim=1 (24 slots).
- Main criterion (vs epsilon re-sampled within this run, N=300/seed): seed1 A 5.7% vs epsilon 29.0% -> -23.3pt CI[-28.7,-18.3]; seed2 8.3% vs 32.3% -> -24.0pt CI[-30.0,-18.3] -> **main criterion not met** (confirmed robust after re-judgement).
- Per-generation six items: ti1 real games seed1 37.1 -> 6.2%, seed2 14.1 -> 9.0% (archived probe measure); ent_mask 1.878-1.937; Q mean -0.046 -> -0.209 monotone; discard slot 1 16.4 -> 47.3%.
- Verdict: main criterion not met; scope of applicability = full rule set hash 270fe99418e0 + nominal takeover on 2/11 + 3000-game budget.
- Artefacts: `data_rl/full_dqn_p1_seed{1,2}.jsonl(.ep20..ep120.pt)`.

## Generation A' three-arm zero-training counterfactual intervention
- Goal: distinguish "is the ti1 shrinkage because the reward signal does not encourage the target dimension, or because the target dimension has no causal leverage"; zero training, same batch N=300/seed, three arms (1 natural, 2 force ti1, 3 mask ti0), only the target index overwritten.
- Readings: arm 1 5.7/8.3% (bit-identical to P1 = bound), arm 2 3.3/6.7%, arm 3 5.0/9.0%; all arm-to-arm paired differences contain 0 (arm1 vs arm2 +2.3pt CI[-0.7,+5.3], 6 groups in total), McNemar all non-significant, BH-FDR rejects 0/3.
- Verdict (three corrections after gatekeeper acceptance): criterion branch 1 holds but the noise-floor interval is mismatched (high region 5.6pt judging low region 3.3-9.0%) -> unified wording changed to "no effect above the current criterion threshold detected; a directionally consistent small negative difference exists (-1.7 to -2.3pt), pending a matched-interval floor and larger N"; scope note added "on the ep120 policy"; the ti1 measure is fixed (real game 20.9/0.8% vs probe 6.2/9.0%, not converted).
- Defects / lessons: arms 2 and 3 are both unconditional fixed indices, so comparing them cannot measure "the value of target scoring" -> the 2-vs-3 criterion is a false fork (acknowledged by the gatekeeper); the inference "directionally consistent small effect pending review" was later withdrawn.
- Artefacts: `data_rl/eval_arms_{mode}_{seed}.jsonl`, `a_prime_arms.log`.

## Generation baseline A/B (the ruler for the catch-up chain)
- Baseline A (agent ckpt A/A independent batch, N=300x10): seed1 low-region range 2.7pt (1.7-4.3%), seed2 3.0pt (4.3-7.3%), union 5.7pt - the low-region floor of the same ckpt (one of the paired-difference threshold rulers).
- Baseline B (a-cell strong policy three arms, N=300): 1) a cell 42.0/45.3%, 3) c cell 14.7/16.0% (reproduces the archived a-c = 28pt); 2 vs 3 entirely non-significant -> the earlier reading "the target dimension is not leverage" is withdrawn (arms 2 and 3 are both degenerate fixed indices, so comparing them cannot judge scoring value); the ladder is c cell 15% -> epsilon 29% -> a cell 42%.
- Defects: v1 had no identity guard, so target overwriting leaked into farmers (a second variable; discarded and rerun after the self-check flagged "out of bounds"); baseline A had a filename collision that overwrote results (rerun with per-prefix names).
- Artefacts: `data_rl/baselines_ab.log`, `eval_arms_b_{mode}_{seed}.jsonl`.

## Generation P2 per-trajectory advantage target (sole variable on the optimisation side)
- Sole variable: TD target = return-to-go minus that game's trajectory mean (reward formula / last-step stacking / gamma frozen).
- Readings: per-generation Qspan_syn 0.227-0.308 (lower and flatter than P1's 0.39-0.77); ti1 real game 37.9-64.7% (real-game measure, did not fall back below 10%); ent_norm 0.80 -> about 1.00; final evaluation vs epsilon seed1 A 4.7% vs 29.0% -> -24.3pt CI[-30.0,-18.7], seed2 1.3% vs 32.3% -> -31.0pt CI[-36.3,-26.0] -> **not met**.
- Verdict: main criterion not met (the CI upper bound is negative too); "the shallower negative drift of the Q mean is a mechanical consequence of removing the trajectory mean in the TD target, not evidence of learning" (converged judgement: the difference direction is inconsistent, seed1 -2.4/+0.3); the three mechanism quantities are reported per criterion and the ti1 measure is fixed to real games.
- Defects / lessons: the epsilon baseline of the P2 final evaluation must be re-sampled within this run (P1 already did so); probe ti1 and the real-game measure must not be mixed; mid-run main wins must be labelled with the control arm.
- Artefacts: `data_rl/full_dqn_p2_seed{1,2}.jsonl(.ep20..ep120.pt)`, `eval_arms_p2_natural_{seed}.jsonl`.

## Generation E-in input-side expressibility discrimination (zero training)
- Static inventory: the transitive closure of _sha_targets/_trick_targets covers 13 fields (already present X=1 hand count, missing Y=11 / strict 12).
- Three-arm probe (fixed shallow MLP, N=2473, 85/15): S0 36-dim 28.03%, S1 +18 augmentation 31.00%, S2 +18 shuffled 25.88%; paired S1>S0 +2.96pt CI[-2.43,+8.36] (not significant), S1>S2 +5.12pt CI[+0.81,+9.43] (significant in a single test, BH-FDR rejects 0/3).
- Re-judged verdict: "intermediate state: direction positive but not significant" withdrawn -> "this discrimination has no resolving power; the hypothesis of missing input information was not tested" (train 41-44% underfitted, CI half-width larger than the effect to be detected); the static inventory stands independently as a hard fact.
- Defects / lessons: the criterion did not hard-code a minimum sample size or a measurement-validity precondition (acknowledged by the gatekeeper); the S2 shuffled arm has the highest train and the lowest holdout = the "adding dimensions -> more memorisation" control.
- Artefacts: `data_rl/ein_probe.log`.

## Generation measure swap (augmented encoding x a-cell decision distillation, BC path)
- Sole variable: swap the measure to the only validated discriminating path in the project, BC supervision; 54-dim (36+18) -> 60-dim by adding 6 (q.skills / turn_flags / attack range + distance).
- Readings: S0 54-dim holdout 29.92/33.96%, S1 60-dim 36.66/35.04%, S2 shuffled 25.88/31.54%; S1>S0 +6.74pt CI[+1.62,+11.86] (ns2026) / +1.08pt (ns2027, not significant).
- Re-judged verdict: the dead interval [30,32] of measurement validity was shown to be an about-90% false-rejection design (pure re-read withdrawn; lands in the window at the two-seed mean 31.94%); primary criterion = insufficient to judge (the two seeds do not land on the same branch); "the augmented encoding holds" is forbidden; "action-reproduction accuracy improves significantly, and what is measured is a change of the measurement bundle, not a single-variable effect of state encoding" (at least 4 variables co-varied + re-cut leakage).
- Artefacts: `data_rl/ein_d_ns{2026,2027}.log`.

## Generation P3 first self-play generation under the full rules (weak-agent same-source cold start, terminated by a safety valve)
- Sole variable: game distribution (fixed strong opponent -> three seats driven by same-source agent weights); the carrier premise of 100% decided; under P3 self-play 96% undecided (no weak policy managed to finish another off).
- Safety-valve readings: seed1 main win 1.0% (5/500), reward variance 0.0377 vs 0.2524 in the fixed-opponent generation (z=-12.2); seed2 1.6%, 0.0260 (z=-15.3) -> training stopped.
- Verdict: the stop holds; the technical hypothesis "self-play maximises terminal reward variance" is falsified (P3 was terminated at its first generation, so the path was not adequately tested and this does not constitute a negative result).
- Key follow-up (P10/P13): weak-agent self-play failing to decide is a genuine reproduction (P10 agent-driven 97.6/98.8% undecided); high exploration also fails to decide (P13 epsilon about 0.87 -> decided 3.0/3.4%).
- Artefacts: `data_rl/full_dqn_p3_seed{1,2}.jsonl`.

## Generation P4 interface-2 real wiring fix (choose_discard)
- Sole variable: choose_discard is genuinely driven by the agent network (non-bound closure -> bound `__get__` fix); 60-dim state (54 + padding), 26,906 parameters including the discard head.
- Readings (evidence of the interface-2 fix): over the 20ep training window disc agent = 343/324/290/301/265/251 (s1), 420/345/294/259/236/239 (s2) - above 0 throughout, safety valve not triggered; final evaluation vs epsilon seed1 2.3% vs 29.0% -> -26.7pt CI[-31.7,-21.7], seed2 1.7% vs 32.3% -> -30.7pt CI[-36.0,-25.3] -> **not met**.
- Verdict: main criterion not met (characterised as no difference detected, not as deterioration); "genuine driving of interface 2 did not detect a main-win improvement above the noise floor".
- Defects / lessons: the first real implementation defect in the project fixed with integer-count hard evidence (a non-bound closure failing silently); the 100 games with disc=0 before the fix were because the counting probe never executed, so it cannot be asserted that "before the fix everything went through the rules".
- Artefacts: `data_rl/full_dqn_p4_seed{1,2}.jsonl(.ep20..ep120.pt)`.

## Generation P5 full state encoding (60-dim) x a-cell decision on-policy behaviour cloning (BC)
- Sole variable: 60-dim state + on-policy sampling (agent rollout, a cell read-only approximate teacher labels); 50k+ labels.
- Readings: holdout top-1 56.82/58.93% (P5 report measure, re-cut as the data grew); final evaluation vs_rule A 9.7% vs a cell 42.0/45.3% (-32.3/-35.7pt); vs epsilon -19.3/-22.7pt -> **not met**; the catch-up anchor (vs a cell 42%, paired CI contains 0) not met.
- Re-judged verdict: the primary reachable-anchor attribution is withdrawn (non-paired comparison, 4+ variables co-varied, re-cut leakage); the secondary-anchor criterion has a scale defect (the first generation tried to catch up with the a cell in one step, which is too large; the correct ladder is c cell -> epsilon -> a cell); "a large improvement in action-reproduction accuracy was not accompanied by any main-win improvement; continuing to add fields / data / action-reproduction accuracy is not the path to the project goal" (the fourth decoupling).
- Artefacts: `data_rl/full_dqn_p5_seed{1,2}.jsonl(.ep20..ep120.pt)`.

## Generation P6 SL->RL fine-tuning (initialised from the P5 distilled ckpt, RL against a fixed strong opponent)
- Sole variable: initialisation = P5 ckpt (everything else frozen as in P2/P4).
- Readings: frozen-set holdout top-1 collapsed from the P5 baseline 47.8/42.6% to about 9-15% (during P6 training); ep60 main-win pairing vs P5 CI seed1 [-6.7,+3.3], seed2 [-18.3,-1.7]; final evaluation (seed1) A 2.7% vs P5 9.7% (-7.0pt CI[-10.3,-3.7], significantly below the P5 baseline), vs c cell -12.0pt, vs epsilon -26.3pt -> **not met** (P6 is significantly worse than P5, not merely "not detached").
- Verdict: safety valve triggered (the SL initialisation was destroyed by RL fine-tuning and never detached from the baseline) - but the safety-valve code had a hi/lo typo (seed1 should have stopped per the literal criterion but did not; annotated transparently); the d_own/d_enemy attribution parameter misalignment makes the readings invalid (not counted in the criterion).
- Artefacts: `data_rl/full_dqn_p6_seed{1,2}.jsonl(.ep20..ep120.pt)`.

## Generation P7 full-takeover-surface on-policy BC (respond/save/wuxie output by the agent network)
- Sole variable: decision takeover surface 2/11 -> 5 heads (+2 slots each for resp/save/wuxie); 28,448 parameters; random initialisation.
- Readings: per-interface agent calls resp 9724/9657, save 1920/1963, wuxie 19831/19475 (all above 0, safety-valve condition not met, training completed normally); final evaluation A 8.7/6.3% vs P5 9.7% (-1.0/-3.3pt, no significant difference), vs c cell -6.0/-9.7pt, vs epsilon -20.3/-26.0pt -> **not met**.
- Re-judged verdict: the inference "the leverage is not in the 2/11 takeover surface" is withdrawn (no improvement after expanding responses) -> "under the current implementation bundle, expanding response-class takeover surfaces did not detect a main-win improvement above the noise floor"; the "change the implementation variable" line begins to close here as a falsification loop.
- Artefacts: `data_rl/full_dqn_p7_seed{1,2}.jsonl(.ep20..ep120.pt)`.

## Generation P8 a-cell strong-policy self-play corpus + controlled entropy + BC on the corpus (corpus statistics unreliable)
- Sole variable: corpus state distribution (a-cell three-seat self-play + entropy rho=0.1 on zhu plays); BC on the corpus.
- Reported readings (P8 corpus statistics, later shown to be unreliable): decided rate 10.97/11.93%, 89% undecided, variance 0.1096/0.1192.
- **Withdrawn**: the clean P9 rerun (same batch, no wrapper/entropy, a cell driving directly) gave 100% decided and variance 0.9924/0.9903 -> the P8 corpus statistics are unreliable (the recording wrapper's state60 anomaly interrupted games, located by the P11 two-pass comparison); the readings that depended on it ("the win/loss signal produces almost no variance", "changing the data level is already falsified") are withdrawn as well.
- Defects / lessons: every wrapper must be exception-safe and two-pass compared; the "wrapper artifact" mechanism was established by the P11 controlled comparison (pass A 100% vs the first version's pass B 88% round cap; after the fix both passes agreed).
- Artefacts: `data_rl/full_dqn_p8_seed{1,2}.jsonl(.ep20..ep120.pt)` (corpus statistics unreliable, for comparison only).

## Generation P9 terminal-signal implementation rework + clean rerun
- Goal: integer counting of the four terminal classes (landlord defeated / same-camp defeated / round cap / deck exhausted) + turning "round cap = undecided" into an attributed decision (formula w_hp=1.0 / w_alive=2.0 / w_cards=0.2, tie -> fan, hard-coded and hashed).
- Clean-carrier readings (RuleAI driving all three seats directly, no wrapper/entropy, N=3000/seed): **100% decided** (landlord defeated 1631/1648, same-camp defeated 1369/1352, round cap 0, deck exhausted 0); reward mean -0.087/-0.099, variance 0.9924/0.9903, positive/negative 1369/1631/0 and 1352/1648/0.
- Re-judged verdict: criterion 16 fails as a whole (the control quantity was swapped to "relative to P8" while executing "difference of 0 before and after the change" + the P8 baseline was void + A/A identity) -> supports neither A nor B; the premise "the win/loss signal is indistinguishable" is overturned by its own supplement (branch B withdrawn); "treating a measurement artifact as a structural property" is acknowledged by the gatekeeper. Supplement: 100% decided is a condition of the a-cell rule policy driving (P10 and P13 have shown that switching to weak or high-exploration driving means it does not decide).
- Artefacts: `data_rl/p9_terminal_{seedbase}.log`.

## Generation P10 clean self-play generation under the full rules (P7 ckpt init, terminated by a safety valve)
- Sole variable: game distribution (self-play, three seats driven by the agent, clean direct drive with the wrapper disabled); initialisation = P7 ep120.
- Readings (ep20 window n=500): four-way classification zhu 5 / fan 7 / undecided 488 (97.6% undecided), seed2 4/2/494 (98.8%); reward variance 0.024/0.012; main win 1.0/0.8% -> safety valve triggered (undecided rate >50%), training stopped.
- Verdict: the safety valve holds; conditional main win 5/12=41.7%, 4/6=66.7% (tiny samples, recorded as phenomena only) - "zhu does not fail to win, it fails to finish; what really collapses is the decided rate, not the win ratio after a decision"; whether a game is decided depends on the strength of the driving policy (P9 a cell 100% vs P10 agent 97%); P3's weak-agent non-decision is a genuine reproduction, not an artifact.
- Artefacts: `data_rl/full_dqn_p10_seed{1,2}.jsonl(.ep20.pt)`.

## Generation P11 P8 redone cleanly (clean direct drive over an a-cell rule corpus x BC on the corpus)
- Sole variable: corpus state distribution (the variable P8 lost to the artifact; redone on the P9 clean carrier with an exception-safe recording wrapper); two-pass comparison to prevent artifacts.
- Readings: both passes agree exactly on the four-way classification (1631/1369/0/0, 1648/1352/0/0, 100% decided); reward variance 0.9924/0.9903; label independent denominators play 130451/127430, discard 26296/25689, resp 57363/56665, save 15460/15519, wuxie 149855/131029; on-corpus BC frozen_top1 13.0/12.2%; final evaluation A 9.3/10.0% vs P5 9.7% (-0.3/+0.3pt, no significant difference), vs c cell -5.3/-6.0pt, vs epsilon -19.7/-22.3pt -> **not met**.
- Verdict: main criterion not met, the first ladder step not climbed; the variable P8 never validly tested has now been validly tested - "a clean strong-policy corpus x BC on the corpus shows no significant difference from P5" holds; the change-a-controllable-dimension line closes under clean evidence.
- Defects / lessons: the two-pass agreement on the four-way classification is a deterministic identity (A/A of the same type has no discriminating power); locating the wrapper's causality requires the controlled pass-A/pass-B comparison plus re-testing after the fix; the frozen set and the in-corpus holdout are different measures and are not converted.
- Artefacts: `data_rl/full_dqn_p11_seed{1,2}.jsonl(.ep20..ep120.pt)`.

## Generation P12 P11 acceptance completion (zero training, fork A holds)
- Readings: on the P9 carrier the P11 student at N=3000 gives decided rate 41.3/41.9%, reward variance 0.4111/0.4189, conditional main win 54.8/51.4%; on the same batch at N=500, P11 vs P10 per-game decided pairing +42.4pt CI[+38.0,+47.0], +24.8pt CI[+20.0,+29.8] -> **fork A criterion holds** (decided rate significantly above P10).
- In-corpus holdout top-1 26.1/27.4% (on the corpus distribution); teacher-student agreement play 26.9/27.4%, resp 85.6/85.7%, save 96.0/98.7%, wuxie 94.0/93.3%.
- Verdict: fork A -> start P13 directly with the configuration hard-coded by criterion 12 (P9 clean carrier + P11 init + RL).
- Artefacts: `data_rl/p12_accept_{seedbase}.log`.

## Generation P13 self-play RL from the P11 initialisation (high exploration in early training, terminated by a safety valve)
- Config: P9 clean carrier with three seats, P11 ep120 init, 5 heads/28,448, 120x25, gamma 0.99, r=0.1x(d_own-d_enemy), terminal +-1, replay 20000, target every 300, Adam lr 1e-3, epsilon linear (reusing the P10 loop); config hash seed1 a5e2d846140d / seed2 b7aefb0b81dc.
- Readings (ep20 window n=500): four-way classification 7/8/485 (97.0% undecided), 9/8/483 (96.6%); reward variance 0.030/0.034; main win 1.4/1.8% -> **built-in safety valve triggered, training stopped**.
- Verdict: the stop is handed over with readings; with the same P11 initialisation, greedy (P12 41.3/41.9%) vs early-training epsilon about 0.87 (3.0/3.4%) - the exploration rate is the main controlled difference in decided rate (co-varying with the batch seed; not claimed as the sole attribution); the P11 initialisation is significantly better than the P7 initialisation (41% vs 1.6-18.6%); there is no ep120 and no final evaluation (annotated honestly); the full test of "P11 init + low exploration + RL" was not covered.
- Artefacts: `data_rl/p13_run.log`, `full_dqn_p10_seed{1,2}.jsonl` (the filename keeps the p10 prefix; annotated honestly).

## Generation P13 epsilon-fix: P13 same-generation epsilon-correction rerun (fork A completed, not a new generation)
- Nature: the gatekeeper ruled that the only action is to complete the generation that completes fork A (the configuration "P9 carrier + P11 init + RL" hard-coded by criterion 12 was killed by a configuration defect -> rerun); the sole variable = the exploration schedule, everything else frozen; adding rounds / expanding fields / expanding capacity / changing the reward / changing the initialisation are forbidden.
- Config: environment 270fe99418e0; carrier P9 clean direct drive over three seats; initialisation P11 ep120 ckpt; 5 heads/28,448 parameters/60 dims; 120x25 games; gamma 0.99, r=0.1x(d_own-d_enemy), terminal +-1; replay 20000, target every 300, Adam lr 1e-3; **epsilon initial value 0.05, linearly annealed to 0 over 120ep (formula 0.05x(1-ep/119), hard-coded and hashed)**; independent filenames `full_dqn_p13epsfix_seed{1,2}.jsonl` + config hash written before the run (seed1 1764b3c9052e / seed2 3bc9dfe186cb).
- Safety valve (structural fix): the rule "stop training if undecided >50% in the training state" is removed; instead, from ep40 onwards, each generation measures the current ckpt's greedy epsilon=0 replay (same batch N=300) decided rate against the P11 baseline (same batch, epsilon=0) as a paired point difference with CI; if the CI upper bound < 0 (significantly fallen through, the SL initialisation destroyed by RL) -> stop and hand over readings; if it holds at or above the baseline -> run the full 120ep and hand over the final evaluation. Per-generation snapshots for both seeds are written before any early-return and the counts are reported (120/120 all written).
- Readings (per-generation six items in the training window, ep120 last window 25 games): seed1 four-way 2/9/14 (decided 44.0%, main win 8.0%, conditional main win 18.2%), reward -0.280/0.3616, ti1 27.4%, entropy 0.6679, Q mean -2.458/Qspan 8.022, discard slots 14/14=100%, d_own +36.0/d_enemy -120.0 (1994 shaping events); seed2 4/4/17 (decided 32.0%, main win 16.0%, conditional main win 50.0%), reward 0.000/0.3200, ti1 52.0%, entropy 0.5969, Q -1.826/5.367, discard 17/17=100%, d_own +28.0/d_enemy -104.0 (2358 events). Actual per-generation epsilon 0.05 -> 0 (recorded per generation in the jsonl).
- Safety-valve readings (81 measurements/seed): seed1 held in 80, broke through at the final ep120 measurement (current 37.7% vs baseline 44.3%, -6.7pt CI[-13.3,-0.3], 2x2(AA=72, AB=41, BA=61, BB=126), McNemar=5.94e-02) -> stop and hand over readings (the generation had already run the full 120ep; only the stop label was added); seed2 held in all 81 measurements (ep120 51.7% vs 42.7%, +9.0pt CI[+2.0,+16.0], 2x2(AA=79, AB=76, BA=49, BB=96), McNemar=1.97e-02).
- Final evaluation (fixed strong opponent, five arms, same batch N=300; mixing self-play carrier readings is forbidden): seed1 A=9.3% vs B=P5 9.7% (-0.3pt CI[-4.3,+3.7]), C=c cell 14.7% (-5.3pt), E=a cell 42.0% (-32.7pt), **D=epsilon 29.0% (main criterion -19.7pt CI[-25.3,-14.3], McNemar=5.55e-12)**; seed2 A=10.0% vs B 9.7% (+0.3pt), C=c cell 16.0% (-6.0pt), E=a cell 45.3% (-35.3pt), **D=epsilon 32.3% (main criterion -22.3pt CI[-28.3,-16.3], McNemar=4.39e-12)**. Actual epsilon perturbations seed1 1807 / seed2 1933 (re-sampled within this run).
- Teacher-student agreement (diagnostic quantity, not a criterion): seed1 play 1317/130451=1.0%, discard 26295/26296=100.0%, resp 24542/57363=42.8%, save 7449/15460=48.2%, wuxie 71281/149855=47.6%; seed2 play 275/127430=0.2%, discard 100.0%, resp 46.4%, save 92.7%, wuxie 11.0%.
- Verdict: **the main criterion (the CI lower bound of the paired difference vs epsilon turning positive) is not met for either seed** (lower bounds -14.3/-16.3, all negative) -> under ruling 14 the main criterion of this generation is still not met -> no more variables on the same path, no new derived discriminations; the gatekeeper is asked to give a project-level path recommendation within the Sanguosha problem. The full test of "P11 init + low exploration + RL" has been covered (both seeds with 120ep snapshots all written + final evaluation on record).
- Implementation self-checks (folded into the readings): independent discard denominator (disc_agent/disc_total, training window 14/14, 17/17); independent filenames + config hash; safety-valve lo/hi (stop using the CI upper bound < 0; seed1 triggered in the log); closure binding (choose_discard/resp/save/wuxie all bound via `__get__`); d_own/d_enemy attribution listed separately (integer counts in the same window); per-generation snapshots written before the early-return judgement (120/120 counts for both seeds).
- Artefacts: `data_rl/p13epsfix_run{1,2}.log`, `data_rl/full_dqn_p13epsfix_seed{1,2}.jsonl(.ep120.pt)`, `data_rl/p13epsfix_eval_{seedbase}.log`.