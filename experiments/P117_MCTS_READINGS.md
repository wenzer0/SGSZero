# P117 诊断性 MCTS · 读数与判定

> **【本档作废】** 审核方裁定：读数不可归因，不得引用任何一侧数字。
> 作废依据（审核方补充的 4 条，比原报告更致命）：
> 1. **两臂共享 RNG 被不同消耗**：`run_arm` 用同一 rng 对象初始化游戏，MCTS 臂把它传进 MCTSPolicy 并在 determinize+8420 次 rollout 中大量消耗，RuleAI 臂不消耗 → 两臂发牌/起局不同源，−46.7pt 混入起局噪声（与 P105 共享 rng 污染同源）
> 2. **detail 呈块状分布**（seed 0–7 全输、8–9 全赢）= 起局差异特征，不是策略稳定差
> 3. **rollout 内 `g2.strat=RuleAI(...)` 重设策略**，与基线臂口径不一致
> 4. 原报告「legal_actions 只枚举单张、缺组合」属实，但不是唯一缺陷
> 本档不派修完重跑；若继续搜索路线，前置=独立 RNG + 组合枚举 + 预算硬门禁，缺一不可（由用户拍板）。


## 执行（件2，有界）
- Python 载体：每个出牌决策点 deepcopy → 枚举动作 → public-info determinize（对手手牌回牌堆洗牌重发）→ 每动作 K 次 RuleAI rollout → 取胜率最高动作
- 对手=纯 RuleAI；同批 seed 独立起局；Wilson CI
- 实跑配置：N=30/臂、rollouts/action=10、rollout 内 max_rounds=120

## 读数
| 臂 | 胜/done | 胜率 | CI95 |
|---|---|---|---|
| MCTS（前瞻） | 5/30 | **0.167** | 0.073..0.336 |
| RuleAI（基线） | 19/30 | **0.633** | 0.455..0.781 |

- 胜率差 MCTS−Rule = **-46.7pt**（CI 不重叠，MCTS 显著更差）
- 决策点 320、动作枚举 842、rollout 8420、MCTS 计算 19s

## 关键：本读数不可用于判定（实现缺陷）
- `legal_actions` 只枚举**单张牌**（`for c in list(p.hand)`），**未枚举组合**（对子/顺子/炸弹/连张）
- 而 RuleAI 会出组合牌；MCTS 只能单张出 → 结构性劣势，-46.7pt 的大部分由此解释，不是「搜索无用」
- 另：MCTS 每局 >60s（rollout 预算与样本受算力限制，最终降为 N=30 / 10 rollout/动作 / max_rounds=120，
  低于件2 要求的「每决策点 100–200 rollout、N≥60」

## 判定
- **本档不成立**：动作空间实现不全（缺组合枚举）+ 预算/样本低于敕令要求
- 不出「搜索救不了」的结论，也不出「策略信号存在」的结论——两条都需要一个动作枚举完整的 MCTS 重跑
- 这不是环境或载体问题，是我方实现缺陷

## 修好所需（下一档前提，不自行启动）
1) legal_actions 扩到组合动作（用引擎 can_use 对多牌组合/as_card 虚拟牌的支持，或复用 RuleAI 的 combo 枚举）
2) 算力：单局 >60s 的根因是逐动作 rollout 数 × 每局长度；需并行（多进程）才能到 N≥60

## 范围
- Python 载体（DoudizhuGame，技能简化）、public-info determinize、RuleAI rollout
- 不外推三国杀可学性