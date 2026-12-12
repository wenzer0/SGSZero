# P103 离线价值诊断 · 读数与判定

## 门禁（用户裁定：先核 dataset 胜负字段）
- bot/dataset.jsonl 153,350 条，顶层键并集 = {gid, isSelf, kind, result, state}
- 抽样 50,000 条：无 win/victory/winner/outcome 任何键；result 仅 {cards, targets, bool}（动作结果）
- state.identity 取值 {zhu, fan, None}（身份，非胜负）
- **结论：原 dataset 不含每局胜负标签 → 未在原集自造标签**

## 替代做法（标签来自引擎真实终局，非人工构造）
- 用 engine/selfplay.py 同款载体（DoudizhuGame + RuleAI）重产 2,000 局
- 每条决策点记录状态特征 + identity，局末回填引擎 run_full_game 的 winner
- 样本 110,618 决策点；地主胜 740 / 农民胜 1,260（地主胜率 37%，载体特性）
- 正例（获胜阵营决策点）60,529 = 54.7%

## 诊断读数（5-fold 按 gid 分组防同局泄漏）
| 特征集 | AUC 均值 | AUC std | ACC 均值 |
|---|---|---|---|
| 全特征(14 维) | **0.7515** | 0.0253 | 0.6991 |
| 去 identity(13 维) | **0.6949** | 0.0249 | 0.6528 |
| 仅 identity(1 维) | 0.6165 | 0.0167 | 0.6221 |

特征：bias / is_zhu / hp_ratio / hp_diff / hand_n / n_sha / n_def / n_skill / round / deck / o_hand / o_minhp / dead / n_others

## 判定
- **「状态无信号」假说排除**：去 identity 后 AUC 0.6949（远高于 0.5），状态本身含胜负信息；
  全特征 0.7515，其中身份先验单特征贡献 0.6165，其余增量来自状态特征
- **「训练目标/算法脱钩」成为主因**：状态可预测胜负（AUC 0.69–0.75），而 self-play 50 万局
  （同载体、GRU 表示）评估胜率始终 0.13–0.15、配对差 0 → 现有 DMC ±1 目标与训练流程
  未把状态中的胜负信息转化为策略提升

## 范围
- 仅限 Python 载体该口径（engine/selfplay 同 schema、skill 简化、地主胜率偏低）
- 特征为轻量可解释 14 维，未用 561-token 全表示；AUC 数值随特征集变化
- 不外推真引擎、不外推三国杀可学性