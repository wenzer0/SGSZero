# P121 oracle 上界测试（诊断，不训练）· 读数与判定

## 冻结配置
- mode=**normal**；同批 seed 950000..950119（120 局）；胜负=winner==identity
- 三臂全为决策时策略、不训练、不读模型权重：Random=全阶段随机（出牌/响应/弃牌/无懈/求救/选牌全随机）；Rule=L2 RuleAI；Oracle=完美信息一步贪心
- Oracle 评分：己方阵营总hp − 敌方阵营总hp + 0.3×(12 − 敌方手牌数)

## 三臂读数（对 L2 对手座位以外，均用各自策略）
| 臂 | 胜/120 | 胜率 | Wilson CI95 |
|---|---|---|---|
| Random(全阶段随机) | 33/120 | **0.275** | 0.203..0.361 |
| Rule(L2 RuleAI) | 59/120 | **0.492** | 0.404..0.580 |
| Oracle(完美信息贪心) | 25/120 | **0.208** | 0.145..0.289 |

## 配对（同批 seed，McNemar 精确双侧 + 配对差 CI）
| 对比 | 仅B | 仅A | 皆胜 | 皆负 | 差 | CI | p |
|---|---|---|---|---|---|---|---|
| Oracle−Random | 19 | 27 | 6 | 68 | -6.7pt | -17.7..+4.4pt | 3.02e-01 |
| Oracle−Rule | 4 | 38 | 21 | 57 | -28.3pt | -37.7..-19.0pt | 5.65e-08 |
| Rule−Random | 7 | 33 | 26 | 54 | -21.7pt | -31.3..-12.1pt | 4.23e-05 |

## Oracle 作弊自证
- 决策点 **1599**、完美信息读取 **1599** 次、平均每次读 **2.6** 名对手手牌
- 样本牌面：[['jiu9', 'lebu6', 'shan2'], ['jiu9', 'lebu6', 'shan2'], ['lebu6', 'shan2']]
- Oracle 每个决策点读取全体存活对手的手牌张数与牌面（完美信息），非规则复读

## 判定（写死判据）
- **判据A**（Oracle−Random ≥0.9 且配对 CI 下界 >0.8）：**不满足**（实测 −6.7pt，CI −17.7..+4.4）
- **判据B**（Oracle−L2 ≥+15pt 且配对 CI 下界 >0）：**不满足**（实测 **−28.3pt**，CI −37.7..−19.0，p=5.7e-08）

## 但本档 Oracle 不构成有效上界（如实报错，按裁定「不得用假 Oracle 冒充上界」）
- 完美信息读取 ✓（1599 次）、一步前瞻 ✓（deepcopy + 执行 + 评分）都实现成功
- **卡点：评分函数设计** —— 仅 3 项线性启发（hp 差 / 手牌净差），
  导致完美信息 Oracle（0.208）反而**显著低于**手写 RuleAI（0.492），差 −28.3pt
- 因此：本读数**不能**用来判「载体策略杠杆低」；它只说明「本档评分启发式弱于人工规则」

## 附带证据（**已按裁定作废，见下方复核补记**）
- ~~Rule − Random = +21.7pt → 载体存在策略空间~~
- 作废原因：RandomFull / RuleAI 无 target_seat，接管**全座位**；只有 OraclePolicy 有 target_seat=0
  → Rule−Random 混杂「seat0 策略」与「对手强度」两变量，不能作为策略空间证据
- 干净替代证据见「复核补记 → 干净配对证据」（p121b_clean_pair.json：Rule−actor = +29.2pt, p=3.11e-08）

## 范围
- Python 载体（DoudizhuGame、normal 模式、技能简化）；120 局/臂；完美信息一步贪心非强 Oracle
- 不外推三国杀可学性、不宣称达标、不宣称失败

## 复核补记（2026-11-28，把关方）
### 读数核对：全部吻合，签字
- 三臂从 detail 重算：Random 33/120=0.275 CI 0.203..0.361；Rule 59/120=0.492 CI 0.404..0.580；Oracle 25/120=0.208 CI 0.145..0.289。
- 三对配对逐位吻合：Oracle-Random -6.7pt p=0.302；Oracle-Rule -28.3pt p=5.65e-08；Rule-Random 配对函数签名 paired(A=rule,B=random)，diff=B-A=random-rule=-21.7pt，故 Rule-Random=+21.7pt（仅B33=random独胜、仅A7=rule独胜），与报告一致。
- 作弊自证 1599/1599 读取、均读 2.6 名对手手牌、有牌面样本 → 非规则复读，签字。判据 A/B 不满足且如实报错「Oracle 非有效上界」，符合裁定，签字。

### 关键设计缺陷：三臂对手不一致，Rule-Random 不是干净对比（认领133）
- RandomFull 与 RuleAI 均无 target_seat：DoudizhuGame 把同一个 strat 应用到所有座位 → Random 臂全员随机、Rule 臂全员规则；只有 OraclePolicy 有 target_seat=0 → Oracle 臂是「seat0=oracle + 对手 RuleAI」。
- 后果：Oracle-Rule 干净（对手都 RuleAI，只换 seat0）；但 Rule-Random 对手强度不同（Rule 臂对手 RuleAI、Random 臂对手随机），+21.7pt 混杂「seat0 策略」与「对手强度」两变量 → 不能单独用来证明「策略对胜负有大影响/载体存在策略空间」。主AI 把它列为「不受 Oracle 缺陷影响的可信证据」不成立。
- 我上档话术只写「Random=全阶段随机」，没写死「非目标座位仍为 L2 RuleAI、只换 seat0」→ 认领133。

### 但结论用另一条干净证据成立（把关方补做）
- 交叉配对 p121 rule(seat0=RuleAI,对手 RuleAI) vs p120 A(seat0=训练 actor,对手 L2 RuleAI)，同 120 seed、对手同为 RuleAI、只换 seat0：
  仅Rule=39、仅actor=4、皆胜=20、皆负=57；Rule-actor=+29.2pt，McNemar 精确 p=3.11e-08，显著正向。
- 产物 engine/output/p121b_clean_pair.json。这是干净的「同对手只换 seat0 策略」证据：规则策略显著强于训练所得 actor，与 P101/P102「动作层变、赛制层赢不了」一致 → 瓶颈在学习/表示，不在「载体无策略空间」。结论方向签字，证据换成这一条。
- 严格范围：仅限 Python 载体，不外推三国杀可学性。


## 话术纪律（写死）
凡「三臂/多臂对比」，**非目标座位一律 L2 RuleAI，只换 seat0**；否则必须显式标注「对手也变」，且不得据此类对比下策略结论。
