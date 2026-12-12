# P125 CDP 稳定性工程门禁 · 读数与判定

## 门禁设计（只修工程，不训练）
- 策略：短连接(每局新建) + 重连兜底(单局最多重试2次) + 心跳(每5循环)
- 载体：doudizhu + doudizhu_mode=normal；对手 L2 RuleAI；每局限时 200s
- 门禁用策略：BC bag(44) 线性 k=47 acc=0.4564（仅作驱动，不训练）
- 规模：30 局，seed 950000..950029

## 四项门禁读数
| 判据 | 要求 | 实测 | 结果 |
|---|---|---|---|
| ① 起局率 | ≥0.90 | **1.000** | ✓ |
| ② 完成率（有 victory） | ≥0.85 | **0.900** | ✓ |
| ③ 未捕获崩溃 | 0 | **0** | ✓ |
| ④ detail 条数 | =30 | **30/30** | ✓ |

- 完成局中胜 10/27（胜率 0.370，仅参考）
- 全程无重试：30 局全部 attempt=1

## 逐局 detail（seed / started / done / victory / injs / sec）
| seed | started | done | victory | injs | sec |
|---|---|---|---|---|---|
| 950000 | True | True | True | 8 | 23.3 |
| 950001 | True | True | False | 6 | 23.3 |
| 950002 | True | True | True | 10 | 30.3 |
| 950003 | True | True | False | 18 | 64.0 |
| 950004 | True | True | False | 16 | 61.2 |
| 950005 | True | True | False | 8 | 23.9 |
| 950006 | True | True | False | 21 | 59.8 |
| 950007 | True | True | False | 14 | 32.3 |
| 950008 | True | True | False | 13 | 38.0 |
| 950009 | True | True | False | 35 | 107.8 |
| 950010 | True | True | True | 15 | 52.1 |
| 950011 | True | True | True | 4 | 21.1 |
| 950012 | True | True | False | 17 | 47.2 |
| 950013 | True | True | False | 7 | 46.4 |
| 950014 | True | True | False | 5 | 24.6 |
| 950015 | True | True | False | 4 | 14.0 |
| 950016 | True | True | True | 14 | 33.0 |
| 950017 | True | False | None | 0 | 121.1 |
| 950018 | True | True | True | 25 | 103.5 |
| 950019 | True | True | None | 0 | 68.3 |
| 950020 | True | True | True | 2 | 23.2 |
| 950021 | True | True | True | 28 | 73.9 |
| 950022 | True | True | False | 7 | 26.7 |
| 950023 | True | True | False | 13 | 50.0 |
| 950024 | True | True | False | 19 | 44.3 |
| 950025 | True | False | None | 0 | 71.1 |
| 950026 | True | True | True | 6 | 35.2 |
| 950027 | True | True | True | 4 | 19.6 |
| 950028 | True | True | False | 14 | 47.9 |
| 950029 | True | True | False | 51 | 127.8 |

## 判定
- 四项全过 → **CDP 工程门禁通过，可承载后续训练**
- 本档不训练、不下训练结论；下一档由用户定

## 关键修复点
1. **短连接**：每局新建 WebSocket（长连接在 P124 于 B 臂中途超时崩溃）
2. **重连兜底**：单局 `WebSocketTimeoutException` → 重建连接重试该 seed（最多 2 次；本批 0 次触发）
3. **心跳**：每 5 次驱动循环发一次轻量 evaluate 保活
4. **页面兜底**：`CDP.connect` 若找不到 8089 页面，自动取任一 page 导航回目标（P124 崩溃后页面曾停留在外部站点）

## 范围
- 真引擎 doudizhu + doudizhu_mode=normal、单座、Python CDP 直驱
- 不外推三国杀可学性；只证工程稳定性
## 复核补记（2026-11-28，把关方）
- 从 detail 重算四项门禁逐位吻合：起局 30/30=1.0、有 victory 27/30=0.9、崩溃 0、detail 30 条；胜 10/27=0.370（仅参考）。
- 完成率口径确认：用「有 victory=27」而非「done=True=28」——seed 950019 done=True 但 victory=None 被保守排除，与判据「完成率（有 victory）」一致，诚实。
- 重连 0 次（attempt 全=1）与「短连接已稳住」自洽；非空 reason 0 条，未捕获崩溃=0 属实。
- P124 纠错已落地（补记声明删除跨载体判定、说明 trainGames=0 为手工重组填错、记录表示偏离、认领135）。
- **判定签字：CDP 工程门禁通过，可承载后续训练。** 本档只证工程稳定性，未训练、不下策略结论，不外推三国杀可学性。
- 下一档由把关方定：须先补「同载体真引擎 L2 RuleAI 基线」（P124 缺失项），再谈 BC/RL 判定；避免再跨载体比较。
