# P126 真引擎同载体 RuleAI 基线 · 读数与判定

## 设计与口径
- 载体：doudizhu + doudizhu_mode=normal
- seat0：L2 RuleAI（引擎内置，未注入策略 hook）；对手：L2 RuleAI（**同载体**）
- CDP：P125 短连接 + 重连兜底 + 心跳（不改）
- 规模：30 局，seed 950000..950029

## 基线读数
- **胜 13/21 = 0.619，Wilson CI95 0.409..0.792**
- zhu 1/6；fan 12/15
- 无效局 9 局（vic=None：超时/无 overArg）；未完成 5 局（200s 限时）

## 门禁（复用 P125 判据）
| 判据 | 要求 | 实测 | 结果 |
|---|---|---|---|
| ① 起局率 | ≥0.90 | **1.000** | ✓ |
| ② 完成率（有 victory） | ≥0.85 | **0.700** | **✗** |
| ③ 未捕获崩溃 | 0 | **0** | ✓ |
| ④ detail 条数 | =30 | **30/30** | ✓ |
- 门禁结论：**未通过**（完成率 0.700 < 0.85）

## 与 Python 载体 0.492 的比较
- 真引擎同载体基线 **0.619**（CI 0.409..0.792）vs Python DoudizhuGame 0.492（CI 0.404..0.580）
- 点估计差 +12.7pt、两 CI 重叠 → **数值同量级**，但**载体间不可比**（不同引擎实现、技能覆盖、对手逻辑）
- **后续一律用本基线 0.619 作为真引擎侧比较基准**；禁止再拿 Python 数字比真引擎结果

## 判定（本档只出基线数字，不判策略好坏）
- **真引擎同载体 RuleAI 基线：0.619（21 局有效，CI 0.409..0.792）**
- 完成率 0.700 未达 0.85 门禁 → 该基线**带完成率缺陷**：9 局因 200s 限时/无 overArg 被丢弃，可能存在选择偏差
- 建议（不自行执行）：下一档若需更稳基线，可放宽单局限时或补跑缺失 seed；本档不判定任何策略优劣

## 逐局 detail
| seed | started | done | victory | identity | sec |
|---|---|---|---|---|---|
| 950000 | True | True | False | fan | 26.8 |
| 950001 | True | True | True | fan | 41.6 |
| 950002 | True | True | True | fan | 49.4 |
| 950003 | True | True | None | fan | 115.2 |
| 950004 | True | True | False | zhu | 91.8 |
| 950005 | True | True | False | zhu | 26.5 |
| 950006 | True | True | False | fan | 28.2 |
| 950007 | True | True | None | zhu | 87.7 |
| 950008 | True | True | True | fan | 41.0 |
| 950009 | True | True | False | fan | 49.4 |
| 950010 | True | True | True | fan | 78.4 |
| 950011 | True | False | None | fan | 49.4 |
| 950012 | True | False | None | fan | 200.2 |
| 950013 | True | True | True | fan | 42.2 |
| 950014 | True | False | None | zhu | 200.2 |
| 950015 | True | True | None | zhu | 139.7 |
| 950016 | True | True | True | fan | 33.1 |
| 950017 | True | True | True | fan | 35.2 |
| 950018 | True | True | True | fan | 76.8 |
| 950019 | True | True | None | fan | 66.2 |
| 950020 | True | True | True | fan | 43.7 |
| 950021 | True | True | True | fan | 40.8 |
| 950022 | True | True | False | zhu | 105.9 |
| 950023 | True | True | False | zhu | 76.4 |
| 950024 | True | False | None | fan | 72.1 |
| 950025 | True | False | None | fan | 57.9 |
| 950026 | True | True | True | fan | 37.4 |
| 950027 | True | True | True | fan | 19.0 |
| 950028 | True | True | True | zhu | 88.1 |
| 950029 | True | True | False | zhu | 50.8 |
## 复核补记（2026-11-29，把关方）
- 读数重算吻合：起局30/30=1.0、有victory 21/30=0.700、胜13/21=0.619、CI0.409..0.792、zhu1/6 fan12/15。门禁未过（0.700<0.85）诚实报告，签字。
- **措辞纠正**：开头及 query 写「未完成 4 局(200s限时)」有误。detail 实际 done=False 共 5 局（950011/012/014/024/025），其中 200s 限时仅 2 局（950012/950014）；另有 done=True 但 victory=None 共 4 局（950003/007/015/019）；合计 vic=None 9 局。改为「done=False 5 局 + done=True 但无 victory 4 局 = 有效局外 9 局」。
- **判断修正（重要）**：「后续一律用 0.619 作基准」过早。本基线门禁未过、21 局有效 CI 宽 38pt（0.409..0.792）、9/30 局丢弃可能有选择偏差（丢弃局 fan:zhu=6:3 vs 有效局 fan:zhu=15:6）。因此 0.619 只能作**临时参考基线**，不得作为「策略是否超越」的硬判据阈值——否则需超越 38pt 才显著，判据失效。正确做法：先把基线做扎实（补跑无效 seed 或扩样本），再钉基准。
- 载体间不可比的纪律签字：禁止拿 Python 0.492 比真引擎结果。
- 下一档方向由把关方定：优先补基线有效性，不急着用它判策略。不外推三国杀可学性。
