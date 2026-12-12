# P115 victory 口径重证 · 读数与判定

## 方法
- 独立脚本 p115_victory_verify.mjs：**不注入策略**，me 走引擎规则 AI（提高胜侧样本）；只 hook `game.over(arg)` 落盘 overArg
- 旧 p114 产物已隔离到 `_old_p114/`（27 个文件），不混入本批统计
- 引擎口径来源：`mode/identity.js` checkResult 通过 `game.over(true/false)` 表达相对 me 的胜负

## 落盘读数（N=15）
- 起局 15/15；终局有 overArg 13 局
- **overArg = win 7 / lose 6 / 其他 0**（win/lose 两侧齐备 ✓）

| seed | me 身份 | overArg | 引擎原始 arg | round | zhu 存活 |
|---|---|---|---|---|---|
| v1s0 | zhong | **win** | true | 12 | True |
| v1s2 | nei | **lose** | false | 7 | False |
| v1s4 | nei | **lose** | false | 8 | True |
| v1s5 | nei | **win** | true | 6 | False |
| v1s6 | fan | **lose** | false | 6 | True |
| v1s7 | fan | **win** | true | 4 | False |
| v1s8 | fan | **win** | true | 14 | False |
| v1s9 | fan | **win** | true | 4 | False |
| v1s10 | fan | **lose** | false | 10 | True |
| v1s11 | fan | **lose** | false | 23 | True |
| v1s12 | fan | **win** | true | 3 | False |
| v1s13 | fan | **win** | true | 10 | False |
| v1s14 | fan | **lose** | false | 13 | False |

## 阵营结算交叉核对（件2③）
- **主忠胜**：zhong-win（v1s0）时 `zhuAlive=true` ✓ —— 主忠胜=主公存活
- **反贼胜**：fan-win（v1s7/8/9/12/13）时 `zhuAlive=false` ✓ —— 反贼胜=主公死亡
- **内奸胜**：nei-win（v1s5）时 `zhuAlive=false` ✓ —— 内奸终局胜
- 反贼负且 zhu 已死（v1s14）→ 属内奸胜导致反贼同负，与规则一致
- 结论：overArg 与阵营结算规则逐条一致，非 me.alive 代理

## 判定
- 至少 1 局 overArg=win 且 victory=true 落盘：**7 局**（远超要求）
- win/lose 两侧齐备：**7 / 6**
- 阵营规则交叉一致（主忠/反/内三种胜法都有样本）
- **① victory 口径修复通过**（本档）；② 因果修复已于上档通过

## 边界
- 本档只证 victory 口径，不出策略方向结论；reward 修正后 w 轨迹需重跑训练档才可读
- 同一引擎模式切换非换题目；不外推斗地主结论/三国杀可学性