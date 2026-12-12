# P113 身份模式门禁 · 读数与判定

## 改动
- p90_gym 新增 `mode` 参数（reset 内 saveConfig('mode', mode)），默认 doudizhu，本档传 identity
- 身份模式 me 有**自有实例方法**覆盖原型 → hook 必须同时包装 `game.players[i]` 的实例方法（否则 proto hook 不触发，实测 use=0）
- 多事件 hook：chooseToUse / chooseToRespond / chooseToDiscard 三类均注入（ai1/ai2/result=ai）

## 门禁读数（N=10）
- **起局：9/10**（判据 ≥8/10 ✓）
- **完整局：7/10**
- **hook 触发**：chooseToUse=96、chooseToRespond=17、chooseToDiscard=13，注入=86
- **牌级因果：62/75 = 0.827**（判据 ≥0.8 ✓）

## 终局四证（样本，身份模式 5 人局）
| seed | stOver | me身份 | round | players | 存活 |
|---|---|---|---|---|---|
| ig100 | True | nei | 4 | 2 | 0 |
| ig101 | True | fan | 4 | 2 | 0 |
| ig103 | True | fan | 12 | 1 | 0 |
| ig104 | True | fan | 5 | 1 | 0 |
| ig106 | True | fan | 6 | 2 | 0 |

## 关键机制修正
- 首轮 3 局冒烟 hook 计数全 0：诊断发现 `lib.element.player.chooseToUse` 已被包装（useHooked=true），但 `game.me` 有 hasOwnProperty 为真的实例方法，遮住了原型
- 修法：包装原型后，再遍历 players，把自有实例方法指回已包装的原型 → 同批 3 局即触发 use=57/resp=10/disc=3、因果 0.864

## 判定（件3）
- 起局 9/10 ≥8/10 ✓；hook 三类事件全触发 ✓；因果 0.827 ≥0.8 ✓；完整局 7/10 ✓
- **门禁通过**，具备进训练探针的条件
- 训练规模/网络判据待用户给出，未自行启动

## 公开信息口径（身份模式）
- me 的观测不含他人身份（our hook 打分只用 own 手牌 + 7 维 φ，未使用 identity 字段）
- 手牌数按座位记（proof.players[].handCount），未沿用斗地主 zhu/fan 二值语义

## 范围
- 本机 headless 单机身份模式（5 人局）、P87 静态服务 + CDP、多事件 Q1 hook
- 不外推斗地主结论、不外推三国杀可学性