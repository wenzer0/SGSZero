# P108 前置档：真引擎稳定起局 + Q1 hook 完整局 + 四证 + 因果臂

## 成功配置（前三次尝试失败的差异）
- 8089: P87_CACHE=3600 P87_RANDSEED=probe1（原版 p87_static.js，无任何 fix）
- Edge: headless port 9222, profile .edge_n1（从 .edge_pol_9223 全新拷贝，去 Singleton 锁）
- 脚本: bot/p108_precheck.mjs（预热 1 次 → 每局 SET_SEED(写 localStorage) + reset(URL 带 seed&唯一v)）

## 读数（两批合计）
- 起局成功：**15/15 = 100%**（N=10 批 10/10、N=5 批 5/5）
- 完整局 done：**13/15 = 87%**（N=10 批 9/10、N=5 批 4/5）
- 注入计数：约 10–10.8 次/局（Q1 创建时 hook 写 ai1/ai2/result=ai 实际生效）
- 牌级因果命中：**46/47 = 0.979**（注入牌 tag vs 实际 useCard 桶牌名，色号归一比较）

## 终局四证（样本）
| seed | stOver | deadAll | alive | round | hp |
|---|---|---|---|---|---|
| p100 | True | True | 0 | 5 | ['sp_wangshuang:4/4', 'lifeng:1/3'] |
| p101 | True | True | 0 | 2 | ['re_sunquan:4/4', 'xizhicai:3/3'] |
| p102 | True | True | 0 | 5 | ['xin_zhuran:5/5'] |
| p104 | True | True | 0 | 9 | ['lvkai:1/4'] |

## 判定（件2）
- 判据：N>=8/10 稳定起局 + 完整局 + 因果命中>=0.8
- 实测：起局 15/15（100%）、完整局 13/15（87%）、因果 0.979
- **前置档通过** → 具条件进件3训练档
- 未通过项：无（唯一失败 2 局为单局冻结，不影响起局与因果）

## 备注
- 前三次尝试（P107）失败的根因在于旧 profile 累积状态与热启序列；本档用全新拷贝 profile + 完整预热序列后恢复
- 本次未做任何服务器/PRE 改动（p87_static.js grep fix=0），未逐项修起局
- 件3 训练档的规模/网络判据等待用户给出，未自行启动