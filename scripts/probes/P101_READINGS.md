# P101 训练信号探针 · 读数与诊断 2026/11/24 15:24:51

## 管线（已建成）
- 策略：softmax over 候选牌，score=w·φ(card)，φ 7 维（bias/杀/攻锦囊/防御/装备/其他/点数归一）
- 接线：Q1 已证 chooseToUse 创建时 hook（写 ai1/ai2/result=ai）
- 训练：REINFORCE，episodic reward 胜+1/负-1，running-mean baseline，LR=0.05，TEMP=1.0
- 每局落盘：victory/reward/uc/injects/decisions/entropy/logprob/gnorm/baseline/w
- 探针汇总：前1/3 vs 后1/3 的 reward、loss(-logπ)、熵，reward~步序 Pearson r

## 冒烟读数
- 尝试局数：4（p101）＋ 环境验证多轮（p100i A 各 2-3 局）
- 完成局数：0（全部 40s 冻结判弃；0 次参数更新；无 loss/reward 曲线）

## 环境退化证据（起局能力失效）
- 冻结 dump 恒为 hook:n / players:0 / chain:["?"] → 页面崩回主菜单，未进入对局
- 对照：v3 时同脚本同 profile 跑出 A 17 done；当前 0/2
- 全新 profile：热身报 game did not start in reset（inGame 120s 未达 players>0）
- 服务器拦截 404 实验：pack 加载不完整（all.mode 缺 doudizhu）→ directstart 不消费 → 不起局，已撤
- 清 localStorage 扩展缓存：无效（引擎走 game.import 文件路径）
- 已试 profile：.edge_h7 / .edge_pol_9223 / .edge_pol_9224 / .edge_t2 / 全新 .edge_f2 —— 全部不可用

## 追加：getFileList 打桩实验（最后一次环境尝试）
- 做法：PRE load 时覆写 game.getFileList 为安全桩（返回空列表），不改扩展加载/pack
- 结果：热身 0/1/2 轮分别报 no me decision point: over / game did not start / cdp-timeout navigate，仍未起局
- 结论：崩溃源不止 getFileList 单点；环境已无可用 profile 源

## 硬结论
- 训练管线代码建立完成（策略参数化/REINFORCE/埋点/汇总判定）
- 有效对局 0 局 → 参数更新 0 次 → 无 loss 曲线、无 reward 趋势，探针未产出读数
- 该结果只描述数据采集前置失效；不构成对策略可学性的任何判断