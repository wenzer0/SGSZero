# P100i 整局固定策略对比（Q2 新判据）进度 2026/11/23 22:26:47（关电存档）

## 判据（P99 Q2 件2）
- 策略A=优先进攻牌，策略B=优先防御/过；整局每个 chooseToUse 都按同一规则选
- 同批发牌 seed 各跑 N=30/臂，记录 done/victory/uc，两臂整局胜率 ± Wilson CI95
- 判据：差>=10pt 且 CI 不跨 0 且至少一臂偏离 auto 基线 → 接口层有策略可学信号
- 两臂都≈基线 → 带范围上报 chooseToUse 单接口层未检出信号，交拍板
- 吞吐硬约束：多实例并行（6-8 gpm），吞吐没解决前不谈 RL 闭环

## 脚本（bot/p100i_policy_arms.mjs）状态：就绪，机制已验证
- createGym+260s reset race+每帧 AUTO_ONLY 驱动+冻结40s判弃+Wilson CI
- 冒烟 N=6 三臂并行曾成功：A 6/6、B 5/6、BASE 4/6（15 局有效）
- collect 按臂分文件 p100i_policy.A/B/BASE.json（避免三臂并发互相覆盖）

## 环境调试记录（本会话踩坑，勿重复）
- 误删 .edge_h7（唯一验证过热 profile）→ 用 .edge_pol_9223/9224 副本恢复
- 深坑：headless 下「更新保护」等劫持扩展 getFileList 读 lib.node.fs undefined → 异常炸穿对局
- 曾加 P100i fix2/fix4/fix5（清缓存/服务器拦截/require桩）→ 反而更糟（每次现象不同）
- 最后一次操作：p87_static.js 已恢复为冒烟成功时的原版形态（grep P100i=0 干净）
- 下一步：用 .edge_pol_9223 副本恢复 .edge_h7 + 重启 8089/9222，复测 A 臂 N=2-3；若复现冒烟成功则直接上三臂 N=30

## collect 现状
- A: 无
- B: 1 done / 1 局
- BASE: 无
- 合计: 1 局（全为机制验证，无正式 30/臂样本）