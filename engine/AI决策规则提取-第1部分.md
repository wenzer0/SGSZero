# AI优化 决策规则提取报告（移植蓝本·第1部分）

> 来源：`extension/AI优化/extension.js`（10966行）子代理精读。
> 状态：第1份（钩子/决策规则）已回；第2份（核心 get.* 评分函数）进行中。

---

## 一、重大结论：它没"重写"评分函数，是靠三类注入

**AI优化 没有重写 get.effect / get.value / get.useful / get.damageEffect / get.order / lib.sort**（grep 零定义）。
改判靠三类注入：
1. **技能 `ai.effect.player/target` 返回 `'zeroplayertarget'` 或多维数组** — 无名杀核心把所有技能 ai.effect 累加进 get.effect → 特殊返回值 = "否决/加权这次判定"（影响全局，charlotte 常驻技能）
2. **mod.aiOrder / aiValue / aiUseful** — 只调出牌顺序/存牌/弃牌价值
3. **per-card 覆写 ai 对象** — order/useful/value/result/wuxie/tag（挂单牌）

→ **移植方式明确**：不是重写整个决策引擎，而是把它的"决策分支表"搬进引擎 AI 的对应判断点。

## 二、关键：斗地主模式 attitude 无覆写（重大简化）

- `lib.get.attitude` 整体替换**只限 identity（身份局）**（L1779 门控）
- **斗地主：无 get.attitude 覆写**；地主保护走**卡牌级** `game.boss/trueZhu/falseZhu` 残血判断
- 身份局那套 **storage.yi..ba 态度学习 / 内奸跳身份** —— 斗地主用不上，**不移植**

→ 引擎现有的 attitude 基础（同阵营+10/敌-10）**就是斗地主正确的**，不需大改。已接入验证过。

## 三、可直搬的纯规则（引擎直接编码）

### 砍不砍得动（_shyg_qjAi.ai.effect L1818-2064）
- 免伤：`nodamage` 挡无属性伤害；`nothunder` 挡雷；`nofire` 挡火 → 'zeroplayertarget'
- 藤甲3+无属性杀→无青釭/朱雀→不能打；藤甲2+属性杀→鼓励打(+1)；仁王+黑杀→不能打
- 酒杀打对方闪-1.5；八卦 return 1；对方闪≤1→-0.5；对方0手牌→+1（杀价值高）
- 打1血敌人→[0,-2.5,1,1]（特别想打）
- 横置：我方被连≥敌方且我方有1血被连→属性牌不碰；主公被连≤3血→不碰属性

### 出牌优先级（per-card order 覆写）
- huogong 9.2 最高、tiesuo 7、juedou 5、wanjian=杀+0.5、nanman=杀±0.5、jiu=杀+0.2
- aiUseful：血≥3 无懈+1/桃+5/酒+3；闪 useful [7,5.1,2] 且八卦/仁王×0.8

### 目标选择（shyg 拆/顺打分 lib.aiyh.ai.discard L8713-8899）
- 拆：check=[-1, 敌1.3/友-1.3, 敌2.5/友-2.5] 手牌/装备/判定三区
- 顺手/摸牌给队友高价值（att>0?0.52:1.28 + 0.015*att²）
- 杀目标：按 get.effect(b,sha)-get.effect(a,sha) 排序挑最优

### 响应决策（留闪 L2065-2159）
- 恰1张闪+对方还能出杀+自己hp≥2+非30+免闪条件 → 主动留闪（不出）
- 决斗出杀：对方无杀/自己1血→不出；否则按 order 出

### 无懈（_shyg_wuxie L2160-2214 + per-card）& 桃救人（tao.ai L2386-2643）
- 仅1张无懈时不乱打：伤害牌打忠/主且主>2血才放；拆/顺打队友就无懈
- 桃救人：反贼必不救(return 0)；忠/主/跳忠内按身份救
- **斗地主简化**：只分 zhu/fan → 队友救、地主不救（引擎已有），boss 残血保护

## 四、移植到引擎的映射（改哪）

| AI优化 机制 | 引擎落地 |
|---|---|
| ai.effect 否决 | effects/can_use 目标价值过滤（藤甲/仁王/免伤标签） |
| per-card order | ai.py 出牌优先级表（huogong9.2/tiesuo7/juedou5...） |
| discard 三区打分 | ai.py 拆/顺目标选择（敌牌多优先+判区权重） |
| reserved_shan 留闪 | ai.py respond：留闪条件表 |
| _shyg_wuxie | ai.py wuxie：仅1张不乱打 + 伤害牌规则 |
| tao 救人 | ai.py save：zhu/fan 身份（已有+boss保护） |

## 五、待第2份报告（核心 get.* 评分函数）后合并
- get.effect 分层计算链（damageEffect/recoverEffect/value）
- get.value/get.useful 对基本/锦囊/装备如何定值
- rawAttitude 斗地主确认

## 工程更新
- 已完成 attitude 基础 + 接入（见 AI移植工程.md）
- **斗地主不需要身份局那套复杂态度** → 工作量从"3-5天"降为"约2-3天"（只做卡牌决策表 + 响应/无懈 + 目标选择）