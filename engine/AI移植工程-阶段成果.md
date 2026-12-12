# AI移植工程·阶段成果（关键发现：记录桶与少记bug）

> 日期：2026-10-30 晚
> 结论速览：**核心评分/决策规则的源码事实已取回；发现并修复了「出牌动作少记」数据bug；分布对比的统计口径已校准。**

---

## 一、源码事实已取回（两份子代理报告）

1. **AI优化 扩展**（10966行）：没重写 get.* 评分函数，靠三类注入（技能 ai.effect 否决 / mod.aiOrder-aiValue 钩子 / per-card ai 覆写）。**斗地主无 attitude 覆写** → 身份局那套态度学习不移植。
2. **核心 get.* 函数**（game.js 行号验证）：
   - rawAttitude（斗地主= mode/doudizhu.js:1948-1951）`同阵营+10 / 敌-10` —— 与 engine/attitude.py 一致 ✅
   - effect 完整链（65382-65551）：result → 技能 ai.effect 修正 → threaten/hp/手牌状态修正 → zeroplayer/zerotarget → 加权求和 final=result1*att(viewer,player)+result2*att(viewer,target)
   - value/useful：查 info.ai.value||basic.value（数字/数组-下标同名第i张/函数三形态），装备走 equipValue
   - 卡牌精确 order：无中7.2/顺手7.5/过拆9/南蛮9/万箭9/决斗5/杀3.05/桃2/乐1/闪电1；装备兜底 order=8+equipValue/20
   - 卡牌 value/useful：杀[5,3,1]、闪[7,5.1,2]、桃[6.5,4,3,2]、装备八卦7.5/仁王7.5/连弩函数式等

## 二、重大发现①：记录桶不对齐（分布对比被污染）

- 真实 bot.js 的 kind = 无名杀 choose* 函数名；**杀→闪 = chooseToUse(evt=sha)**、**_wuxie/_save 也是 chooseToUse**
- 引擎原来把所有响应记成 chooseToRespond → 引擎 respond 占比虚高（33.5pt 差是假差）
- **修复后**（ai.py 桶对齐）：chooseToRespond 差 22.1→3.4% vs 真实 4.3% = **0.9pt ✅**

## 三、重大发现②：出牌动作少记 bug（核心）

- 引擎 use_phase_action 里大量 `game.use_card` 直接调用 **没有 record()**，只有 _play 包装的杀/转化记了
- → 自对弈数据里出牌动作少记 ~3x，之前的"出牌占比 42%"是统计假象
- **修复**：加 `_use_phased()` 包装（use_card + 补记 phaseUse），替换 play 方法内所有直接调用
- **修复后**：phaseUse 出牌占比 42.1% → **68.5% vs 真实 71.7%（差 3.2pt ✅），引擎每局出 60 张（真实 37）**

## 四、修复后分布对比（check_dist）

| 指标 | 引擎 | 真实 | 差 |
|---|---|---|---|
| chooseToUse 占比 | 87.4% | 70.8% | 16.6（引擎出牌更多） |
| chooseToRespond | 3.4% | 4.3% | **0.9 ✅** |
| chooseToDiscard | 6.8% | 6.8% | **0.0 ✅** |
| phaseUse 出牌占比 | 68.5% | 71.7% | **3.2 ✅** |

## 五、校准后的目标认知

- **响应/弃牌与真实已完全对齐** → 引擎 "补任务D响应决策数据" 的原始目标**已达成**（chooseToRespond 0.9pt）
- chooseToUse 占比偏高（引擎 87 vs 真实 71）：引擎每局出牌更多 —— 真实 AI 有"保牌"（order/effect 权衡该不该打），引擎偏"有就打"
- 若不追求完全一致：训练仍用真实数据（方案A），任务D用引擎数据已达标
- 若要逼近真实出牌频率：需在 ai 加"牌值评估后决定留不留"（keep_value 已在 ai_rules，未接入出牌决策）

## 六、当前引擎文件状态

- 全部语法 OK；对拍回归 issue=0；双模式冒烟 0 异常
- 新增：engine/attitude.py、engine/ai_rules.py、engine/check_dist.py、engine/AI决策规则提取-第1部分.md
- 改动：ai.py（记录桶+_use_phased+高价值锦囊优先+目标打分）、mode_doudizhu/effects（earlier 军争）
- 临时补丁脚本已清理