# 任务D（响应决策）训练方案

> 前置：V10（任务A）训练中；引擎补任务D数据链路已验证闭环（engine/output/taskd_normal_n2000.jsonl）。

## 一、任务D 定义

**响应决策**：被打时"出不出闪/杀"、被锦囊时"打不打无懈"、濒死时"救不救"。
- kind = chooseToRespond（真实 5.2k 条）+ chooseToUse 里的响应事件（杀→闪 _save/_wuxie）
- 目标：模型根据可见状态判断"该响应/不该响应"

## 二、数据来源（混合）

| 来源 | 条数 | 说明 |
|---|---|---|
| 真实采集 chooseToRespond | ~5.2k | bot/dataset.jsonl, gid 全段 |
| 引擎自对弈 chooseToRespond | ~8.3k | taskd_normal_n2000.jsonl（已验证可 build, unk 0.0%）|
| 可选择：真实 chooseToUse 里 evt=sha/_wuxie | 数千 | 响应桶（无名杀记 chooseToUse）|

合计约 13-20k 响应样本 —— 足够训练一个响应二分类/多分类。

## 三、产出格式

直接用现有 build 管线：`build.py --src <混合源> --out data_taskd`
- 引擎数据已带 v/turned/linked/marks 全字段（Recorder 已实现）
- 真实数据同样带（bot.js 新版全字段）
- chooseToRespond 记录 result={'bool':True/False, 'cards':[...]}，build 的 encode_action 已兼容（已验证）

## 四、训练配置

- 模型：512×4（与 V10 同配方，价值头）
- 标签：bool → 二分类（响应/不响应）；或带 cards 的分 打什么
- 基线参考：真实响应 bool 分布（出/不出比例）

## 五、验收

- val acc 显著超基线（如真实响应 80% 出 → 基线 80% 无意义，需看"不出"这类的 recall）
- 关键指标：该救不救/该闪不闪 的错误率（漏响应最致命）

## 六、执行顺序（V10 完成后）

1. 混合数据源 build → data_taskd
2. 训练任务D模型
3. 对拍验证：引擎数据+真实数据混合训练后，在真实 val 上评估