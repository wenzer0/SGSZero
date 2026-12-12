# 任务 A V7 结果：LUPI 价值头（v 当训练监督）

> 训练时间：2026-10-30
> 数据：data_v7（30684 条带 v 源，**输入=真实可见信息**，v/u 不进输入，只作价值头监督标签）
> 一句话：**80.8-81.8%，达成 80% 目标线。** 价值头把 V6 的 78.2% 拉到 80+，手牌3张弱项 71.8→75.7。

---

## 一、结果对照（同配置 d=256 L=3，验证集 819 条=真实可见输入）

| 版本 | 输入 | 训练监督 | seed7 | seed13 | macro-F1 | 手牌3张 |
|---|---|---|---|---|---|---|
| V5 (83.9%) | 全状态(含v/u+引擎量) | 决策CE | 83.9 | 83.9 | 0.825 | 79.8 |
| **V6 基线** | **真实可见** | 决策CE | 78.0 | 78.4 | 0.760 | 71.8 |
| **V7 价值头** | **真实可见** | **决策CE + 0.5·价值CE** | **80.8** | **81.8** | **0.786/0.796** | **75.7** |

**价值头收益**：V6→V7 提升 2.6-3.4pt（同 seed）。说明"把 v 当训练监督、逼编码器从牌面学价值"是有效的——上线只吃可见信息，成绩还能 80+。

## 二、V7 具体指标（seed13，验证集 819）

- 准确率 **81.8%**（基线 69.4%，+12.4pt），macro-F1 **0.796**
- 混淆：不出 200/62，出牌 95/462（召回 不出 76% / 出牌 83%）

## 三、架构与实现

```
输入（真实可见）→ 共享编码器(Transformer) → 决策头(出/不出)
                                        └→ 价值头(每张手牌 v 分桶 13类)
L = CE_decision + λ · CE_value , λ=0.5
价值头只在训练期用；部署时模型只出决策，输入仍是可见信息
```

实现文件：
- `src/tok/tokenizer.py`：`encode_state_detailed()` 产出 (ids, hand_pos, hand_v)；词表加 TURNED/LINKED/MARK
- `src/tok/build.py`：样本存 `hand_pos`/`hand_v`（每张手牌 CARD token 位置 + v 分桶标签）
- `src/train/data.py`：Dataset/collate 过 hand_pos/hand_v（伴 mask）
- `src/train/model.py`：PolicyNet 加可选 value_head（forward 传 hand_pos 才触发，V6 兼容）
- `src/train/train.py`：--value-head / --v-lambda 参数，L = CE + λ·CE_value

兼容性：不传 hand_pos 时模型行为与 V6 完全一致（自检/旧脚本不受影响）。

## 四、与采集/部署链路的关系

- **已部署**：bot.js 新版（对手装备/判定区本就在记；新增 turned/linked/marks 字段）→ 游戏目录，语法+冒烟验证过
- **待用户开游戏**：开采集后新数据带 turned/linked/marks → 下次重建时这些公开信息也进输入
- 感知层（部署期）：按你补充的"将面装备栏一体识别"定位装备/判定区，OCR/模板匹配转结构化

## 五、复现

```bash
cd /d/work buddy/2026-10-27-17-32-18
# 数据（含 hand_pos/hand_v 标签）
./.venv/Scripts/python.exe src/tok/build.py --src data_v5/source_with_v.jsonl --out data_v7 --new-only
# 训练 V7 价值头
NN_DATA="$PWD/data_v7" ./.venv/Scripts/python.exe src/train/train.py \
  --d-model 256 --layers 3 --epochs 30 --seed 13 --value-head --v-lambda 0.5
# V6 对照（无价值头）
NN_DATA="$PWD/data_v6" ./.venv/Scripts/python.exe src/train/train.py \
  --d-model 256 --layers 3 --epochs 40 --seed 13
```

## 六、交付物

- 模型：`data_v7/taskA_model.pt`（seed13, 81.8%）
- 报告/指标：`data_v7/taskA_report.md` / `data_v7/taskA_metrics.json`
- 数据：`data_v7/`（带 hand_pos/hand_v）
- V5(83.9%)/V6(78%) 模型未动，随时回滚