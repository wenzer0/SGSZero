# tokenizer：把对局记录变成模型能吃的序列

> 这一步做完，`bot/dataset.jsonl` 里那些 JSON 就能直接喂给模型了。

---

## 一句话原理

一条记录 = 一个决策点。我们把它拆成两段：

```
状态序列（模型输入）  →  token id 列表
动作序列（要学的答案） →  token id 列表
```

**状态和动作都编码成 token，不用固定长度的向量。** 这是为了后面接指针网络——动作不是从几千个固定选项里挑一个，而是在「当前这手牌 + 这几个目标」这些 token 上直接打分。

---

## 编码长什么样

真实样本，解码后：

```
状态：
[BOS] KIND:chooseToUse EVENT:phaseUse DECK:141-160 ROUND:1 SEAT:1
[SELF] GEN:lvmeng HP:5 MAXHP:5 ID:zhu
[HAND]
  CARD:wanjian NUM:1 SUIT:heart
  CARD:cixiong NUM:2 SUIT:spade
  CARD:sha     NUM:3 SUIT:club
  CARD:tao     NUM:9 SUIT:heart
  CARD:sha     NUM:10 SUIT:club
  CARD:shan    NUM:11 SUIT:diamond
  CARD:shandian NUM:12 SUIT:heart
[OTHER] GEN:xiahoudun HP:4 MAXHP:4 HANDCNT:4 ID:fan
[OTHER] GEN:xf_yiji   HP:3 MAXHP:3 HANDCNT:4 ID:fan
[EOS]

动作：
ACT_USE CARD:cixiong NUM:2 ACT_TARGET GEN:lvmeng
```

读法：**吕蒙（地主，5 血）出牌阶段，手里 7 张牌，牌堆剩 141-160 张，另有两个农民各 4 张手牌。它选择打出【雌雄双股剑】（点数 2），目标是自己。**

> 打出武器牌指向自己 = 装备它。这个动作在数据里就是这么记的。

---

## 三个设计决定

### 1. 一张牌 = 三个 token（牌名 + 点数 + 花色）

不是把 `sha7` 当成一个原子符号。

因为**裴秀那类技能要看点数关系**（倍数、约数、大小）。如果把 `sha7` 压成一个符号，模型永远学不会"7 和 14 的关系"——它只看到两个毫不相干的 ID。

### 2. 手牌先排序再编码

按「点数 → 花色 → 牌名」排序。

手牌是**集合**，不是序列。不排序的话，同一手牌换个顺序就是另一个输入，模型会去学根本不存在的顺序规律。

### 3. 别人的手牌只给张数

`HANDCNT:4`，不给具体是什么牌。

这是规则规定的隐藏信息，给了就是教模型作弊。

---

## 词表只有 295 个 token

```
结构   11 个   [BOS] [EOS] [HAND] [EQUIP] [JUDGE] [OTHER] [SELF] [PAD] [UNK] ...
动作    9 个   ACT_USE ACT_TARGET ACT_PASS ACT_BOOL_T ACT_BOOL_F ACT_CHOOSE ...
牌名   44 个   CARD:sha CARD:shan CARD:tao CARD:wanjian ...
武将   31 个   GEN:caocao GEN:peixiu ...
数值   ~120 个  NUM:1-13 HP:0-20 ROUND:0-20 SEAT:0-8 IDX:0-10
其它   ~40 个  EVENT:* ID:zhu ID:fan DECK:* KIND:*
```

**为什么这么小**：输入里没有像素、没有自然语言。一张牌就是"点数 5、红桃、杀"三个离散值，信息量本来就极小。所以模型不需要大——**d=256、6 层、约 4M 参数就够**，CPU 上一次前向亚毫秒。

用 3B 模型反而是灾难：自对弈时推理会把引擎卡死。

---

## 怎么跑

```bash
# 全量编译
python src/tok/build.py

# 只用带 event 字段的新数据（信息更全，但量少约 35%）
python src/tok/build.py --new-only

# 自定义路径
python src/tok/build.py --src bot/dataset.jsonl --out data
```

产出：

| 文件 | 内容 |
|---|---|
| `data/vocab.json` | 词表（295 个） |
| `data/train.jsonl` | 训练集，每行 `{gid, kind, tokens, action}` |
| `data/val.jsonl` | 验证集，**按对局切分**（同一局不会同时出现在两边） |
| `data/stats.json` | 统计 |

---

## 当前统计（27299 条原始记录）

```
词表大小        295
可用样本        27328 条
训练 / 验证     326 局 / 17 局
状态长度        平均 38.5，中位 39，95% 在 51 以内，最长 69
UNK 率          0.006%     ← 基本等于零
超长丢弃        0 条
```

动作类型分布：

| 动作 | 占比 | 含义 |
|---|---|---|
| `ACT_USE` | 57.0% | 出牌 + 指定目标 |
| `ACT_BOOL_F` | 24.7% | 选「否」 |
| `ACT_BOOL_T` | 12.1% | 选「是」 |
| `ACT_CHOOSE` | 5.4% | 选按钮 |
| `ACT_PASS` | 0.7% | 主动放弃 |

> `ACT_BOOL_F` 占 1/4，说明**"什么都不做"是最常见的正确决策**。这个比例很健康——如果全是 `ACT_USE`，说明 AI 在乱出牌。

---

## 下一步接什么

**训练时**，最简单的做法是把它当分类任务：

```python
# 输入：tokens（38 个左右）
# 输出：action 的第一个 token（5 类：USE / BOOL_T / BOOL_F / CHOOSE / PASS）
```

先只学这 5 类的分类头，跑通了再加"具体出哪张牌、打谁"的第二级。

**为什么分两级**：一次就学"出哪张牌 + 打谁"的组合空间是千万级，样本根本不够。先学"该不该动"，再学"动哪个"，两级都收敛得快。

---

## 已知限制

| 限制 | 影响 | 什么时候处理 |
|---|---|---|
| 老 schema 记录没有 `EVENT` / `EQUIP` | 状态信息少一截 | 用 `--new-only` 可以过滤掉 |
| 没有历史动作序列 | 每条是独立快照，不知道上一手打了什么 | 做序列模型时才需要 |
| 没有胜负标签 | 现在只能做模仿学习，不能做强化学习 | 训练前从 `_status.over` 补 |
| `chooseCardButton` 等少数类型编码较粗 | 约 0.5% 样本 | 量少，先不管 |
