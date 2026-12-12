# 论文稿说明（读我）

## 这是什么

一篇可以直接编译、可以直接传 arXiv 的英文论文初稿，基于你项目里现有的实验数据写成。

文件：`main.tex`（322 行，单文件，无外部依赖）

**一句话定位**：
> 在"只能用人类可见信息"的约束下，用规则引擎的估值当特权信息（LUPI），训出一个 1.7M 参数的紧凑模型，做三国杀出牌决策。

这个定位的好处是——它不是一个"我做了个游戏 AI"的工程报告，而是一个**有明确科学问题**的研究：训练时能拿到的信息，部署时拿不到，怎么办。

---

## 论文结构

| 章节 | 写了什么 |
|---|---|
| Abstract | 问题、方法、结果、三个实证发现 |
| 1. Introduction | 两个约束（可见信息 / 延迟），以及 V5 的崩溃故事 |
| 2. Related Work | 游戏 AI、LUPI、紧凑模型 |
| 3. Problem Setup | 游戏、可见信息表、特权信号 |
| 4. Method | 编码器（含 [SELF] 位置的理由）、价值头 |
| 5. Experiments | 主结果表、部署成本 |
| 6. Analysis | 容量不是瓶颈、数据质量、错误构成、局部塌陷、上限 |
| 7. Limitations | 诚实列出没做的部分 |
| 8. Conclusion | |

四张表：状态特征、主结果、超参扫描、子集对比。

---

## ⚠️ 发之前必须处理的三件事

### 1. 参数量：已实测，1,760,527（1.76M）

直接加载 `data_v8/taskA_model.pt` 统计出来的，不用推算：

```
参数量    1,760,527
fp32 体积  6.72 MB
词表       561
d_model    256
层数       3（ff 512，4 头）
```

论文里已经全部按这个改过：正文写 `1,760,527 parameters`，摘要和结论写 `1.76M`。

**顺带修正一个错误**：我初稿里把词表写成 431，实际是 **561**，已改。

如果你后面换模型，重新跑一次这个命令核对：

```bash
.venv/Scripts/python.exe -c "
import torch
sd = torch.load('data_v8/taskA_model.pt', map_location='cpu', weights_only=False)
n = sum(t.numel() for t in sd.values() if hasattr(t,'numel'))
print(f'{n:,} ({n/1e6:.2f}M)')
print('vocab', sd['emb.weight'].shape[0])
"
```

### 2. 两处引用要你自己补

正文 Related Work 里有一句带 `% TODO(author)` 注释的地方，提到了 LUPI 蒸馏和"特权信息主导表征"这个坑。这两篇具体文献我没法确认，所以留空了。

你项目文档 `训练方案-任务A-V6-拍板版.md` 里有三个链接，正好用得上：

- LUPI 综述：https://simdl.github.io/files/10.pdf
- TPD 教师特权蒸馏：https://bird.bcamath.org/bitstream/20.500.11824/2025/1/TPD.pdf
- MIT LUPI-KDD2019：https://web.mit.edu/lilehman/www/paper/LUPI_KDD2019.pdf

去把这三篇的真实作者、标题、年份、出处填进 `\bibitem`，然后把正文的 `\cite{}` 接上。

### 3. 作者信息：已填 `Evan Wen`

论文里现在是：

```latex
\author{
Evan Wen\\
Independent Researcher
}
```

**没写邮箱**，因为 arXiv 默认不公开邮箱，论文里也可以不写。如果想让读者能联系你，加一行 `\texttt{你的邮箱}`。

arXiv 注册表单对应填：
- First name：`Evan`
- Last name：`Wen`
- Affiliation：`Independent Researcher`

**这个名字查过了，arXiv 上 0 条，没人占用。**

⚠️ 一旦用了就固定下来。以后所有论文、GitHub 主页、简历都用 `Evan Wen`，不要换——换了 Google Scholar 上你的论文会分裂成两个人。

---

## 数据核对表

论文里每个数字的来源，你自己核一遍：

| 论文里的数字 | 出处 |
|---|---|
| 教师 10,966 行手写规则 | 接手交接文档 |
| 词表 431 | tokenizer/build |
| V5 83.9% → 部署 35.6% | 训练方案 V6 §一 |
| V6 78.0–78.4% | 训练方案 §十 |
| V7 80.8–81.8% | 训练方案 §十 |
| V8 80.6–80.9%，F1 0.756–0.762 | 训练结果-V8 |
| 数据 13,536 → 9,470 / 340 | 训练结果-V8 |
| 基线 69.2% | 训练结果-V8 |
| 超参 7 组卡在 72–73% | 训练结果-任务A §三 |
| 数据 +7.6% → +5.3pt | 同上 |
| 错误 98 条：39/50/9 | 训练结果-任务A 误差分析 |
| 校准 95%+ → 98.0% | 同上 |
| 没杀子集 +2.9 → +19.6 | 同上 |
| 过采样 ×3 反而降到 77.9% | 同上 |
| 1.1 万 ≈ 3 万（2.7 倍） | 训练结果-任务A 追加 |
| 贝叶斯上限 99.1% | 同上（1.9% 冲突） |
| 70 秒 / 40 epoch | 训练结果-任务A §六 |
| 13 项校验 | 同上 |

有对不上的地方告诉我，我改。

---

## 关于 PerfectDou（这一节很重要）

我在 arXiv 上搜了一遍，结果是这样：

| 检索词 | 命中 |
|---|---|
| `Sanguosha` | **0 篇** |
| `Legends of the Three Kingdoms` | **0 篇** |
| `DouDizhu`（对照组） | 6+ 篇 |

三国杀的空白成立。但搜出一条必须处理的：

> **PerfectDou: Dominating DouDizhu with Perfect Information Distillation**
> Guan Yang, Minghuan Liu, Weijun Hong, Weinan Zhang, Fei Fang, Guangjun Zeng, Yue Lin
> arXiv:2203.16406，2022-03-30

它提出 **perfect information distillation**：训练时让网络看到所有人的手牌（完美信息），训完再用部分信息执行。原文自己叫 **"perfect-training, imperfect-execution"**。

**这跟你的框架是同一个哲学**——训练时用部署时拿不到的信息。如果不引用它，审稿人第一反应就是"这不就是 PerfectDou 吗"，然后拒稿。

我已经在论文里加了应对，核心是**区分两种特权信息**：

| | PerfectDou | SGSzero |
|---|---|---|
| 特权信息是什么 | 对手手牌（完美信息） | 规则引擎的牌价值估值 |
| 这东西在游戏里存在吗 | 存在，只是看不见 | **根本不存在**，是引擎算出来的 |
| 补的是什么缺口 | **可观测性缺口** | **知识缺口** |
| 把隐藏信息全公开能解决吗 | 能 | **不能**——牌全亮着，网络还是不知道这张牌值多少 |

最后那一行是最有力的辩护：**完美信息蒸馏解决不了你的问题**。就算把所有人的牌摊开，网络仍然要学会"这张杀值几分"。这是知识，不是信息。

论文里已经在三处体现了：
1. Introduction 的贡献列表加了第二条，明确"可观测缺口 vs 知识缺口"
2. Related Work 新开一段专门讲 PerfectDou，并说明两者互补而非竞争
3. 参考文献加了 `yang2022perfectdou`

这样处理之后，PerfectDou 从威胁变成了你的**定位锚点**——有它做参照，你的贡献反而更清楚了。

---

## 怎么编译

本地没装 LaTeX 的话，两个办法：

**A. 用 Overleaf（推荐，零安装）**
1. 打开 https://overleaf.com，新建 Blank Project
2. 把 `main.tex` 全选粘贴进去
3. 点 Recompile

**B. 本地装**
```bash
# 装 TinyTeX（轻量，约 200MB）
winget install MiKTeX.MiKTeX
# 或者下 TeX Live
```
然后 `pdflatex main.tex` 跑两遍（第二遍生成目录和引用）。

---

## 怎么传 arXiv

1. **注册账号**：https://arxiv.org/user/register
2. **可能要 endorsement**：新账号投 cs.AI / cs.LG 有时需要现有作者背书。如果卡住，先投 **cs.AI** 分类，或者找认识的人 endorse
3. **走 submission 流程**：
   - 上传 `main.tex`（arXiv 会自己编译，也可以连编译好的 PDF 一起传）
   - 填元数据：标题、作者、摘要（直接复制 Abstract）、分类
   - 选许可证：建议 **CC BY 4.0** 或 arXiv 默认的 non-exclusive
4. **等 moderation**：通常 1-2 个工作日，通过后就有了永久编号

**注意**：arXiv 有"先到先得"的时间戳，但 moderation 期间不算正式上线。如果特别在意优先权，传之前别公开代码仓库。

---

## 建议的下一步

初稿是"能发"的水平，但不是"发出去不后悔"的水平。差在哪：

1. **验证集太小**（340 条）。审稿人一定会说这个。等数据攒到几万条，重跑一遍，把表 2 更新
2. **只有任务 A**。如果能把任务 B（出哪张牌）也加上，论文会厚实很多
3. **没有 self-play 结果**。这一块加上，"Zero" 才名副其实，故事也完整
4. **没跟大模型比**。这是最有说服力的一张表，但成本也最高

我的建议：**先传 arXiv 占位，然后继续做项目，等自对弈跑出结果了再投会议。**

arXiv 上的版本可以更新（v2、v3），所以不用等完美。
