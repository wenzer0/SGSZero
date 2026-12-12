# arXiv 预印本提交清单

> 适用：只发预印本、不投会议。
> 目标：过 moderation、编译成功、不被第一眼挑出硬伤。

---

## 一、上传前必须做的两件事（已替你改好一处）

### 1. 「we release」改成了「we will release」✅ 已改

原文写 `We release the state encoding, training pipeline, and validation protocol`，
但你并没有仓库链接。预印本里这句话是**可被要求兑现的承诺**，而且审稿人/读者点开找
不到会直接扣信任分。

已改为：`We will release ... with the next revision of this preprint ... we will share
checkpoints and logs on request.` 并新增一节 **Data and Code Availability**，
说明第三方客户端不随文分发、数据受其许可约束。

### 2. 你要自己决定的一件事：要不要现在就把仓库放上去

如果 30 分钟内能建一个 GitHub 仓库（哪怕只有 `src/tok/`、`src/train/` 和
`训练方案.md` 里那 13 项校验脚本），把链接填进 Data and Code Availability
会显著提高可信度。**没有也不影响过 moderation**，只是少一个加分项。

---

## 二、arXiv 表单逐字段（直接抄）

| 字段 | 填什么 |
|---|---|
| **Title** | `SGSzero: Training a Compact Sanguosha Agent via Privileged Rule-Based Supervision` |
| **Authors** | `Evan Wen` |
| **Primary category** | `cs.AI`（人工智能，最匹配） |
| **Cross-list** | `cs.LG`（机器学习，建议加）；可选 `cs.GT`（博弈论） |
| **License** | CC BY 4.0（想要被广泛引用选这个）；想保留更多权利选 arXiv 默认非独占 |
| **Comments** | `4 tables, no figures. Code and checkpoints to follow.` |
| **Journal-ref** | 留空 |
| **DOI** | 留空 |

### 为什么 primary 选 cs.AI 不选 cs.LG

cs.LG 的新账号**更常被要求 endorsement**，cs.AI 相对宽松。你只有一个任务、一个模型，
两者都站得住，选阻力小的。

---

## 三、摘要字段：`%` 必须转义（这一步最容易翻车）

arXiv 的 abstract 框按 LaTeX 处理，**`%` 会被当成注释，后面的字全部丢掉**。
你摘要里有 6 个百分号，不转义会被截断成：

> ...reached 83.9

下面这段是转义好的，**整段复制**：

```
An agent that runs on a player's own machine has to decide from the information that
player can see, and it has to decide quickly enough to keep up with the game. These two
requirements are easy to state and awkward to satisfy at the same time, because the
information that makes training easy is normally the information that deployment removes.

We ran into this problem while training a Sanguosha agent. Our handcrafted rule engine
scores every card in hand by its utility. Supplying those scores to a small Transformer as
input features produced a model that reached 83.9\% accuracy on held-out data and 35.3\%
when we replayed the same checkpoint with the deployment tokenizer, which never emits the
scores; it had learned to read the score rather than the position. Distilling the scores
into an auxiliary head, trained alongside the policy and removed before deployment,
recovers most of the loss: 80.9\% on the same sub-task with 1.76M parameters and CPU
inference.

Three further results were less expected. Hyper-parameter search was unproductive; seven
configurations all landed between 72\% and 73\%, whereas a 7.6\% increase in the training
set moved accuracy by 5.3 points. Almost all remaining errors are low-confidence boundary
decisions (89\%) rather than systematic misunderstandings of the game. And the aggregate
metric concealed a weak subgroup, hands without an attack card, where the model sits 17.2
points above baseline once valuation supervision is present and the auxiliary head adds a
further 3.6.
```

---

## 四、编译风险：`orcidlink`

你的导言区用了 `\usepackage{orcidlink}`。arXiv 的 TeX Live 通常带这个包，但**如果编译失败，
第一嫌疑就是它**。备用方案是把这两行删掉：

```latex
\usepackage{orcidlink}          % ← 第 16 行，删
Evan Wen\,\orcidlink{0009-0005-7254-8002}\\   % ← 改成 Evan Wen\\
```

顺带一句：预印本阶段 ORCID 图标不重要，`Evan Wen` 名字拼对更重要。

### 本地没 LaTeX，怎么先验一遍

两个办法，任选：

1. **Overleaf**（零安装，推荐）：新建 Blank Project → 粘贴 `main_revised.tex` → Recompile。
   能看到 PDF 就说明 arXiv 也能过。
2. **arXiv 自己会编译**：直接上传，编译失败它会 hold 住并让你下载 `.log`，
   不算提交成功，可以改了重传。**没有惩罚**。

---

## 五、上传哪些文件

只有一个 `.tex`，没有图、没有 bib 文件（参考文献内嵌在 `thebibliography` 里）。

```
main.tex          ← 你上传的就是这个（先按第六节改名）
```

**不要**上传 `.aux` / `.log` / `.pdf`（PDF 可选，但 arXiv 会自己编译，重复上传反而可能不一致）。

---

## 六、上传前 5 分钟自检

### 1. 改名并确认结构

```bash
cd "/d/work buddy/2026-10-27-17-32-18/paper"
cp main.tex main_orig.bak          # 保留你的原稿
cp main_revised.tex main.tex        # 换成修订稿
```

### 2. 三行命令确认没坏

```bash
# 引文闭合（应输出两个空列表）
grep -o 'cite{[a-z0-9,]*}' main.tex | sort -u | wc -l
grep -o 'bibitem{[a-z0-9]*}' main.tex | sort -u | wc -l

# 不该再有任何 TODO
grep -n 'TODO' main.tex
```

最后一次核对结果（我这边的）：

```
cited keys  : 13
bibitem keys: 13
cited, undeclared: []
declared, uncited: []
braces 255/255    begin/end 13/13    TODO: False
```

### 3. 确认摘要里的 `%` 都转义了

```bash
grep -o '[0-9]\.[0-9]\\%' main.tex | head
```

---

## 七、moderation 与 endorsement

- **新账号投 cs.* 常需要 endorsement**。不是你的问题，是 arXiv 的防滥用机制。
  卡住时的正规做法：在提交页点 "Request endorsement"，系统会给你一个 endorsement code，
  拿给有资格的人（合作者、读过你代码的人）去点。
- **moderation 一般 1–2 个工作日**。预印本通过前不算正式上线，但**时间戳从提交算**。
- 常见被 hold 的原因：非英文学术内容、疑似综述灌水、明显的模板套壳。
  你这篇是单一任务的实证研究，属于最不容易被 hold 的类型。

---

## 八、发出去之后：唯一会被人问的那个问题

预印本没人审，但**会有人读**，而读的人第一个问题一定是：

> "这个 80.9% 是和规则引擎的一致率，那它打牌到底赢不赢？"

你现在**没有答案**。这不是硬伤（预印本允许工作未完成），但建议做两件事之一：

1. **在 Limitations 里主动写一句**：我们测量的是对教师的行为一致性，不是对局胜率，
   后者需要与引擎对局评估，是下一步工作。（诚实，成本 0）
2. 或者花半天跑个 500 局，把胜率补进 v2。这是最划算的一次投入。

我建议**至少做第 1 条**——主动说出来是坦诚，被读者先说出来是被动。
现在的 Limitations 已经写了 "the student inherits its strategic ceiling"，方向对，
但没点明「我们没有测胜率」。加半句会更稳。
