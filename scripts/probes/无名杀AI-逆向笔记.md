# 无名杀·琉璃版 5.5 逆向笔记

勘察时间：2026-10-27　目标路径：`D:\MotrixDownloads\三国杀·琉璃版5.5【电脑版】（修复清正）\...`

---

## 0. 先说结论

**不用逆向。** 这是 Electron 打包，但游戏源码是**明文目录**，没编译、没混淆、没 asar 打包。

**那个"强 AI"不是模型，是 10966 行手写规则。** 它没有参数，所以**不能训练**——
但它是你现在最缺的东西：一个**能赢的基线**和一个**免费的老师**。

**而且这个版本是理想的训练环境**：`nodeIntegration: true` + `contextIsolation: false`，
注入一个脚本就能直接 `require('fs')` 写文件、直接读内存里的完整游戏状态。
**不需要 OCR，不需要 ADB，不需要 VLM，不需要点击。**

---

## 1. 目录勘察

| 项 | 结果 |
|---|---|
| 打包方式 | Electron 16.0.4，`开始游戏.exe` / `无名杀.exe` |
| 源码位置 | `resources/app/`（**目录，非 asar**） |
| 游戏核心 | `game/game.js` —— **65803 行，2.1 MB** |
| 入口 | `app.html` → `app/redirect.js` 动态加载 `game/{update,config,package,game}.js` |
| 安全设置 | `nodeIntegration: true`、`contextIsolation: false`、`enableRemoteModule: true` |
| 授权 | 无名杀本体 GPLv3；琉璃版是第三方整合包 |

> 顺带：`index.html` 是网页版入口，Electron 版走的是 `app.html`。注入要加在 `app.html`。

---

## 2. "强 AI"到底是什么

**`extension/AI优化/extension.js`** —— 10966 行（另有一个 `extension_old.js` 16529 行的旧版）。

它干的事是**覆盖无名杀的核心 AI 函数**：

| 覆盖对象 | 位置 | 作用 |
|---|---|---|
| `lib.get.attitude(from, to)` | 第 1778 行 | **AI 的"态度值"**——决定它想打谁、想帮谁 |
| `lib.card.*.ai.*` | 散落多处 | 每张牌的价值评估、出牌优先级 |
| `lib.skill.*.content/check` | 大量 | 修那些原本 AI 不会用的技能 |

`get.attitude` 是所有目标选择的根：AI 算"我有多喜欢 B"，正数想帮、负数想打。
原版是个简单公式，这个扩展把它换成了带身份推断的复杂版本（内部调 `xsatt` / `lingatt`）。

配套的工具函数名很能说明它在干嘛：

```
aiyh_neiFan   内奸判断        aiyh_neiZhong  内忠判断
aiyh_neiKey   内奸关键节点     aiyh_fake      伪装/装身份
aiyh_value    牌与技能价值      aiyh_order     出牌顺序
aiyh_reserved 该留什么牌        aiyh_lianhe    联合行动
aiyh_zhuAi    主忠方 AI        aiyh_firstDo / firstKs  先手决策
```

**全是 `if/else` + 启发式权重。没有搜索，没有价值网络，没有自对弈。**
所谓"强"，是作者用一万行代码把三国杀的经验一条条写死了。

> 顺便排除一个误会：`extension/全能搜索` **不是**搜索型 AI，它是搜卡牌/武将目录的工具。

---

## 3. 所以它能不能"训练"？

**不能。** 训练的前提是有一组可调的参数和一个可微（或可优化）的目标。
这 10966 行里没有一个参数——你改一个数，就是改一条规则，不是"训练"。

但它有三种立刻能用的价值：

| 用途 | 怎么做 | 价值 |
|---|---|---|
| **老师**（teacher labeling） | 让它打，记录「状态 → 它选的动作」 | 免费拿到 SFT 标签，量级十万 |
| **基线**（baseline） | 你的新 AI 必须打赢它 | 没有它，你无法判断"训了有没有用" |
| **对手**（sparring） | 直接当陪练 | 比随机强得多，训练信号才有意义 |

上一轮那个实验已经证明了基线的重要性：
自对弈打随机 95%，打三行手写 if 只有 49%。**没有基线，95% 是个幻觉。**

---

## 4. 这个版本为什么是理想的训练环境

### 4.1 能直接读状态（不需要视觉）

`main.js` 里主窗口的 `webPreferences`：

```js
nodeIntegration: true,
nodeIntegrationWithSubFrames: true,
contextIsolation: false,   // 注释写着"必须为false"
enableRemoteModule: true,
```

意味着注入的脚本可以 `require('fs')`，也能直接读 `game` 全局对象：

```js
game.players              // 所有角色
player.getCards('h')      // 手牌，每张有 .name / .number / .suit
player.hp / maxHp
game.roundNumber / game.phaseNumber
player.identity           // 身份
```

**`.number` 就是点数 1–13** —— 上一轮那个裴秀求解器要的输入，这里直接就有。

### 4.2 有内置的极速全自动模式

`game/game.js` 第 54562 行：

```js
if (lib.config.test_game) {
    lib.config.game_speed = 'vfast';
    lib.config.low_performance = true;
    lib.config.animation = false;
    _status.auto = true;
}
```

`game_speed` 的档位是 `['mid', 'vfast', 'vvfast']`。
所以"跑得快"这件事**不需要你自己做**，官方留了口子。

### 4.3 用「斗地主」模式（首选）

**修正**：我最初判断"斗地主是另一个游戏"是**错的**。三国杀的斗地主（二打一 / 欢乐斗地主）
是完整的武将玩法——同一套杀闪桃装备锦囊、选武将、有技能。

`mode/doudizhu.js` 里能看到：
- 地主专属技能【跋扈】`bahu`、【飞扬】`feiyang`（第 1812-1813 行）
- 农民技能【聚众】`juzhong`（第 1829 行）
- 农民阵亡奖惩：另一名农民可摸两张或回一点体力
- 开局叫地主 / 抢地主（1 倍 / 2 倍 / 3 倍）

**「AI优化」扩展对斗地主有专门适配**（`extension.js` 第 473/478/502/521/6295 行），
甚至内置了 `extension_AI优化_dizhu` / `extension_AI优化_nongmin` 两张「地主/农民推荐武将表」。
说明作者专门调过这个模式。

**为什么首选它采数据**：
- 3 人 vs 5 人，一局时间约一半 → 单位时间数据量接近翻倍
- AI 在该模式下适配最完整，标签质量高
- 仍是真三国杀，数据完全有效

**身份局（5 人）作为第二步补充**：`player_number` 默认 5（`game/config.js` 第 262 行）。
它提供斗地主采不到的那类数据——**身份推断**（谁是内奸、该打谁、该装忠臣）。
两者互补：斗地主覆盖牌序/技能/配合，身份局覆盖身份博弈。

### 4.4 让「自己」也变成 AI（托管）—— 这里有坑

**坑：单独设 `_status.auto = true` 不管用。** 原因有两个：

1. 游戏开局时会把它重置掉
2. 如果此刻正卡在「等你出牌」，光改标志**不会让局面继续**——游戏还在等一个点击

**正确做法：调托管按钮的处理函数 `ui.click.auto()`**（`game/game.js` 第 59230 行）。
它做的事远不止设标志：

```js
_status.auto = true;
ui.auto.classList.add('glow');
ui.arena.classList.add('auto');
if (_status.imchoosing && _status.paused) {
    if (ui.confirm) ui.confirm.close();
    ui.control.hide();
    if (_status.event.switchToAuto) _status.event.switchToAuto();
    else { game.uncheck(); _status.event.redo(); }
    game.resume();          // ← 这一步才是让卡住的局面继续的关键
}
```

- 按钮创建处：`ui.auto = ui.create.system('托管', ui.click.auto)`（第 54242 行）
- `game.noAuto` 可以禁用托管（只在第 35049 / 59234 行被**读取**，本包未赋值，所以默认可用）
- **必须反复检查**（bot.js 里每 0.5 秒一次），因为标志会被游戏重置
- 只在 `!_status.auto` 时才调，否则再点一次会把托管**取消**

### 4.5 托管座位 vs 纯 AI 座位：是不是同一个 AI？

**主干路径完全相同。** 唯一的判断在 `event.isMine()`（`game/game.js` 第 32247 行）：

```js
isMine: function(){
    return (this.player && this.player==game.me && !_status.auto
            && !this.player.isMad() && !game.notMe);
}
```

而 `chooseCard` 的分支结构是（第 17877 行起）：

```js
if (event.isMine())            { game.pause(); ...显示 UI 等你点... }
else if (event.isOnline())     { ... }
else                           { ...走 AI... }
```

所以 `_status.auto = true` → `isMine()` 为 false → 直接落入**最后的 AI 分支**，
用的 `ai` 回调和别的座位是**同一份代码**。

**但有 23 处 `game.me` 特判**（`extension/AI优化/extension.js`）。最典型的是
`_aiyh_nhFriends`（第 100 行，「AI 不砍队友」）：

```js
if (lib.config.extension_AI优化_nhFriends != 'off' && ... && player != game.me && ...)
```

`player != game.me` → **这条优化对托管座位不生效**，所以托管座位打队友会更随意。

其余特判多为 UI/流程修复（`fixEQz` / `fixECf` / `fixWj`），不影响策略强度。

**结论**：托管座位 = **同一个 AI，但少了几条补丁**。数据可用，纯度略低。
`bot.js` 给每条记录打了 `isSelf` 标记，训练前筛掉即可；或设 `SKIP_SELF_SEAT: true` 直接不记。

---

## 5. 怎么接进去

**核心思路：一行 script 标签，不要碰 CDP、不要碰 OCR。**

```
1. 备份  resources/app/app.html
2. 复制  bot/bot.js  →  resources/app/bot.js
3. 在 app.html 的 </body> 前加一行：
      <script type="text/javascript" src="bot.js"></script>
4. 重开游戏，F12 打开控制台，看到 [NN] 已连接 就成了
```

控制台里能用的：

```js
__NN.snap()    // 打印当前完整状态
__NN.fast()    // 切极速 + 关动画 + 全自动
__NN.hook()    // 挂载决策记录（包一层 player.choose*）
__NN.save()    // 写到磁盘 JSONL
__NN.stats()   // 看记录了多少条
```

`bot.js` 做的事很朴素：
- 轮询等 `game` 就绪 → 自动开极速
- 把 `lib.element.player` 上所有 `choose*` 方法包一层，记录「决策前的状态 + 决策结果」
- 通过 `fs.createWriteStream` 追加到 JSONL

---

## 6. 几个必须知道的坑

| 坑 | 说明 |
|---|---|
| **会覆盖** | 游戏更新、重装、换整合包都会冲掉 `app.html` 和 `bot.js`。留好备份。 |
| **钩子很粗** | `choose*` 是覆盖面最广的钩子，但返回结构随版本变化。**先跑一遍看输出**，别假设字段。 |
| **别动原文件** | 至少先 `cp -r resources/app resources/app.bak`。改坏了整个包就废了。 |
| **授权** | 无名杀 GPLv3，琉璃版是第三方整合包（含大量社区扩展）。**自己研究没问题，别分发**。 |
| **"全自动"要开托管** | `_status.auto = true` 是全局托管；具体某个座位是否 AI，还要看 `player.isAuto`。 |
| **数据量会很大** | 一次 `choose*` 一条记录，一局几十到几百条。先跑 10 局估一下体积再放开跑。 |

---

## 7. 怎么挂机采数据（**不是让你打**）

这是最容易搞错的一步。**你不该自己打。**

| | 你打 | AI 打 AI |
|---|---|---|
| 速度 | 一天几十局 | 一小时几千局 |
| 覆盖 | 只覆盖你熟悉的局面 | 会走到你想不到的边界 |
| 标签质量 | **不如规则 AI** | 规则 AI 本身就是老师 |
| 疲劳 | 会累、会走神 | 不会 |

而且有个更硬的理由：**你打裴秀还得靠求解器**。你的动作水平低于规则 AI，
拿你的操作当标签是**负价值**——学生会学到你的错误。

**你的角色不是数据源，是裁判。** 你打的那几局，价值在于「发现 AI 哪一步打错了」，
而不是「提供示范」。

### 操作流程

```
① 手动开一局
   模式选「斗地主」（休闲斗地主即可）——3 人、最快、AI 对该模式适配最完整
   武将随便选，进对局
   —— 第二步可以再用「身份局 5 人」补身份推断类的数据

② F12 → 控制台
   __NN.hook()        // 挂载决策记录
   __NN.loop(500)     // 自动跑 500 局
   __NN.save()        // 打开落盘

③ 去睡觉

④ 回来看
   __NN.progress()    // 跑完多少局
   __NN.stats()       // 决策条数
```

`__NN.loop()` 的原理：轮询 `_status.over`（对局结束标志）→ 计数 +1 → `game.reloadCurrent()`
（这个函数会往 localStorage 写 `directstart`，页面重载后**免菜单直接开局**）→ 脚本重跑 → 读标志续跑。

所以计数和开关都存在 localStorage 里，**能跨页面重载存活**。中途关掉游戏再开，它也会接着跑。

### 注意

- **先跑 10 局验一遍**：确认 `__NN.snap()` 出的手牌点数是对的、数据有落盘、能自动开下一局
- **每 10 局自动落一次盘**，避免中途崩了丢数据
- **一局多少条记录要先估**：一局 1v1 大约几十条 `choose*`，500 局就是几万条，文件几十 MB 量级
- 想停：`__NN.stop()`。想清空计数：`localStorage.removeItem('__nn_games')`

---

## 8. 下一步

按顺序做，每步都有可验证的产出：

1. **跑通注入** —— 控制台能 `__NN.snap()` 出正确的手牌点数
2. **开 `test_game` 跑 10 局全自动** —— 确认能跑完、不卡死、数据有落盘
3. **看数据** —— 每条记录是不是「状态 + 动作」的干净配对
4. **接求解器** —— 把裴秀那种能精确求解的局面，用求解器给最优解，替换/校验 AI 的动作
5. **才有资格谈训练** —— 有了环境、有了基线、有了干净数据，训练才有意义

---

## 附：关键文件索引

```
resources/app/
├── app.html                         ← 注入点（加一行 script）
├── main.js                          ← Electron 主进程，看 webPreferences
├── game/
│   ├── game.js                      ← 核心，65803 行
│   ├── config.js                    ← 默认配置（game_speed 等）
│   └── package.js                   ← 武将/卡牌/模式清单
├── extension/
│   └── AI优化/extension.js           ← "强 AI"，10966 行手写规则
├── mode/
│   ├── single.js                    ← 1v1，训练首选
│   └── identity.js                  ← 8 人身份局
└── bot.js                           ← 你加的
```
