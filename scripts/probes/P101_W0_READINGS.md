# P101 w=0 对照 · 读数 + dump + 判定 2026/11/24 17:27:23

## 执行令落实
- ①冻结分支完整 dump：已加（calls/injects/cancels/logn/players/me/hand/over/paused/paused2/auto/imchoosing/ev/chain/hasRes/uc）
- ②w=0 对照臂：W_ZERO=1（w 恒 0、softmax 均匀、不更新），N=5
- ③w=0 未通过，故未上训练臂

## w=0 对照读数
- 完成局数：0 / 5（热身阶段即失败，未进入正式局）
- 参数更新：0（W_ZERO 强制 adv=0，且无完成局）

## dump（两次热身失败）
1) {"lib":"object","game":"object","hasAll":true,"allMode":["identity","guozhan","versus","boss","doudizhu","single","brawl"],"mode":"doudizhu","ext":26,"ds":"true","loop":"1","players":0}
2) {"hasAll":true,"allMode":[...同上含 doudizhu...],"mode":"doudizhu","ext":23,"ds":"true","loop":"1","players":0}
- 净化日志：扩展 22 → 1（仅 AI优化），随后 reload 又回涨到 23/26

## 引擎初始化诊断（关键证据）
- 裸导航 25s 后：all.mode 完整含 doudizhu、mode=doudizhu、hasAll=true → 引擎 init 成功、pack 完整
- 同期 console 异常 9 条，全部为 getFileList 读 lib.node.fs undefined（劫持扩展调用）
- 已撤销我此前加的服务器侧改动（getFileList 桩 / banned 扩展 404 拦截）并确认服务端回到原版（grep=0）

## 判定（按件3）
- w=0 对照 0/5 完成 → 管线未被验证
- dump 定位的断点不在 hook 未装 / softmax 异常 / 事件不消解三层中的任何一层：
  · hook 尚未安装（对局未建立）
  · softmax 未执行（无决策点）
  · 事件链为空（chain 无内容，players=0）
- 实际断点在「directstart 起局」环节：mode=doudizhu、all.mode 含 doudizhu、ds=true 三项前提齐备，
  reload 后 players 仍为 0（对局未建立），并有 9 条 getFileList fs 异常同期发生
- 该断点不在 p101 脚本的策略/注入逻辑内（脚本与 p100i 同款 reset 流程）；p100i 本机同期多次验证亦报 game did not start