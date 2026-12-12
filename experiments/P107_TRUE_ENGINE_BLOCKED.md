# P107 真引擎全规则：起局稳定性有界尝试 · 读数与判定

## 执行令（P106 裁定件3）
- 第一步只做一件事：稳定起局 + Q1 创建时 hook（chooseToUse 写 ai1/ai2/result=ai）跑完整局
- 限 N 次尝试（本次 N=3 配置组合），成则进单步训练探针；不成则上报阻断

## 三次尝试（全部失败）
| # | 配置 | 结果 |
|---|---|---|
| 1 | 8089(RANDSEED=probe1) + .edge_h7 | 热身即 `game did not start in reset` |
| 2 | 8089(RANDSEED=probe1) + .edge_n1（从 .edge_pol_9223 全新拷贝） | 热身成功，正式局 2/2 崩：dump `hook:n / players:0 / chain:["?"]` |
| 3 | 8089(无 RANDSEED) + .edge_n1 | 同样 2/2 崩：dump `hook:n / players:0 / chain:["?"]` |

## 共性现象（三次一致）
- reset 内部能到达 me 决策点（pumpUntilMe 成功，日志有 `[A#n] me=...`）
- 但 reset 返回后对局立即消失：`players:0 / me:null / chain:["?"]` = 页面已回主菜单
- 因此 Q1 hook 从未安装成功（`hook:n`），`injects` 恒为 null
- 请求流水：`reset 失败(no me decision point: over)` 与冻结交替出现

## 崩溃证据（本次实测抓取）
- 引擎 init 本身成功：`hasAll:true`，`allMode` 完整含 doudizhu，`mode:"doudizhu"`，扩展 22 个
- 同期 console 异常 3 条，全部为 `TypeError: Cannot read properties of undefined (reading 'fs')` at `game.getFileList`
- 页面导航记录 2 条：先到带 seed 的对局 URL，随后**自导航回裸 `index.html`**

## 判定
- 起局稳定性在 N=3 次配置尝试内未攻下，三次现象一致、且崩溃点固定在「reset 返回后页面自导航回主菜单」
- **真引擎全规则训练受阻于起局稳定性**（不是 hook 逻辑问题：hook 从未有机会安装）
- 断裂机理与 P91 同源（扩展 getFileList 读 lib.node.fs 在 web/headless 下不存在 → 抛异常 → 页面被推回主页）
- 此前专项尝试过的修法（服务器 404 拦截 / getFileList 桩 / localStorage 清缓存 / require 桩）均无净收益，其中两条反而破坏 pack 加载

## 状态
- 本档只做上述 3 次有界尝试，未扩展、未打地鼠
- 真引擎 Q1 资产保留（接口牌级因果 0.89、15 万条 dataset）；未被使用于训练
- 后续是否继续攻起局稳定性（例如修扩展加载路径 / 换引擎构建），由用户拍板

## 范围
- 阻断结论仅针对「本机 headless CDP + P87 注入 + 现有扩展集」这一运行组合
- 不外推三国杀可学性、不外推真引擎规则层能力