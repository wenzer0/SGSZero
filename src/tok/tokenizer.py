"""
把 bot/dataset.jsonl 里的记录，变成模型能吃的 token 序列。

设计原则（和「注意力蒸馏-架构方案.html」里说的一致）：
  1. 一个实体一个 token —— 一张牌、一个玩家、一个事件，各占一个位置，
     不拍平成固定向量，让 attention 自己去学它们之间的关系
  2. 集合就是集合 —— 手牌按「点数、花色」排序后编码，避免顺序变成噪声
  3. 动作也编码成 token 序列 —— 后面接指针网络时，直接在这些 token 上打分

token 分四类：
  结构   [BOS] [HAND] [EQUIP] [JUDGE] [OTHER] [RESULT] [SEP]
  状态   GEN:caocao  CARD:sha  NUM:7  SUIT:heart  HP:3  EVENT:phaseUse ...
  动作   ACT_USE  ACT_TARGET  ACT_PASS  ACT_BOOL  ACT_CHOOSE ...
  填充   [PAD] [UNK]

用法：
    from tokenizer import Tokenizer
    tok = Tokenizer.build(records)
    ids = tok.encode_state(rec)
    act = tok.encode_action(rec)
"""

import json
import re

MAX_HAND = 20      # 手牌上限（超过就截断，正常对局极少超过 15）
MAX_OTHERS = 7     # 其他玩家上限（身份局 8 人）
MAX_OPTS = 10

CARD_RE = re.compile(r"^([a-zA-Z_]+?)(\d+|x)([shcdn])?([rb])?$")
PLAIN_RE = re.compile(r"^([a-zA-Z_]+)$")

SUIT_FULL = {"s": "spade", "h": "heart", "c": "club", "d": "diamond", "n": "none"}

# 玩家可见的结算事件（EVENT 白名单）：牌结算/濒死/死亡/技能提示，
# 真人玩家在桌面上看得到；不编码内部事件（trigger/arrangeTrigger/None）防偷看答案。
VISIBLE_EVENTS = {
    # 基本牌/锦囊结算（玩家看到有人用牌、被无懈、濒死求救、死亡）
    'sha', '_wuxie', '_save', 'juedou', 'huogong', 'nanman', 'wanjian', 'wugu',
    'jiedao', 'shuiyanqijuny', 'binglinchengxia', 'baiyidujiang', 'die',
    # 装备/武器技能触发（动画可见）
    'guanshi_skill', 'qinglong_skill', 'cixiong_skill', 'qilin_skill', 'toushiche_skill',
    # 武将技能发动（技能名弹出，可见）
    'feiyang', 'xinfu_jijie', 'xinfu_jiyuan', 'muniu_skill', 'yiji', 'xinwangxi',
    'tuxi', 'guicai', 'ganglie', 'liuli', 'fanjian', 'jianyan', 'zhuhai',
    'yaowu', 'retongji', 'chooseDrawRecover',
    # 主公技（摸牌/出牌追加，可见提示）
    'zhuSkill_xiangyang', 'zhuSkill_jiangling', 'zhuSkill_jiangling0', 'zhuSkill_fancheng',
}
# 不编码（内部/泛化，玩家看不到）：trigger / None / arrangeTrigger / jiedaoContentBefore

SPECIAL = ["[PAD]", "[UNK]", "[BOS]", "[EOS]", "[SEP]",
           "[HAND]", "[EQUIP]", "[JUDGE]", "[OTHER]", "[RESULT]", "[SELF]",
           "[SKILL]", "[LAST]", "[TGT]", "[USED]", "[SRC]", "[RESP]"]


def _card_parts(s):
    """把 'sha7h' 拆成 ('sha', 7, 'h')；老数据 'sha7' 没有花色，返回 None。"""
    if not isinstance(s, str):
        return ("?", None, None)
    m = CARD_RE.match(s)
    if m:
        # 花色 + 可选颜色字母：nr=无色但红，nb=无色但黑，n=完全无色
        su = (m.group(3) or "") + (m.group(4) or "")
        # x = 点数无意义（丈八蛇矛这种多张合成的虚拟牌）
        num = None if m.group(2) == "x" else int(m.group(2))
        return (m.group(1), num, su or None)
    m2 = PLAIN_RE.match(s)
    if m2:
        return (m2.group(1), None, None)
    return (s, None, None)


def _deck_bucket(n):
    """牌堆数量分桶，避免每个数字都成独立 token。"""
    if n is None:
        return None
    if n <= 0:
        return "0"
    for hi in (20, 40, 60, 80, 100, 120, 140, 160):
        if n <= hi:
            return "%d-%d" % (hi - 19, hi)
    return "160+"


class Tokenizer(object):
    def __init__(self, vocab):
        self.vocab = vocab                       # token -> id
        self.itos = {v: k for k, v in vocab.items()}

    # ---------------- 构建词表 ----------------
    @classmethod
    def build(cls, records):
        toks = set(SPECIAL)
        # 动作侧的固定 token：不管数据里有没有出现，都必须先占位，
        # 否则编码时全部落到 [UNK]，动作头就学不了东西
        toks.update([
            "ACT_USE", "ACT_TARGET", "ACT_PASS", "ACT_BOOL_T", "ACT_BOOL_F",
            "ACT_CHOOSE", "ACT_BUTTON", "ACT_NONE", "ACT_OPTS", "DEAD",
        ])

        for r in records:
            st = r.get("state") or {}
            res = r.get("result") or {}

            if r.get("kind"):
                toks.add("KIND:" + r["kind"])
            if st.get("event"):
                toks.add("EVENT:" + st["event"])
            if st.get("identity"):
                toks.add("ID:" + st["identity"])

            b = _deck_bucket(st.get("deck"))
            if b:
                toks.add("DECK:" + b)

            # 牌（手牌/装备/判定）
            for c in st.get("hand") or []:
                toks.add("CARD:" + str(c.get("name")))
                if c.get("number") is not None:
                    toks.add("NUM:%d" % c["number"])
                if c.get("suit"):
                    toks.add("SUIT:" + c["suit"])
            for c in st.get("equips") or []:
                toks.add("CARD:" + str(c.get("name")))
                if c.get("number") is not None:
                    toks.add("NUM:%d" % c["number"])
                if c.get("suit"):
                    toks.add("SUIT:" + c["suit"])
            for j in st.get("judge") or []:
                toks.add("CARD:" + str(j))

            # 其他玩家
            for o in st.get("others") or []:
                if o.get("name"):
                    toks.add("GEN:" + o["name"])
                if o.get("identity"):
                    toks.add("ID:" + o["identity"])
                for e in o.get("equips") or []:
                    toks.add("CARD:" + str(e))
                for j in o.get("judge") or []:
                    toks.add("CARD:" + str(j))

            if st.get("name"):
                toks.add("GEN:" + st["name"])

            # 技能列表
            for sk in st.get("skills") or []:
                toks.add("SKILL:" + str(sk))
            # V6清单：横置/翻面/明置标记（玩家可见）—— 词表占位
            toks.add("TURNED")
            toks.add("LINKED")
            for _kk, _vv in (st.get("marks") or {}).items():
                if _vv > 0:
                    toks.add("MARK:%s:%d" % (_kk, _vv))
            for _o in st.get("others") or []:
                if _o.get("turned"): toks.add("TURNED")
                if _o.get("linked"): toks.add("LINKED")
                for _kk, _vv in (_o.get("marks") or {}).items():
                    if _vv > 0:
                        toks.add("MARK:%s:%d" % (_kk, _vv))

            # 最近一次出牌
            lu = st.get("lastUsed") or {}
            for _o in (st.get("others") or []):
                _lu = _o.get("lastUsed") or {}
                _lc = _lu.get("c")
                if _lc:
                    _nm, _, _ = _card_parts(_lc)
                    if _nm:
                        toks.add("LS:" + _nm)
            if lu.get("c"):
                n, _, _ = _card_parts(lu["c"])
                toks.add("CARD:" + n)
            for t in lu.get("t") or []:
                toks.add("GEN:" + str(t))

            # 动作侧
            for c in res.get("cards") or []:
                n, _, _ = _card_parts(c)
                toks.add("CARD:" + n)
            # 转化牌的实体牌（武圣把闪当杀时，这里记的是闪）
            for c in res.get("src") or []:
                n, _, _ = _card_parts(c)
                toks.add("CARD:" + n)
            for t in res.get("targets") or []:
                toks.add("GEN:" + str(t))
            for o in res.get("opts") or []:
                toks.add("OPT:" + str(o))
            for b2 in res.get("buttons") or []:
                n = _card_parts(str(b2))[0]
                toks.add("BTN:" + str(b2))

        # 数值桶
        for i in range(0, 21):
            toks.add("HP:%d" % i)
            toks.add("MAXHP:%d" % i)
            toks.add("HANDCNT:%d" % i)
            toks.add("OPPHP:%d" % i)
            toks.add("OPPHAND:%d" % i)
        for i in (0, 25, 50, 75, 100):
            toks.add("MYHP:%d" % i)
        for i in range(0, 6):
            toks.add("SHA_USED:%d" % i)
        for i in range(1, 14):
            toks.add("NUM:%d" % i)
        for i in range(0, 21):
            toks.add("ROUND:%d" % i)
        for i in range(0, 9):
            toks.add("SEAT:%d" % i)
        for c in ("red", "black"):
            toks.add("COLOR:" + c)
        for su in ("spade", "heart", "club", "diamond", "none"):
            toks.add("SUIT:" + su)
        # 规则 AI 的估值分（0-12 分桶，超过 12 归到 12）
        for i in range(0, 13):
            toks.add("VAL:%d" % i)
            toks.add("USEFUL:%d" % i)
        for i in range(0, 21):
            toks.add("USEDN:%d" % i)
            toks.add("RESPN:%d" % i)
            toks.add("RESP_SHAN:%d" % i)
            for k in ("sha", "shan", "tao"):
                toks.add("USED_%s:%d" % (k.upper(), i))
        for i in range(0, MAX_OPTS + 1):
            toks.add("IDX:%d" % i)

        vocab = {}
        for i, t in enumerate(sorted(toks)):
            vocab[t] = i
        return cls(vocab)

    # ---------------- 编码 ----------------
    def _emit_suit(self, out, su):
        """花色 token。nr/nb 表示「无色但有颜色」（丈八蛇矛两张同色）。"""
        if not su:
            return
        if su in ("nr", "nb"):
            out.append(self.vocab["SUIT:none"])
            out.append(self.vocab["COLOR:red" if su == "nr" else "COLOR:black"])
        else:
            out.append(self._id("SUIT:" + SUIT_FULL.get(su, "spade")))

    def _id(self, t):
        return self.vocab.get(t, self.vocab["[UNK]"])

    # ---------------- V7：带手牌位置 + v 标签的编码 ----------------
    def encode_state_detailed(self, rec):
        """同 encode_state，但额外返回：
          hand_pos: 每张手牌 CARD token 在序列中的索引（与排序后手牌一一对应）
          hand_v:   每张牌对应的 v 值分桶标签（0-12；无 v 为 -1）
        用于价值头：对每个手牌位置打分，v 桶做监督。
        """
        st = rec.get("state") or {}
        out = [self.vocab["[BOS]"]]
        hand_pos, hand_v = [], []

        ev = st.get("event")
        if ev and (str(ev).startswith("phase") or str(ev) in VISIBLE_EVENTS):
            out.append(self._id("EVENT:" + str(ev)))
        b = _deck_bucket(st.get("deck"))
        if b:
            out.append(self._id("DECK:" + b))

        # 自己
        out.append(self.vocab["[SELF]"])
        out.append(self._id("GEN:" + str(st.get("name"))))
        if st.get("hp") is not None:
            out.append(self._id("HP:%d" % min(int(st["hp"]), 20)))
        if st.get("maxHp") is not None:
            out.append(self._id("MAXHP:%d" % min(int(st["maxHp"]), 20)))
        # 显式时机特征：自己血量比分档
        if st.get("hp") is not None and st.get("maxHp"):
            _r = int(100.0 * st["hp"] / st["maxHp"])
            _b = min(_r // 25 * 25, 100)
            out.append(self._id("MYHP:%d" % _b))
        # 本回合已用杀次数
        _sha_used = sum(1 for _u in (st.get("used") or [])
                        if isinstance(_u, str) and _u.startswith("sha"))
        out.append(self._id("SHA_USED:%d" % min(_sha_used, 5)))
        if st.get("identity"):
            out.append(self._id("ID:" + st["identity"]))
        if st.get("turned"):
            out.append(self._id("TURNED"))
        if st.get("linked"):
            out.append(self._id("LINKED"))
        for k, vv in (st.get("marks") or {}).items():
            if vv > 0:
                out.append(self._id("MARK:%s:%d" % (k, vv)))

        skills = st.get("skills") or []
        if skills:
            out.append(self.vocab["[SKILL]"])
            for sk in skills[:12]:
                out.append(self._id("SKILL:" + str(sk)))

        # 手牌：与 encode_state 相同排序
        hand = list(st.get("hand") or [])
        hand.sort(key=lambda c: (c.get("number") or 0, str(c.get("suit") or ""), str(c.get("name"))))
        out.append(self.vocab["[HAND]"])
        for c in hand[:MAX_HAND]:
            hand_pos.append(len(out))  # CARD token 的索引
            out.append(self._id("CARD:" + str(c.get("name"))))
            if c.get("number") is not None:
                out.append(self._id("NUM:%d" % min(int(c["number"]), 13)))
            if c.get("suit"):
                out.append(self._id("SUIT:" + c["suit"]))
            v = c.get("v")
            if isinstance(v, (int, float)):
                hand_v.append(max(0, min(int(round(v)), 12)))
            else:
                hand_v.append(-1)

        # 装备/判定/自己（模型输入里装备已有：保留）
        eq = st.get("equips") or []
        if eq:
            out.append(self.vocab["[EQUIP]"])
            for c in eq:
                out.append(self._id("CARD:" + str(c.get("name"))))
                if c.get("number") is not None:
                    out.append(self._id("NUM:%d" % min(int(c["number"]), 13)))
                if c.get("suit"):
                    out.append(self._id("SUIT:" + c["suit"]))
        jd = st.get("judge") or []
        if jd:
            out.append(self.vocab["[JUDGE]"])
            for j in jd:
                out.append(self._id("CARD:" + str(j)))

        # 对手
        for o in (st.get("others") or [])[:MAX_OTHERS]:
            out.append(self.vocab["[OTHER]"])
            out.append(self._id("GEN:" + str(o.get("name"))))
            if o.get("hp") is not None:
                out.append(self._id("HP:%d" % min(int(o["hp"]), 20)))
            if o.get("maxHp") is not None:
                out.append(self._id("MAXHP:%d" % min(int(o["maxHp"]), 20)))
            if o.get("handCount") is not None:
                out.append(self._id("HANDCNT:%d" % min(int(o["handCount"]), 20)))
            if o.get("identity"):
                out.append(self._id("ID:" + o["identity"]))
            # 显式时机特征：该其他玩家血量/手牌
            if o.get("hp") is not None:
                out.append(self._id("OPPHP:%d" % min(int(o["hp"]), 20)))
            if o.get("handCount") is not None:
                out.append(self._id("OPPHAND:%d" % min(int(o["handCount"]), 20)))
            # 最近一次动作（lastUsed）：_wuxie 场景=被无解的锦囊（公开可见）
            _lu = o.get("lastUsed") or {}
            _lc = _lu.get("c")
            if _lc:
                _nm, _, _ = _card_parts(_lc)
                if _nm:
                    out.append(self._id("LS:" + _nm))
            if o.get("dead"):
                out.append(self._id("DEAD"))
            if o.get("linked"):
                out.append(self._id("LINKED"))
            if o.get("turned"):
                out.append(self._id("TURNED"))
            for k, vv in (o.get("marks") or {}).items():
                if vv > 0:
                    out.append(self._id("MARK:%s:%d" % (k, vv)))

        # 与 encode_state 一致：不显式加 [EOS]
        return out, hand_pos, hand_v

    def encode_state(self, rec):
        st = rec.get("state") or {}
        out = [self.vocab["[BOS]"]]

        # V6: 删除 KIND（上线无此概念）；EVENT 保留 phase* + 玩家可见结算事件
        ev = st.get("event")
        if ev and (str(ev).startswith("phase") or str(ev) in VISIBLE_EVENTS):
            out.append(self._id("EVENT:" + str(ev)))
        # 牌堆剩余张数（可数）
        b = _deck_bucket(st.get("deck"))
        if b:
            out.append(self._id("DECK:" + b))
        # V6: 删除 ROUND/SEAT（玩家摸不到轮数/座位内部量）

        # 自己
        out.append(self.vocab["[SELF]"])
        out.append(self._id("GEN:" + str(st.get("name"))))
        if st.get("hp") is not None:
            out.append(self._id("HP:%d" % min(int(st["hp"]), 20)))
        if st.get("maxHp") is not None:
            out.append(self._id("MAXHP:%d" % min(int(st["maxHp"]), 20)))
        if st.get("identity"):
            out.append(self._id("ID:" + st["identity"]))

        # 技能（含觉醒/额外获得的）
        skills = st.get("skills") or []
        if skills:
            out.append(self.vocab["[SKILL]"])
            for sk in skills[:12]:
                out.append(self._id("SKILL:" + str(sk)))

        # 手牌：先排序，保证同样的手牌永远同样的顺序
        hand = list(st.get("hand") or [])
        hand.sort(key=lambda c: (c.get("number") or 0, str(c.get("suit") or ""), str(c.get("name"))))
        out.append(self.vocab["[HAND]"])
        for c in hand[:MAX_HAND]:
            out.append(self._id("CARD:" + str(c.get("name"))))
            if c.get("number") is not None:
                out.append(self._id("NUM:%d" % min(int(c["number"]), 13)))
            if c.get("suit"):
                out.append(self._id("SUIT:" + c["suit"]))
            # V6: VAL/USEFUL 是规则AI估值（特权信息），不进输入；改为训练标签（见 build）

        # 装备区
        eq = st.get("equips") or []
        if eq:
            out.append(self.vocab["[EQUIP]"])
            for c in eq:
                out.append(self._id("CARD:" + str(c.get("name"))))
                if c.get("number") is not None:
                    out.append(self._id("NUM:%d" % min(int(c["number"]), 13)))
                if c.get("suit"):
                    out.append(self._id("SUIT:" + c["suit"]))

        # 判定区
        jd = st.get("judge") or []
        if jd:
            out.append(self.vocab["[JUDGE]"])
            for j in jd:
                out.append(self._id("CARD:" + str(j)))

        # V6: 删除 [LAST][TGT]（最近出牌链，引擎不提供）

        # 其他人
        for o in (st.get("others") or [])[:MAX_OTHERS]:
            out.append(self.vocab["[OTHER]"])
            out.append(self._id("GEN:" + str(o.get("name"))))
            if o.get("hp") is not None:
                out.append(self._id("HP:%d" % min(int(o["hp"]), 20)))
            if o.get("maxHp") is not None:
                out.append(self._id("MAXHP:%d" % min(int(o["maxHp"]), 20)))
            if o.get("handCount") is not None:
                out.append(self._id("HANDCNT:%d" % min(int(o["handCount"]), 20)))
            if o.get("identity"):
                out.append(self._id("ID:" + o["identity"]))
            if o.get("dead"):
                out.append(self._id("DEAD"))
            # V6: 对手装备/判定区/used 不提供（dataset 的 others 实测没有 equips/judge；used 需记忆）
                out.append(self._id("USEDN:%d" % min(len(used), 20)))
                cnt = {"sha": 0, "shan": 0, "tao": 0}
                for u in used:
                    nm, _, _ = _card_parts(u)
                    if nm in cnt:
                        cnt[nm] += 1
                for k in ("sha", "shan", "tao"):
                    out.append(self._id("USED_%s:%d" % (k.upper(), min(cnt[k], 20))))

            # 最近一次动作（lastUsed）：_wuxie 场景=被无解的锦囊（公开可见）
            _lu = o.get("lastUsed") or {}
            _lc = _lu.get("c")
            if _lc:
                _nm, _, _ = _card_parts(_lc)
                if _nm:
                    out.append(self._id("LS:" + _nm))
            # 他打出过多少张牌（响应：闪/无懈），其中几张是闪
            resp = o.get("resp") or []
            if resp:
                out.append(self.vocab["[RESP]"])
                out.append(self._id("RESPN:%d" % min(len(resp), 20)))
                n_shan = sum(1 for u in resp if _card_parts(u)[0] == "shan")
                out.append(self._id("RESP_SHAN:%d" % min(n_shan, 20)))

            lu2 = o.get("lastUsed") or {}
            if lu2.get("c"):
                out.append(self.vocab["[LAST]"])
                n2, num2, su2 = _card_parts(lu2["c"])
                out.append(self._id("CARD:" + n2))
                if num2 is not None:
                    out.append(self._id("NUM:%d" % min(num2, 13)))
                if su2:
                    self._emit_suit(out, su2)
                if lu2.get("t"):
                    out.append(self.vocab["[TGT]"])
                    for t in lu2["t"][:MAX_OTHERS]:
                        out.append(self._id("GEN:" + str(t)))

        out.append(self.vocab["[EOS]"])
        return out

    def encode_action(self, rec):
        """动作序列。第一个 token 一定是一个 ACT_*，方便后面分类。"""
        res = rec.get("result") or {}
        out = []

        cards = res.get("cards") or []
        targets = res.get("targets") or []
        buttons = res.get("buttons") or []

        if cards:
            out.append(self._id("ACT_USE"))
            for c in cards:
                n, num, su = _card_parts(c)
                out.append(self._id("CARD:" + n))
                if num is not None:
                    out.append(self._id("NUM:%d" % min(num, 13)))
                if su:
                    self._emit_suit(out, su)
            # 转化牌：这张「杀」其实是用哪张实体牌变的
            if res.get("src"):
                out.append(self.vocab["[SRC]"])
                for c in res["src"]:
                    n2, num2, su2 = _card_parts(c)
                    out.append(self._id("CARD:" + n2))
                    if num2 is not None:
                        out.append(self._id("NUM:%d" % min(num2, 13)))
                    if su2:
                        self._emit_suit(out, su2)
        elif res.get("pass"):
            out.append(self._id("ACT_PASS"))
        elif "bool" in res:
            out.append(self._id("ACT_BOOL_T" if res["bool"] else "ACT_BOOL_F"))
        elif "index" in res:
            out.append(self._id("ACT_CHOOSE"))
            out.append(self._id("IDX:%d" % min(int(res["index"]), MAX_OPTS)))
        elif buttons:
            out.append(self._id("ACT_BUTTON"))
            for b in buttons:
                out.append(self._id("BTN:" + str(b)))
        else:
            out.append(self._id("ACT_NONE"))

        if targets:
            out.append(self._id("ACT_TARGET"))
            for t in targets:
                out.append(self._id("GEN:" + str(t)))

        # 选项文字（chooseControl 才有），作为上下文一起给
        if res.get("opts"):
            out.append(self._id("ACT_OPTS"))
            for o in res["opts"][:MAX_OPTS]:
                out.append(self._id("OPT:" + str(o)))

        return out

    # ---------------- 调试 ----------------
    def decode(self, ids):
        return [self.itos.get(i, "?") for i in ids]

    def save(self, path):
        with open(path, "w", encoding="utf-8") as f:
            json.dump(self.vocab, f, ensure_ascii=False, indent=0)

    @classmethod
    def load(cls, path):
        with open(path, encoding="utf-8") as f:
            return cls(json.load(f))
