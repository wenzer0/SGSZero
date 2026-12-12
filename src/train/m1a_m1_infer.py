# -*- coding: utf-8 -*-
"""M1 第一批 RL 推理 mixin：save / wuxie / card_from（挂在 DQNAgent 上）。
统一模式（与 DQNAgent.respond RL 模板完全同构）：
  hand_sorted → 定位候选（真实 token 位置）→ cand_pos + decline → decision_type → argmax。
"""
import torch


def _m1_base_state(self, rec):
    """共享：编码 + 返回 (t, m, hp_abs, n_valid)。"""
    from src.train.sg2_train import _enc
    e = _enc(rec, self.tok, self.vocab, self.dev)
    if e is None:
        return None
    t, m, hp = e
    hp_abs = hp[0]
    n_valid = int((hp_abs >= 0).sum())
    if n_valid < 1:
        return None
    return t, m, hp_abs, n_valid


def _m1_argmax(self, t, m, hp_abs, n_valid, cand_idxs, dt_name, n_extra=1):
    """cand_idxs 是手牌排序内下标（候选实体牌），构造 cand_pos 槽 + decline。"""
    from src.train.sg2_train import DECISION
    n_cand = min(len(cand_idxs) + n_extra, n_valid)
    cand_pos = torch.full((1, n_cand), -1, dtype=torch.long).to(self.dev)
    for j, ci in enumerate(cand_idxs[:max(0, n_cand - n_extra)]):
        cand_pos[0, j] = int(hp_abs[ci].item())
    for k in range(max(0, n_cand - n_extra), n_cand):
        cand_pos[0, k] = -2                     # decline 槽
    cand_mask = torch.ones((1, n_cand), dtype=torch.long).to(self.dev)
    dt = torch.tensor([DECISION[dt_name]]).to(self.dev)
    with torch.no_grad():
        q = self.qnet(t, m, cand_pos, cand_mask, decision_type=dt)[0]
    return int(q.argmax().item()), n_cand


def m1_save(self, game, savior, dying):
    from src.train.sg2_train import _snapshot
    if not getattr(self, "m1a_on", False):
        return self.opp.save(game, savior, dying)
    rec = _snapshot(game, savior)
    st = rec["state"]
    hand_sorted = sorted(st["hand"], key=lambda c: (c.get("number") or 0,
                                                    str(c.get("suit") or ""),
                                                    str(c.get("name"))))
    # 候选：桃 或 急救红牌（与规则早退一致；无牌规则直接不救）
    cand_idxs = [i for i, h in enumerate(hand_sorted) if h.get("name") == "tao"]
    has_jijiu = ("jijiu" in savior.skills and game.current is not savior
                 and any(c.color == "red" for c in savior.hand))
    if not cand_idxs and not has_jijiu:
        return self.opp.save(game, savior, dying)
    if not cand_idxs and has_jijiu:
        cand_idxs = [i for i, h in enumerate(hand_sorted) if h.get("color") == "red"]
    base = _m1_base_state(self, rec)
    if base is None:
        return self.opp.save(game, savior, dying)
    t, m, hp_abs, n_valid = base
    chosen, n_cand = _m1_argmax(self, t, m, hp_abs, n_valid, cand_idxs, "save")
    if chosen >= n_cand - 1 or chosen >= len(cand_idxs):
        return False                              # decline = 不救
    return self.opp.save(game, savior, dying)     # 救：走规则执行（移除桃/急救）


def m1_wuxie(self, game, p, ev):
    from src.train.sg2_train import _snapshot
    if not getattr(self, "m1a_on", False):
        return self.opp.wuxie(game, p, ev)
    card = ev.get("card")
    harmful = bool(card) and card.name in (
        "nanman", "wanjian", "guohe", "shunshou", "juedou",
        "shuiyanqijuny", "luojingxiashi", "baiyidujiang",
        "binglinchengxia", "lebu")
    user = ev.get("player")
    targets = ev.get("targets") or []
    relevant = any(t is p or (t and t.identity == p.identity) for t in targets)
    if not (harmful and relevant and not (user and user.identity == p.identity)):
        return self.opp.wuxie(game, p, ev)
    rec = _snapshot(game, p)
    st = rec["state"]
    hand_sorted = sorted(st["hand"], key=lambda c: (c.get("number") or 0,
                                                    str(c.get("suit") or ""),
                                                    str(c.get("name"))))
    cand_idxs = [i for i, h in enumerate(hand_sorted) if h.get("name") == "wuxie"]
    if not cand_idxs:
        return self.opp.wuxie(game, p, ev)
    base = _m1_base_state(self, rec)
    if base is None:
        return self.opp.wuxie(game, p, ev)
    t, m, hp_abs, n_valid = base
    chosen, n_cand = _m1_argmax(self, t, m, hp_abs, n_valid, cand_idxs, "wuxie")
    if chosen >= n_cand - 1 or chosen >= len(cand_idxs):
        return False                              # decline = 不打无懈
    c = next((x for x in p.hand if x.name == "wuxie"), None)
    if c is None:
        return False
    p.hand.remove(c)
    game.discard.append(c)
    p.recordRespond(c)
    game.lost_hand_card(p)
    if game.recorder is not None:
        game.record("chooseToUse", p, "_wuxie", {"bool": True})
    return True


def m1_card_from(self, game, t, picker, area="hejsx", prompt="", force=False):
    from src.train.sg2_train import _snapshot
    if not getattr(self, "m1a_on", False):
        return self.opp.choose_card_from(game, t, picker, area, prompt, force)
    cards = t.getPosCards(area)
    if not cards:
        return None
    rec = _snapshot(game, picker)
    st = rec["state"]
    hand_sorted = sorted(st["hand"], key=lambda c: (c.get("number") or 0,
                                                    str(c.get("suit") or ""),
                                                    str(c.get("name"))))
    base = _m1_base_state(self, rec)
    if base is None or not hand_sorted:
        return self.opp.choose_card_from(game, t, picker, area, prompt, force)
    t_, m, hp_abs, n_valid = base
    n_cand = min(len(cards), n_valid)
    if n_cand < 1:
        return self.opp.choose_card_from(game, t, picker, area, prompt, force)
    cand_pos = torch.full((1, n_cand), -1, dtype=torch.long).to(self.dev)
    for j in range(n_cand):
        cand_pos[0, j] = int(hp_abs[j % n_valid].item())
    cand_mask = torch.ones((1, n_cand), dtype=torch.long).to(self.dev)
    from src.train.sg2_train import DECISION
    dt = torch.tensor([DECISION["card_from"]]).to(self.dev)
    with torch.no_grad():
        q = self.qnet(t_, m, cand_pos, cand_mask, decision_type=dt)[0]
    chosen = int(q.argmax().item())
    if chosen >= len(cards):
        return self.opp.choose_card_from(game, t, picker, area, prompt, force)
    return cards[chosen]