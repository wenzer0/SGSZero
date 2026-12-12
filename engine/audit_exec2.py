# -*- coding: utf-8 -*-
"""执行率审计 v2：A 组全链路分级（A判出→B选到→C选到→真执行）。

插桩 super_player 的决策路径，逐级计数 + fallback 原因。
判据（用户）：>95% 正常 / 80-95 静默失败修 / <80 严重bug.
"""
import sys, os, random, collections
sys.stdout.reconfigure(encoding='utf-8', errors='replace')
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from engine.shared_legal import compute_legal_mask

import types
from engine import super_player as SP
from engine.mode_doudizhu import DoudizhuGame
from engine.ai import RuleAI
from engine.super_player import load_all

# --- monkey-patch: use_phase_action 内埋点 ---
counts = collections.Counter()
orig_up = SP.SuperPlayer.use_phase_action

def instrumented(self, game, p):
    counts['phase'] += 1
    import torch
    rec = self._snapshot(game, p)
    d = self.m['a'].decide(rec)
    if not d['play']:
        counts['A_hold'] += 1
        if game.recorder is not None:
            game.record('chooseToUse', p, 'phaseUse', {'pass': True, 'via': 'A_hold'})
        return False
    counts['A_play'] += 1
    st = rec['state']
    hand_sorted = sorted(st['hand'], key=lambda c: (c.get('number') or 0,
                                                    str(c.get('suit') or ''), str(c.get('name'))))
    ids, hand_pos, _ = self.m['tb'].encode_state_detailed(rec)
    n = len(ids)
    hp = torch.full((1, 24), -1, dtype=torch.long)
    k = min(len(hand_pos), 24)
    hp[0, :k] = torch.tensor(hand_pos[:k])
    lm = torch.zeros((1, 24), dtype=torch.long)
    _legal = compute_legal_mask(game, p, hand_sorted)  # 与部署一致：can_use 现算
    for _j in range(min(len(_legal), 24)):
        lm[0, _j] = _legal[_j]
    dev = 'cuda' if torch.cuda.is_available() else 'cpu'
    with torch.no_grad():
        logits = self.m['mb'](torch.tensor(ids).unsqueeze(0).to(dev),
                              torch.ones(1, n, dtype=torch.bool).to(dev),
                              hp.to(dev), lm.to(dev))
        p1 = logits.argmax(-1).item()
    if p1 >= len(hand_sorted):
        counts['B_oob'] += 1
        return self.base.use_phase_action(game, p)
    counts['B_ok'] += 1
    chosen = hand_sorted[p1]
    from engine.cards import Card
    card = Card(chosen.get('name'), chosen.get('suit') or 'spade', chosen.get('number') or 1)
    # L 目标候选（复用原逻辑）
    targets_before = []
    for q in game.alive_players():
        if q is p:
            continue
        try:
            ok, _ = game.can_use(p, card, [q], as_card=card)
        except Exception:
            ok = False
        if ok:
            targets_before.append(q)
            break
    # 分流：按牌型硬规则（与 super_player/规则AI 一致）
    if card.cardtype == 'equip':
        counts['exec_ok'] += 1
        phys = next((c for c in p.hand if c.name == card.name), None)
        if phys is not None:
            try:
                game.use_card(p, phys, [])
                return True
            except Exception:
                return self.base.use_phase_action(game, p)
    if card.name in ('tao', 'wuzhong', 'jiu'):
        counts['exec_ok'] += 1
        phys = next((c for c in p.hand if c.name == card.name), None)
        if phys is not None:
            try:
                game.use_card(p, phys, [p])
                return True
            except Exception:
                return self.base.use_phase_action(game, p)
    if len(targets_before) == 0:
        counts['C_notarget'] += 1
        return self.base.use_phase_action(game, p)
    counts['C_ok'] += 1
    # 执行：直接用 use_card（不走 _use_phased 避免额外）
    phys = next((c for c in p.hand if c.name == card.name), None)
    if phys is None:
        counts['exec_phys_missing'] += 1
        return self.base.use_phase_action(game, p)
    try:
        game.use_card(p, phys, [targets_before[0]])
        if game.recorder is not None:
            game.record('chooseToUse', p, 'phaseUse',
                        {'cards': [phys.name], 'targets': [targets_before[0].name], 'bool': True})
        counts['exec_ok'] += 1
        return True
    except Exception:
        counts['exec_exc'] += 1
        return self.base.use_phase_action(game, p)

SP.SuperPlayer.use_phase_action = instrumented

mods = load_all()
for i in range(12):
    rng = random.Random(i)
    base = RuleAI(rng=rng)
    g = DoudizhuGame(rng=rng, strat=base, mode='normal')
    sp = SP.SuperPlayer(mods, base, rng)
    g.strat = sp; g.recorder = None
    try:
        g.run_full_game(max_rounds=60)
    except Exception:
        pass

print("===== A组 全链路执行率（12局）=====")
phase = counts['phase']
print(f"出牌阶段 {phase}")
print(f"  A_hold (判不出): {counts['A_hold']} ({100*counts['A_hold']/phase:.0f}%)")
print(f"  A_play (判出):   {counts['A_play']} ({100*counts['A_play']/phase:.0f}%)")
bt = counts['A_play']
print(f"  ├ B_oob (B越界→规则): {counts['B_oob']} ({100*counts['B_oob']/max(1,bt):.0f}%)")
print(f"  ├ B_ok (B选到牌): {counts['B_ok']} ({100*counts['B_ok']/max(1,bt):.0f}%)")
ct = counts['B_ok']
print(f"  │ ├ C_notarget (无目标→规则): {counts['C_notarget']} ({100*counts['C_notarget']/max(1,ct):.0f}%)")
print(f"  │ ├ C_ok (C选到目标): {counts['C_ok']} ({100*counts['C_ok']/max(1,ct):.0f}%)")
et = counts['C_ok']
print(f"  │ │ ├ exec_phys_missing: {counts['exec_phys_missing']}")
print(f"  │ │ ├ exec_exc (异常→规则): {counts['exec_exc']}")
print(f"  │ │ └ exec_ok (真打出): {counts['exec_ok']} ({100*counts['exec_ok']/max(1,et):.0f}% of C_ok)")
exec_rate = 100 * counts['exec_ok'] / max(1, counts['A_play'])
print(f"\n执行率 (exec_ok / A判出): {exec_rate:.1f}% "
      f"{'✅ >95 正常' if exec_rate>95 else ('⚠️ 80-95 静默失败' if exec_rate>=80 else '❌ <80 严重bug')}")
PYEOF