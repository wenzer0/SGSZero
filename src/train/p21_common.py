# -*- coding: utf-8 -*-
"""P21 共享：451/363 维编码 + 阳性对照玩具 + 截断率诊断（2026-11-15）。

451 维 = 按 act_choices 顺序展开候选序列：每槽 41 维（32 牌型 one-hot +
8 优先级 one-hot + 存在）× 11 槽。363 维 = 去 8 优先级维（32+1=33×11）。
标签 = prior_decide 45 槽（ci 即序列位置 + 3 tgt 位）。
阳性对照硬前置：件0 玩具（前 9 维精确 one-hot argmax）train≥99%/holdout
≥95%，否则本档读数作废。玩具更换需双记录（本档沿用 P20 已验证 toy）。
零成本诊断：手牌 1–12 张候选数>11 截断率（整数分母）。
"""
import hashlib, json, os, random, sys
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))
import numpy as np
from p7_full_bc import state60
from p17b_fix_train import prior_decide
from engine.mode_doudizhu import DoudizhuGame
from engine.ai import RuleAI
from engine import cards as C

CARD_TYPES32 = ['sha', 'shan', 'tao', 'wuxie', 'guohe', 'shunshou',
                'wuzhong', 'juedou', 'nanman', 'wanjian', 'taoyuan',
                'wugu', 'shandian', 'lebu', 'bingliang', 'tiesuo',
                'huogong', 'fangtian', 'zhangba', 'qinggang', 'qilin',
                'zixin', 'bagua', 'renwang', 'tengjia', 'guding', 'dilu',
                'jueying', 'baiyin', 'zhuque', 'jiu', 'other']
PRIOR_CATS = ['equip', 'tao', 'wuzhong', 'guohe_shunshou', 'sha',
              'nanman_wanjian', 'juedou', 'other']
N_SLOTS = 11
DIM451 = (len(CARD_TYPES32) + len(PRIOR_CATS) + 1) * N_SLOTS   # 41×11=451
DIM363 = (len(CARD_TYPES32) + 1) * N_SLOTS                     # 33×11=363


def prior_cat_of(name, ctype):
    if ctype == 'equip':
        return 0
    if name == 'tao':
        return 1
    if name == 'wuzhong':
        return 2
    if name in ('guohe', 'shunshou'):
        return 3
    if name == 'sha':
        return 4
    if name in ('nanman', 'wanjian'):
        return 5
    if name == 'juedou':
        return 6
    return 7


def toy_label(x):
    return int(np.argmax(x[:9]))


def build_toy(n, rng_seed):
    rng = np.random.RandomState(rng_seed)
    X = rng.uniform(0, 1, size=(n, 60)).astype(np.float32)
    J = rng.randint(0, 9, size=n)
    X[:, :9] = 0.0
    X[np.arange(n), J] = 1.0
    T = np.array([toy_label(x) for x in X], dtype=np.int64)
    return X, T


def seq_encode(g, p, with_prior=1):
    """按 act_choices 顺序展开候选序列。with_prior=1 → 451 维；0 → 363 维。"""
    from full_dqn import act_choices
    cards = act_choices(p)
    slots = []
    for c in cards:
        dim = 32 + (8 if with_prior else 0) + 1
        slot = np.zeros(dim, dtype=np.float32)
        nm = c.name if c.name in CARD_TYPES32 else 'other'
        slot[CARD_TYPES32.index(nm)] = 1.0
        if with_prior:
            pc = prior_cat_of(c.name, getattr(c, 'cardtype', None))
            slot[32 + pc] = 1.0
            slot[-1] = 1.0
        else:
            slot[-1] = 1.0
        slots.append(slot)
    dim = 32 + (8 if with_prior else 0) + 1
    while len(slots) < N_SLOTS:
        slots.append(np.zeros(dim, dtype=np.float32))
    pad_off = len(cards)
    return np.concatenate(slots), pad_off


def build_seq_dataset(seedbase, n, rng_seed, with_prior=1):
    """受控 state 网格 → (451/363 维, 45 槽标签)。"""
    deck = C.build_full_deck()
    rng = random.Random(rng_seed)
    X, T, B = [], [], []
    trunc = {'over11': 0, 'denom': 0}
    for i in range(n):
        seed = seedbase * 1000 + i
        g = DoudizhuGame(rng=random.Random(seed),
                         strat=RuleAI(rng=random.Random(seed)), mode='normal')
        g.recorder = None
        g.setup()
        zhu = g.zhu
        nn_ = rng.randint(1, 12)       # 手牌 1–12（含截断区）
        hand = [deck[rng.randrange(len(deck))] for _ in range(nn_)]
        seen = {}
        for c in hand:
            seen.setdefault(c.name, c)
        zhu.hand = list(seen.values())[:12]
        zhu.hp = rng.randint(1, zhu.maxHp)
        for q in g.alive_players():
            if q is not zhu:
                q.hp = rng.randint(1, q.maxHp)
        from full_dqn import act_choices
        ncand = len(act_choices(zhu))
        trunc['denom'] += 1
        if ncand > 11:
            trunc['over11'] += 1
        pr = prior_decide(g, zhu)
        X.append(seq_encode(g, zhu, with_prior)[0])
        T.append(pr[0])
        B.append(pr[1])
    return (np.stack(X).astype(np.float32),
            np.array(T, dtype=np.int64),
            np.array(B, dtype=np.float32), trunc)


def build_full_seq(seedbase, n, rng_seed):
    """451 维 + 截断计数（诊断长度用同一网格，独立 rng 种子复用）。"""
    return build_seq_dataset(seedbase, n, rng_seed, with_prior=1)