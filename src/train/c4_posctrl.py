# -*- coding: utf-8 -*-
"""Connect-4 阳性对照环境（2026-11-12 用户裁定：仅作校准工具，非研究对象）。

无 score/clue/奖励注入——胜负由规则（四连）判定，策略不由设计者写死。
用于在「已知有杠杆」的任务上验证 diag_leverage_gate.py 尺子是否报阳性。

构造决策点两类：
  D1 随机局面（双方随机施子的中途局面）
  D2 「已知对错」构造局面（必胜/必败：己方有一步四连可完成、或对方有一步
      四连必须堵）→ 地面真值：正确列由规则判定（下直接赢 / 堵威胁）
每决策点：候选 = 可下列（>=2），每候选 30 次 rollout（该列强制，后续双方
均匀随机下完），连续量 = 当前方终局 margin（win=+10 / lose=-10 / draw=0）。
"""
import json, random, sys


class Connect4(object):
    def __init__(self):
        self.W, self.H = 7, 6
        self.board = [[0] * self.W for _ in range(self.H)]  # 0空 1我方 2对方
        self.turn = 1

    def clone(self):
        import copy
        c = Connect4.__new__(Connect4)
        c.W, c.H = self.W, self.H
        c.board = [row[:] for row in self.board]
        c.turn = self.turn
        return c

    def legal_cols(self):
        return [c for c in range(self.W) if self.board[0][c] == 0]

    def drop(self, col, player=None):
        pl = player if player is not None else self.turn
        for r in range(self.H - 1, -1, -1):
            if self.board[r][col] == 0:
                self.board[r][col] = pl
                self.turn = 3 - pl
                return True
        return False

    def winner(self):
        """返回 1/2/0（0=未结束或平局算子另判）。检查四连。"""
        b = self.board
        for r in range(self.H):
            for c in range(self.W):
                pl = b[r][c]
                if pl == 0:
                    continue
                # 右、下、右下、左下
                for dr, dc in ((0, 1), (1, 0), (1, 1), (1, -1)):
                    nr, nc = r + 3 * dr, c + 3 * dc
                    if 0 <= nr < self.H and 0 <= nc < self.W:
                        if (b[r][c] == pl and b[r + dr][c + dc] == pl
                                and b[r + 2 * dr][c + 2 * dc] == pl
                                and b[nr][nc] == pl):
                            return pl
        return 0

    def full(self):
        return all(self.board[0][c] != 0 for c in range(self.W))


def play_random(c4, first_player):
    """从给定局面随机（均匀合法列）走完，返回胜者 1/2/0。"""
    s = c4.clone()
    s.turn = first_player
    while s.winner() == 0 and not s.full():
        cols = s.legal_cols()
        if not cols:
            break
        s.drop(random.choice(cols))
    return s.winner()


def build_random_mid(n_steps_max=12):
    """随机生成一个中间局面（先手视角 = 当前轮到 1）。"""
    c = Connect4()
    while c.winner() == 0 and not c.full():
        steps = random.randint(4, n_steps_max)
        for _ in range(steps):
            if c.winner() != 0 or c.full():
                break
            cols = c.legal_cols()
            if not cols:
                break
            c.drop(random.choice(cols))
        break
    return c


def build_threat(c4):
    """找「一步致胜/一步致败」构造：返回 (col, reason) 或 None。
    关键（2026-11-12 修正）：drop(col) 实际落在该列最底空格——威胁格必须正是
    「该列可 drop 的落点」(topmost empty)，否则构造失败、杠杆被稀释。
    reason: 'win_now'(我下该列直接四连) / 'must_block'(对手下该列就四连)。"""
    W, H = c4.W, c4.H
    for marker, reason in ((1, 'win_now'), (2, 'must_block')):
        for c in range(W):
            if c4.board[0][c] != 0:
                continue
            # 找该列可 drop 的真实落点 = 最底空格
            r = None
            for rr in range(H - 1, -1, -1):
                if c4.board[rr][c] == 0:
                    r = rr
                    break
            if r is None:
                continue
            tmp = c4.clone()
            tmp.board[r][c] = marker
            if tmp.winner() == marker:
                return c, reason
    return None


def roll_until(c4, forced_col, player_to_move):
    """该决策点强制下 forced_col（若合法），后续随机；返回 margin。"""
    s = c4.clone()
    s.turn = player_to_move
    if forced_col in s.legal_cols():
        s.drop(forced_col, player_to_move)
    else:
        return 0.0
    # 后续双方均匀随机（已 handle turn 翻转）
    while s.winner() == 0 and not s.full():
        cols = s.legal_cols()
        if not cols:
            break
        s.drop(random.choice(cols))
    w = s.winner()
    if w == player_to_move:
        return 10.0
    if w == 3 - player_to_move:
        return -10.0
    return 0.0


def make_dataset(n_d1, n_d2, rolls):
    """生成决策点数据集。返回 jsonl 行 list。"""
    out = []
    idx = 0
    # D1 随机局面
    for _ in range(n_d1):
        c = build_random_mid()
        cols = c.legal_cols()
        if len(cols) < 2:
            continue
        cand = []
        for col in cols[:7]:
            rl = []
            random.seed(1000 + idx * 31)
            for _ in range(rolls):
                rl.append(roll_until(c, col, c.turn))
            cand.append(rl)
        out.append({'rec': {'point': idx, 'kind': 'random',
                            'cands': [f'col{cc}' for cc in cols[:7]],
                            'cand_rolls_hp': cand,
                            'ground_truth': None}})
        idx += 1
    # D2 已知对错构造
    made = 0
    attempts = 0
    while made < n_d2 and attempts < n_d2 * 40:
        attempts += 1
        c = build_random_mid()
        thr = build_threat(c)
        if thr is None:
            continue
        col, reason = thr
        cols = c.legal_cols()
        if col not in cols or len(cols) < 2:
            continue
        made += 1
        cand = []
        for cc in cols[:7]:
            rl = []
            random.seed(2000 + made * 31)
            for _ in range(rolls):
                rl.append(roll_until(c, cc, c.turn))
            cand.append(rl)
        out.append({'rec': {'point': idx, 'kind': f'd2_{reason}',
                            'cands': [f'col{cc}' for cc in cols[:7]],
                            'cand_rolls_hp': cand,
                            'ground_truth': {'forced_correct_col': col,
                                             'reason': reason}}})
        idx += 1
    return out


def main():
    n_d1 = int(sys.argv[1]) if len(sys.argv) > 1 else 120
    n_d2 = int(sys.argv[2]) if len(sys.argv) > 2 else 80
    rolls = int(sys.argv[3]) if len(sys.argv) > 3 else 30
    outf = sys.argv[4] if len(sys.argv) > 4 else 'data_rl/c4_posctrl.jsonl'
    rows = make_dataset(n_d1, n_d2, rolls)
    with open(outf, 'w', encoding='utf-8') as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + '\n')
    n_gt = sum(1 for r in rows if r['rec'].get('ground_truth'))
    print(f"[c4-posctrl] 决策点 {len(rows)}（D1随机 {len(rows)-n_gt} / "
          f"D2已知对错 {n_gt}），每候选 {rolls} roll → {outf}", flush=True)


if __name__ == '__main__':
    main()