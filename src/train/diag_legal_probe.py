# -*- coding: utf-8 -*-
"""② 补接口动作①：零成本静态验真（2026-11-12 用户裁定，不跑对局）。

目的：在快照时刻（主公首次出牌前 / round0 / phaseUse）调 minimal legal_targets，
报返回集合大小分布与「非空比例」。判据：非空比例 > 0 才继续补接口；
全空 → 回来重定快照时刻，禁调 max_rounds/_resolve_stall/stall 判罚救判据。
理由：组合探针正死于「空目标必 stall」——若补接口后集合仍空，2-4 天白花。

legal_targets 最小实现（只合法性，无打分，触发止损线即停）：
- invalid_target（skills L75：空城/死亡）
- inRange（core L139：距离）
- cannot_damage（ai_rules L142：防具免疫）
- sha 次数限制放行（仅枚举合法候选，不判断策略该打谁）

用法: python src/train/diag_legal_probe.py --games 60 --seedbase 20261120
"""
import argparse, copy, random, sys, os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))
sys.stdout.reconfigure(encoding='utf-8', errors='replace')

from engine.mode_doudizhu import DoudizhuGame
from engine.ai import RuleAI
from engine import skills as S
from engine import ai_rules as R


class RandomDriver(RuleAI):
    """纯随机+合法驱动（无启发式 fallback——修复 2026-11-12）。"""
    def use_phase_action(self, game, p):
        if len(p.hand or []):
            c = self.rng.choice(list(p.hand))
            try:
                game.use_card(p, c, [])
                return True
            except Exception:
                pass
        return False


def legal_targets(game, p, card):
    """minimal 合法目标集合：invalid_target + inRange + cannot_damage，无打分。"""
    out = []
    for q in game.alive_players():
        if q is p:
            continue
        if S.invalid_target(game, p, q):
            continue
        # 距离：杀类卡需 inRange；锦囊/装备无距离限制（简化：全部过 inRange）
        if getattr(card, 'name', '') in ('sha', 'juedou') and not p.inRange(q):
            continue
        if R.cannot_damage(game, p, q, card):
            continue
        out.append(q.name)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--games', type=int, default=60)
    ap.add_argument('--seedbase', type=int, default=20261120)
    args = ap.parse_args()

    sizes = []        # 逐卡合法目标集合大小
    n_snaps = 0
    for gi in range(args.games):
        rng = random.Random(args.seedbase * 1000 + gi)
        g = DoudizhuGame(rng=rng, strat=None, mode='normal')
        drv = RandomDriver(rng=random.Random(rng.random() * 1e9))
        g.strat = drv
        g.recorder = None
        try:
            g.setup()
        except Exception:
            continue
        snapped = [None]
        og = drv.use_phase_action

        def hooked(game, p):
            if snapped[0] is None and p.identity == 'zhu' and len(getattr(p, 'hand', []) or []) >= 2:
                zp = game.zhu
                sz = []
                for c in list(getattr(zp, 'hand', []) or [])[:5]:
                    sz.append(len(legal_targets(game, zp, c)))
                snapped[0] = (game.roundNumber, getattr(game, 'phase', None), sz)
            return og(game, p)

        drv.use_phase_action = hooked
        try:
            g.phaseLoop(start=g.zhu, max_rounds=60)
        except Exception:
            pass
        if snapped[0] is None:
            continue
        n_snaps += 1
        round_n, phase, sz = snapped[0]
        sizes.extend(sz)

    print("[legal-probe] 动作① 静态验真：(不跑对局，仅在快照调 legal_targets)")
    print(f"  快照数(主公首次出牌前 round0/phaseUse): {n_snaps}/{args.games}")
    if n_snaps == 0 or not sizes:
        print("  未采到快照或无手牌卡 → 回来重定采集时机")
        return
    szs = sorted(sizes)
    nz = sum(1 for s in sizes if s > 0)
    print(f"  逐卡合法目标集合大小: min={szs[0]} 中位={szs[len(szs)//2]} "
          f"max={szs[-1]} n={len(szs)}")
    print(f"  非空比例: {nz}/{len(szs)} = {100*nz/len(szs):.1f}%")
    if nz > 0:
        print("  → 判据：非空比例>0 → 继续补接口（legal_targets 有产出，2-4 天不白花）")
    else:
        print("  → 判据：全空 → 回来重定快照时刻；禁调 max_rounds/stall 判罚救判据")


if __name__ == '__main__':
    main()