# -*- coding: utf-8 -*-
"""Patch 2b：主循环 eval 段 → 统一 seed + 分锚胜率 + grad/Δθ + ρ 跨状态。"""
import io

p = "src/train/m2_min.py"
s = io.open(p, encoding='utf-8').read()

# ---------- 分锚胜率：训练循环 game_logs 段加 kind 记录 ----------
old = """            z = 1.0 if res['winner'] == 'zhu' else -1.0
            zs.append(z)
            if agent.step_logs:
                game_logs.append((agent.step_logs, z))
            agent.step_logs = []
            n_games += 1"""
new = """            z = 1.0 if res['winner'] == 'zhu' else -1.0
            zs.append(z)
            kind_win[kind] = kind_win.get(kind, 0) + int(z > 0)
            if agent.step_logs:
                game_logs.append((agent.step_logs, z))
            agent.step_logs = []
            n_games += 1"""
assert s.count(old) == 1, "kind win collect"
s = s.replace(old, new)

old = """        kind_cnt = {}
        for gi in range(args.games_per_gen):"""
new = """        kind_cnt = {}
        kind_win = {}
        for gi in range(args.games_per_gen):"""
assert s.count(old) == 1, "kind_win init"
s = s.replace(old, new)

# ---------- grad_norm / Δθ 记录（opt.step 前后） ----------
old = """        z_baseline = statistics.mean(zs) if zs else 0.0
        for sel_logs, z in game_logs:
            loss, n = mc_policy_loss(sel_logs, z, qnet, dev, z_baseline=z_baseline)
            if loss is not None:
                opt.zero_grad()
                loss.backward()
                opt.step()
                loss_sum += loss.item()
                n_loss += n
            with torch.no_grad():
                for t, m, hp, lm, chosen in sel_logs:
                    q = qnet(t.to(dev), m.to(dev), hp.to(dev), lm.to(dev))[0]
                    all_chosen.append(q[chosen].item())"""
new = """        z_baseline = statistics.mean(zs) if zs else 0.0
        _theta_before = copy.deepcopy(qnet.state_dict())
        grad_norms = []
        for sel_logs, z in game_logs:
            loss, n = mc_policy_loss(sel_logs, z, qnet, dev, z_baseline=z_baseline)
            if loss is not None:
                opt.zero_grad()
                loss.backward()
                gn = sum(p.grad.norm().item() ** 2 for p in qnet.parameters() if p.grad is not None) ** 0.5
                grad_norms.append(gn)
                opt.step()
                loss_sum += loss.item()
                n_loss += n
            with torch.no_grad():
                for t, m, hp, lm, chosen in sel_logs:
                    q = qnet(t.to(dev), m.to(dev), hp.to(dev), lm.to(dev))[0]
                    all_chosen.append(q[chosen].item())
        _theta_after = qnet.state_dict()
        delta_t = sum((_theta_after[k].float() - _theta_before[k].float()).norm().item()
                      for k in _theta_after)"""
assert s.count(old) == 1, "grad/delta"
s = s.replace(old, new)

# ---------- eval：统一 seed + 收集逐 pair win ----------
old = """        prev_net = copy.deepcopy(qnet)
        prev_net.eval()
        wr = eval_vs_rule(qnet, tok, vocab, args.eval_pairs, args.seed0 + gen, dev,
                          args.v6)"""
new = """        prev_net = copy.deepcopy(qnet)
        prev_net.eval()
        # 统一 seed：跨代同牌（gen0 起就固定 seed0，不自增 gen）
        win_list = eval_vs_rule(qnet, tok, vocab, args.eval_pairs, args.seed0, dev,
                                args.v6)
        wr = win_list['wr']
        wins_by_gen[gen] = win_list['wins']"""
assert s.count(old) == 1, "eval call"
s = s.replace(old, new)

old = """    gen_wr = []
    if args.eval_only:"""
new = """    gen_wr = []
    wins_by_gen = {}
    if args.eval_only:"""
assert s.count(old) == 1, "wins_by_gen init"
s = s.replace(old, new)

# ---------- ρ 用 held_pool 跨状态（均值 + 最小） ----------
old = """        # 护拦①：held-out 状态排序 ρ（当前 vs 上一代快照）
        if held_t is not None and gen >= 1:
            with torch.no_grad():
                qc = qnet(held_t, held_m, held_hp, held_lm)[0].cpu().tolist()
                qp = prev_net(held_t, held_m, held_hp, held_lm)[0].cpu().tolist()
            rho = spearman_rho(qc, qp)
            prev_rho = getattr(sys.modules[__name__], '_last_rho', None)
            sys.modules[__name__]._last_rho = rho
            print(f"  护拦① held-out 排序 ρ(当前 vs 上代): {rho:.4f}", flush=True)
            if prev_rho is not None and rho < prev_rho - 0.15:
                print(f"[G1] ρ {rho:.3f} 较上代 {prev_rho:.3f} 降 >0.15 → 排序被冲垮，终止",
                      flush=True)
                sys.exit(5)"""
new = """        # 护拦①：held_pool 跨状态排序 ρ（均值 + 最小；真实 legal_mask 下才有意义）
        if held_pool and gen >= 1:
            rhos = []
            with torch.no_grad():
                for _ht, _hm, _hh, _hl in held_pool:
                    qc = qnet(_ht.to(dev), _hm.to(dev), _hh.to(dev), _hl.to(dev))[0].cpu().tolist()
                    qp = prev_net(_ht.to(dev), _hm.to(dev), _hh.to(dev), _hl.to(dev))[0].cpu().tolist()
                    rhos.append(spearman_rho(qc, qp))
            rho_mean = statistics.mean(rhos)
            rho_min = min(rhos)
            prev_rho = getattr(sys.modules[__name__], '_last_rho', None)
            sys.modules[__name__]._last_rho = rho_mean
            print(f"  护拦① ρ 跨{len(rhos)}状态: 均值 {rho_mean:.4f} / 最小 {rho_min:.4f}", flush=True)
            if prev_rho is not None and rho_mean < prev_rho - 0.15:
                print(f"[G1] ρ 均值 {rho_mean:.3f} 较上代 {prev_rho:.3f} 降 >0.15 → 排序被冲垮，终止",
                      flush=True)
                sys.exit(5)"""
assert s.count(old) == 1, "rho pool"
s = s.replace(old, new)

# ---------- 打印扩展：分锚 win/grad/Δθ ----------
old = """        mch = gen_wr[-1]['chosen']
        mean_loss = loss_sum / max(1, n_loss)
        print(f"[M2 gen{gen}] 局数 {n_games} | 三锚 {dict(kind_cnt)} | "
              f"loss {mean_loss:+.4f} | chosen logit {mch:+.3f} | "
              f"z基线 {z_baseline:+.3f} | 对规则锚 {wr:.1f}% ({time.time()-t0:.0f}s)",
              flush=True)"""
new = """        mch = gen_wr[-1]['chosen']
        mean_loss = loss_sum / max(1, n_loss)
        kind_wr = {k: 100.0 * kind_win.get(k, 0) / max(1, kind_cnt.get(k, 1))
                   for k in kind_cnt}
        gnorm = statistics.mean(grad_norms) if grad_norms else float('nan')
        print(f"[M2 gen{gen}] 局数 {n_games} | 三锚 {dict(kind_cnt)} | "
              f"分锚胜率 {kind_wr} | loss {mean_loss:+.4f} | chosen {mch:+.3f} | "
              f"z基线 {z_baseline:+.3f} | grad_norm {gnorm:.4f} | Δθ {delta_t:.4f} | "
              f"对规则锚 {wr:.1f}% ({time.time()-t0:.0f}s)",
              flush=True)"""
assert s.count(old) == 1, "print ext"
s = s.replace(old, new)

io.open(p, 'w', encoding='utf-8', newline='').write(s)
print("patch2b ok")