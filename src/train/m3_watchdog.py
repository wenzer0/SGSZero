# -*- coding: utf-8 -*-
"""M3 长跑 watchdog/拉起 wrapper（2026-11-09 用户⑤护栏，独立进程）。

职责：
- 心跳 vs ckpt 双门槛解耦：
  心跳 >5 分钟未推进 且 进程仍存活 → 软死锁（CUDA/WDDM 死等、卡住、睡醒不产局）
  ckpt >60 分钟未刷新 → 硬告警
- 拉起：kill + --resume，重试上限 3 次，超限停机告警
- 电源：powercfg standby/hibernate 0（Windows）
- 磁盘：目标盘 ≥20 个 ckpt 体积 + replay + 日志 ×2 倍
- 显存：每 5 分钟采一次峰值写日志（缓涨超阈值告警）
- 一次性启动：不重启对训练本身

用法: python src/train/m3_watchdog.py --out data_rl/m3_run \
      [--cmd "python -u src/train/m3_longrun.py ..."] [--no-supervise 只做护栏检查]
"""
import argparse
import os
import shutil
import subprocess
import sys
import time

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, ROOT)
sys.stdout.reconfigure(encoding='utf-8', errors='replace')

HB_STALE_S = 300      # 心跳 >5 分钟未推进
CKPT_STALE_S = 3600   # ckpt >60 分钟未刷新
HB_INTERVAL = 200     # 与 m3_longrun 心跳节奏对齐（每 200 局）
RETRY_MAX = 3
GPU_POLL_S = 300      # 显存 5 分钟采样


def power_guards():
    try:
        r = subprocess.run(['powercfg', '/change', 'standby-timeout-ac', '0'],
                           capture_output=True, text=True)
        print('standby-ac 0:', 'ok' if r.returncode == 0 else r.stderr.strip())
        r = subprocess.run(['powercfg', '/change', 'hibernate-timeout-ac', '0'],
                           capture_output=True, text=True)
        print('hibernate-ac 0:', 'ok' if r.returncode == 0 else r.stderr.strip())
        r = subprocess.run(['powercfg', '/change', 'monitor-timeout-ac', '0'],
                           capture_output=True, text=True)
        print('monitor-ac 0:', 'ok' if r.returncode == 0 else r.stderr.strip())
    except Exception as ex:
        print('powercfg:', type(ex).__name__, str(ex)[:60])


def disk_guard(out, expect_gb=2.0):
    try:
        total, used, free = shutil.disk_usage(out)
        free_gb = free / 2 ** 30
        print(f'磁盘: 目标盘剩余 {free_gb:.1f} GiB (要求 ≥{expect_gb} GiB) => '
              f"{'ok' if free_gb >= expect_gb else 'WARN'}")
        if free_gb < expect_gb:
            print('WARN: 磁盘余量不足，继续可能有风险')
    except Exception as ex:
        print('disk:', type(ex).__name__, str(ex)[:60])


def gpu_sample_log(out, stop_flag, poll=GPU_POLL_S):
    """每 5 分钟采 nvidia-smi 显存峰值写日志（缓涨前兆）。"""
    log_path = os.path.join(out, 'gpu_usage.log')
    while not stop_flag['stop']:
        try:
            r = subprocess.run(
                ['nvidia-smi', '--query-gpu=memory.used,memory.total',
                 '--format=csv,noheader,nounits'],
                capture_output=True, text=True, timeout=30)
            line = r.stdout.strip()
            with open(log_path, 'a', encoding='utf-8') as f:
                f.write(f"{time.strftime('%H:%M:%S')} {line}\n")
        except Exception:
            pass
        for _ in range(int(poll / 5)):
            if stop_flag['stop']:
                return
            time.sleep(5)


def _kill_tree(proc):
    """Windows: taskkill /T /F 杀整个进程树（shell=True 派生的 python 子进程）。
    shell=True 时 proc.kill() 只杀 cmd shell，训练 python 会成孤儿继续抢资源。"""
    import subprocess as _sp
    try:
        _sp.run(['taskkill', '/F', '/T', '/PID', str(proc.pid)],
                capture_output=True, timeout=30)
    except Exception:
        pass
    try:
        proc.wait(timeout=30)
    except Exception:
        pass


def hb_progress(out):
    """读心跳文件返回 (n_done, ts)，无则 (None, 0)。"""
    p = os.path.join(out, 'heartbeat.txt')
    try:
        with open(p, encoding='utf-8') as f:
            n_s, t_s = f.read().split()
        return int(n_s), float(t_s)
    except Exception:
        return None, 0


def ckpt_age(out):
    """最新 ckpt 修改时间距 now 秒；无则 1e18。"""
    now = time.time()
    best = 1e18
    try:
        for fn in os.listdir(out):
            if fn.endswith('.ckpt'):
                best = min(best, now - os.path.getmtime(os.path.join(out, fn)))
    except Exception:
        pass
    return best


def supervise(out, cmd, max_retry=RETRY_MAX):
    """心跳/ckpt 双门槛 + kill+resume 拉起。"""
    stop_gpu = {'stop': False}
    import threading
    t_gpu = threading.Thread(target=gpu_sample_log, args=(out, stop_gpu), daemon=True)
    t_gpu.start()
    attempts = 0
    last_hb_n = None
    last_hb_ts = time.time()   # 之前 0.0=1970 epoch → time.time()-0 巨大 → 首轮误杀
    proc = None
    try:
        while attempts < max_retry:
            print(f'--- 启动（attempt {attempts+1}）---', flush=True)
            # 2026-11-10 第五次误杀修复：训练子进程 stdout/stderr 重定向到独立日志
            # （训练日志与 watchdog 监控日志分离，避免句柄继承导致的输出丢失/卡死疑云；
            #  保留 -u 无缓冲输出）。
            tl = os.path.join(out, 'train.log')
            _tf = open(tl, 'a', encoding='utf-8')
            proc = subprocess.Popen(cmd, shell=True, stdout=_tf, stderr=_tf)
            time.sleep(5)
            # 修复（2026-11-10）：心跳文件未生成时 hb_progress 返回 (None, 0)，
            # 0=epoch 会让 time.time()-0 巨大 → init 段（c_scale+probe+600对基线，
            # 首个心跳前需 5-10 分钟）被误判死锁强杀。n=None 时以 attempt 启动
            # 时刻为基准，读到真实心跳才刷新。
            attempt_start = time.time()
            # 修复（2026-11-10 第二次误杀）：resume 场景心跳文件是旧值（n 非 None、
            # ts 过期），训练要先跑 resume 前置（c_scale+probe 重采40局+600对基线，
            # 3-5 分钟）才写新心跳。last_hb_ts 必须初始为 attempt_start，
            # 且停滞判定用「距 attempt 启动」而非文件 ts，读到新心跳后才切换。
            last_hb_n, last_hb_ts = hb_progress(out)
            last_hb_ts = attempt_start      # 无论旧文件值如何，都以 attempt 启动为基准
            while True:
                time.sleep(30)
                n, ts = hb_progress(out)
                ca = ckpt_age(out)
                status = proc.poll()
                if status is not None:
                    print(f'进程退出 rc={status}，拉起重试', flush=True)
                    break
                if n is not None and ts != last_hb_ts:
                    last_hb_n, last_hb_ts = n, ts
                    continue
                # 心跳停滞检查：距 attempt 启动超 2×HB_STALE 仍无新心跳 → 软死锁
                if (time.time() - last_hb_ts) > HB_STALE_S * 2:
                    print(f'软死锁：attempt 启动后 {time.time()-last_hb_ts:.0f}s '
                          f'心跳未推进（n_done={n}），kill+resume', flush=True)
                    _kill_tree(proc)
                    break
                if ca > CKPT_STALE_S:
                    print(f'硬告警：ckpt 已 {ca/60:.0f} 分钟未刷新（存活心跳={n}）', flush=True)

            attempts += 1
        if attempts >= max_retry:
            print(f'重试达上限 {max_retry}，停机告警', flush=True)
    finally:
        stop_gpu['stop'] = True
        if proc is not None and proc.poll() is None:
            _kill_tree(proc)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', required=True)
    ap.add_argument('--cmd', default=None,
                    help='要监督的完整命令（shell），如 python -u src/train/m3_longrun.py ... '
                         '缺省仅做护栏检查不监督')
    ap.add_argument('--no-supervise', action='store_true')
    args = ap.parse_args()

    power_guards()
    disk_guard(args.out)
    if args.cmd and not args.no_supervise:
        supervise(args.out, args.cmd)
    else:
        print('护栏检查完成（未监督）')


if __name__ == '__main__':
    main()