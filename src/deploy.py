# -*- coding: utf-8 -*-
"""
src/deploy.py — v3：策略+价值 联合决策（双网部署层）

决策路径（任务A：出/不出）:
  1) 策略头 P(出)          —— 模式匹配"该不该出"
  2) 价值头 V(s) ∈ [0,1]   —— 局面价值（训练时对启发式局面分回归；RL 阶段换真胜负）
  3) 门控 + 价值自适应:
     高置信（P≥0.90 / P≤0.10）→ 信模型
     犹豫想出区（0.50≤P<0.90）：
        价值自适应（默认）：
          V(s) 高（局面好）→ 忍（保守，别乱出毁优势）——守卫生效
          V(s) 低（局面差）→ 出（进取，搏一搏）
        守卫兜底（可选）：
          防御主导且血量健康 → 忍（规则补丁）
"""
import os
import json
import sys

import torch

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, ROOT)


class DeployModel:
    GATE_HIGH = 0.90      # P>=0.90 高置信出
    GATE_GUARD_LO = 0.50  # 犹豫想出区起点

    def __init__(self, data_dir='data_v10', ckpt=None, use_value=True):
        os.environ['NN_DATA'] = os.path.join(ROOT, data_dir)
        import src.train.data as D
        import importlib
        importlib.reload(D)
        vocab = D.load_vocab()
        self.vocab = vocab
        self.itos = {v: k for k, v in vocab.items()}
        from src.train.model import PolicyNet
        ckpt = ckpt or os.path.join(ROOT, data_dir, 'taskA_model.pt')
        sd = torch.load(ckpt, map_location='cpu')
        if isinstance(sd, dict) and 'model' in sd:
            sd = sd['model']
        # 探测模型有无 state_value 头：有就开
        has_sv = any(k.startswith('state_value_head') for k in sd.keys())
        model = PolicyNet(len(vocab), d_model=512, layers=4, value_head=True,
                          state_value=has_sv)
        missing = [k for k in model.state_dict() if k not in sd]
        if missing:
            # 兼容无 sv 头的旧模型：未加载的保持随机初始化
            pass
        model.load_state_dict(sd, strict=False)
        model.eval()
        self.model = model
        self.use_value = use_value and has_sv

    # ---------------- 编码：记录 -> 模型输入 ----------------
    def _encode_record(self, rec):
        from src.tok.tokenizer import Tokenizer
        tok = Tokenizer(self.vocab)
        ids, hand_pos, _ = tok.encode_state_detailed(rec)
        t = torch.tensor(ids).unsqueeze(0)
        n = len(ids)
        m = torch.zeros(1, n, dtype=torch.bool)
        m[0, :n] = True
        try:
            sp = torch.tensor([ids.index(self.vocab["[SELF]"])])
        except ValueError:
            sp = torch.tensor([0])
        hp = torch.tensor(hand_pos, dtype=torch.long).unsqueeze(0)
        return t, m, sp, hp

    @torch.no_grad()
    def _model_out(self, rec):
        """返回 (logits, V(s) 或 None)。"""
        t, m, sp, hp = self._encode_record(rec)
        out = self.model(t, m, sp, hp)
        if self.use_value:
            # forward 有 hand_pos -> (logits, vlogits, valid, sv) 4元组
            logits, _, _, sv = out
            return logits, sv.item()
        logits = out[0] if isinstance(out, tuple) else out
        return logits, None

    def _model_prob(self, rec):
        logits, _ = self._model_out(rec)
        return logits.softmax(-1)[0, 1].item()

    def _model_value(self, rec):
        logits, sv = self._model_out(rec)
        return sv

    # ---------------- 价值自适应决策（双网主决策）----------------
    def decide(self, rec):
        logits, sv = self._model_out(rec)
        p = logits.softmax(-1)[0, 1].item()
        if p >= self.GATE_HIGH:
            return {"play": True, "confidence": p, "decided_by": "model",
                    "reason": "高置信出牌", "value": sv}
        if p >= self.GATE_GUARD_LO:
            # 犹豫想出区：价值自适应
            if self.use_value and sv is not None:
                # V 高=局面好 → 保守忍；V 低=局面差 → 进取出
                if sv >= 0.5:
                    return {"play": False, "confidence": p, "decided_by": "value",
                            "reason": "局面价值高(%.2f)，保守忍防乱出" % sv, "value": sv}
                return {"play": True, "confidence": p, "decided_by": "value",
                        "reason": "局面价值低(%.2f)，进取出手" % sv, "value": sv}
            # 无价值头：回退守卫
            play, reason = self._guard_decide(rec)
            return {"play": play, "confidence": p, "decided_by": "guard",
                    "reason": reason, "value": sv}
        # 高置信不出 + 犹豫想忍区：信模型
        return {"play": False, "confidence": p, "decided_by": "model",
                "reason": "模型判不出", "value": sv}

    # ---------------- 规则守卫（无价值头时的回退 / 价值决策的规则层参考）----------------
    def _guard_decide(self, rec):
        st = rec.get("state") or {}
        hand = st.get("hand") or []
        st_hp = st.get("hp")
        st_maxhp = st.get("maxHp") or 3
        names = []
        for c in hand:
            if isinstance(c, dict):
                names.append(c.get("name", ""))
            else:
                names.append(str(c))
        if not names:
            return False, "无手牌，忍"
        DEF = ('shan', 'tao', 'wuxie', 'jiu')
        ATT = ('sha', 'nanman', 'wanjian', 'juedou', 'huogong', 'guohe',
               'shunshou', 'wuzhong', 'tiesuo')
        n_def = sum(1 for n in names if n in DEF)
        n_att = sum(1 for n in names if n in ATT)
        low_hp = (st_hp is not None and st_hp <= (st_maxhp // 2))
        if n_def >= len(names) - n_att and n_def > 0:
            if low_hp:
                return True, "低血必须出手求生，放行"
            if n_def >= n_att + 1:
                return False, "血量健康且手牌防御主导(%d/%d)，忍" % (n_def, len(names))
            return True, "防御牌多但未绝对主导，可轻出"
        return True, "手牌有进攻牌，放行"

    # ---------------- 记录级评估（A/B/C 对比）----------------
    def evaluate_records(self, records, labels, mode='value'):
        """mode: 'plain' 纯模型 | 'guard' 守卫 | 'value' 价值自适应。"""
        cm = {"tn": 0, "fp": 0, "fn": 0, "tp": 0}
        guard_calls = 0
        for rec, lab in zip(records, labels):
            d = self.decide(rec) if mode == 'value' else self._decide_mode(rec, mode)
            play = d["play"]
            if d["decided_by"] in ("value", "guard"):
                guard_calls += 1
            if play:
                cm["tp" if lab == 1 else "fp"] += 1
            else:
                cm["tn" if lab == 0 else "fn"] += 1
        n = sum(cm.values())
        return {"acc": 100 * (cm["tn"] + cm["tp"]) / max(1, n),
                "fpr": 100 * cm["fp"] / max(1, n),
                "fnr": 100 * cm["fn"] / max(1, n),
                "cm": cm, "guard_calls": guard_calls, "n": n}

    def _decide_mode(self, rec, mode):
        p = self._model_prob(rec)
        if mode == 'plain':
            return {"play": p >= 0.5, "decided_by": "model"}
        # guard: 犹豫想出区交守卫
        if p >= self.GATE_HIGH:
            return {"play": True, "decided_by": "model"}
        if p >= self.GATE_GUARD_LO:
            play, reason = self._guard_decide(rec)
            return {"play": play, "decided_by": "guard", "reason": reason}
        return {"play": False, "decided_by": "model"}


def load_val_records(data_dir='data_v10', src='source_full.jsonl'):
    import random as _r
    path = os.path.join(ROOT, data_dir, src)
    rows = []
    with open(path, encoding='utf-8') as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rows.append(json.loads(line))
    if not rows:
        return [], []
    gids = sorted({r.get('gid') for r in rows})
    rng = _r.Random(7)
    rng.shuffle(gids)
    n_val = max(1, int(len(gids) * 0.05))
    val_gids = set(gids[:n_val])
    val, labels = [], []
    for r in rows:
        if r.get('gid') in val_gids and r.get('kind') == 'chooseToUse':
            val.append(r)
            res = r.get('result') or {}
            lab = 1 if (res.get('cards') and isinstance(res.get('cards'), list) and res['cards']) else 0
            labels.append(lab)
    return val, labels


if __name__ == '__main__':
    dm = DeployModel('data_v10')
    recs, labels = load_val_records('data_v10')
    print(f"val 记录 {len(recs)} | 模型价值头可用: {dm.use_value}")
    for mode in ('plain', 'guard', 'value'):
        r = dm.evaluate_records(recs, labels, mode=mode)
        print(f"{mode:<6}: acc {r['acc']:.1f}% 乱出 {r['fpr']:.1f}% 漏出 {r['fnr']:.1f}% 接入 {r['guard_calls']}")