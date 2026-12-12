# -*- coding: utf-8 -*-
"""
engine - lightweight Sanguosha "Binglin Chengxia" Dou Dizhu engine (pure logic, no DOM)

Reference: engine/规则事实表_v2.md (extracted from the full source)

Modules:
- cards.py   cards (standard 108 + Binglin replacements)
- core.py    core (turns / resolution chain / distance / judgement)
- effects.py card effects
- skills.py  skill system and the 31 generals' skills
- mode_doudizhu.py Binglin Chengxia Dou Dizhu mode
- ai.py      rule-based AI policy layer

Usage:
    from engine.mode_doudizhu import DoudizhuGame
    from engine.ai import RuleAI
    g = DoudizhuGame(strat=RuleAI())
    result = g.run_full_game()
"""

__all__ = ['cards', 'core', 'effects', 'skills', 'mode_doudizhu', 'ai']