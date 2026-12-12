# -*- coding: utf-8 -*-
"""
engine/cards.py - card definitions (standard 108 + Binglin Chengxia replacements)

Source: section 2 of engine/规则事实表_v2.md:
- standard pile from card/standard.js L3178-3288 (108 cards, checked one by one)
- Binglin Chengxia replacePile (doudizhu.js L30-53) replacement table

Design: plain data tables plus a few classification helpers. Adding a card = one row in STD_DECK.
No resolution logic is hard-coded here (resolution lives in engine/rules.py).
"""

# Suits: spade / club / heart / diamond
SUITS = ['spade', 'club', 'heart', 'diamond']
SUIT_CN = {'spade': '黑桃', 'club': '梅花', 'heart': '红桃', 'diamond': '方块'}
COLOR = {'spade': 'black', 'club': 'black', 'heart': 'red', 'diamond': 'red'}

# Ranks: 1=A, 11=J, 12=Q, 13=K
NUMBER_CN = {1: 'A', 11: 'J', 12: 'Q', 13: 'K'}

# Card types
T_BASIC = 'basic'   # basic card
T_TRICK = 'trick'   # trick
T_DELAY = 'delay'   # delayed trick
T_EQUIP = 'equip'   # equipment

# Equipment subtypes (Noname: equip1 weapon / equip2 armor / equip3 +1 horse / equip4 -1 horse)
ST_WEAPON = 'equip1'
ST_ARMOR = 'equip2'
ST_HP1 = 'equip3'   # +1 horse (others count +1 distance to you)
ST_HP2 = 'equip4'   # -1 horse (you count -1 distance to others)


class Card:
    __slots__ = ('name', 'suit', 'number', 'cardtype', 'subtype', 'nature', 'cid')

    def __init__(self, name, suit, number, cid=0):
        self.name = name
        self.suit = suit
        self.number = number  # 1..13
        self.cardtype = CARD_TYPE.get(name, T_TRICK if name in TRICK_MAP else T_BASIC)
        self.subtype = SUBTYPE_MAP.get(name)
        self.nature = CARD_NATURE.get(name, [])  # e.g. ['thunder']
        self.cid = cid

    # ---- convenience ----
    @property
    def color(self):
        return COLOR[self.suit]

    def __repr__(self):
        return f'<{NUMBER_CN.get(self.number, self.number)}{SUIT_CN[self.suit]}{self.name} id={self.cid}>'


# ---- card property tables ----
# equipment types
SUBTYPE_MAP = {
    'zhuge': ST_WEAPON, 'cixiong': ST_WEAPON, 'qinggang': ST_WEAPON,
    'qinglong': ST_WEAPON, 'zhangba': ST_WEAPON, 'guanshi': ST_WEAPON,
    'fangtian': ST_WEAPON, 'qilin': ST_WEAPON, 'hanbing': ST_WEAPON,
    'bagua': ST_ARMOR, 'renwang': ST_ARMOR,
    'jueying': ST_HP1, 'dilu': ST_HP1, 'zhuahuang': ST_HP1,
    'chitu': ST_HP2, 'dawan': ST_HP2, 'zixin': ST_HP2,
    'toushiche': ST_WEAPON,
    # junzheng equips
    'guding': ST_WEAPON, 'zhuque': ST_WEAPON,
    'tengjia': ST_ARMOR, 'baiyin': ST_ARMOR,
    'hualiu': ST_HP1,               # +1 horse (verified: equip3/globalTo)
    'muniu': 'equip5',              # treasure slot (jubao)
}
# tricks
TRICK_MAP = {
    'wugu', 'taoyuan', 'nanman', 'wanjian', 'juedou', 'wuzhong',
    'shunshou', 'guohe', 'jiedao', 'wuxie', 'lebu', 'shandian',
    'shuiyanqijuny', 'luojingxiashi', 'baiyidujiang', 'binglinchengxia',
    # junzheng tricks
    'huogong', 'tiesuo',
}
# delayed tricks
DELAY_MAP = {'lebu', 'shandian', 'binglinchengxia', 'bingliang'}
CARD_TYPE = {}
for n in ('sha', 'shan', 'tao', 'jiu'):
    CARD_TYPE[n] = T_BASIC
for n in TRICK_MAP:
    CARD_TYPE[n] = T_DELAY if n in DELAY_MAP else T_TRICK
for n in SUBTYPE_MAP:
    CARD_TYPE[n] = T_EQUIP

# elemental damage cards (absent from the standard pile; fire/thunder Slash are produced by skills)
CARD_NATURE = {
    'shandian': ['thunder'],
    'shuiyanqijuny': ['thunder'],
}

# ---- weapon attack range (negative attackFrom -> range = 1 - |attackFrom|) ----
WEAPON_RANGE = {
    'zhuge': 1, 'cixiong': 2, 'qinggang': 2, 'hanbing': 2,
    'qinglong': 3, 'zhangba': 3, 'guanshi': 3,
    'fangtian': 4, 'qilin': 5,
    'toushiche': 1,  # Catapult (Binglin); its range is handled generically here
    'guding': 2,     # junzheng ancient sword (attackFrom:-1 -> range 2)
    'zhuque': 4,     # Junzheng Zhuque Yushan (attackFrom:-3 -> range 4)
}


def attack_range_for(weapon_name):
    """Weapon attack range. No weapon -> 1."""
    if not weapon_name:
        return 1
    return WEAPON_RANGE.get(weapon_name, 1)


# ============================================================
# Standard pile: card/standard.js L3178-3288, 108 cards in total
# Format: (suit, rank, card name)
# ============================================================
STD_DECK = [
    # Slash (sha) x30
    ('spade', 7, 'sha'), ('spade', 8, 'sha'), ('spade', 8, 'sha'),
    ('spade', 9, 'sha'), ('spade', 9, 'sha'), ('spade', 10, 'sha'), ('spade', 10, 'sha'),
    ('club', 2, 'sha'), ('club', 3, 'sha'), ('club', 4, 'sha'), ('club', 5, 'sha'),
    ('club', 6, 'sha'), ('club', 7, 'sha'), ('club', 8, 'sha'), ('club', 8, 'sha'),
    ('club', 9, 'sha'), ('club', 9, 'sha'), ('club', 10, 'sha'), ('club', 10, 'sha'),
    ('club', 11, 'sha'), ('club', 11, 'sha'),
    ('heart', 10, 'sha'), ('heart', 10, 'sha'), ('heart', 11, 'sha'),
    ('diamond', 6, 'sha'), ('diamond', 7, 'sha'), ('diamond', 8, 'sha'),
    ('diamond', 9, 'sha'), ('diamond', 10, 'sha'), ('diamond', 13, 'sha'),
    # Dodge (shan) x15
    ('heart', 2, 'shan'), ('heart', 2, 'shan'), ('heart', 13, 'shan'),
    ('diamond', 2, 'shan'), ('diamond', 2, 'shan'), ('diamond', 3, 'shan'),
    ('diamond', 4, 'shan'), ('diamond', 5, 'shan'), ('diamond', 6, 'shan'),
    ('diamond', 7, 'shan'), ('diamond', 8, 'shan'), ('diamond', 9, 'shan'),
    ('diamond', 10, 'shan'), ('diamond', 11, 'shan'), ('diamond', 11, 'shan'),
    # Peach (tao) x8
    ('heart', 3, 'tao'), ('heart', 4, 'tao'), ('heart', 6, 'tao'),
    ('heart', 7, 'tao'), ('heart', 8, 'tao'), ('heart', 9, 'tao'), ('heart', 12, 'tao'),
    ('diamond', 12, 'tao'),
    # weapons x10
    ('club', 1, 'zhuge'), ('diamond', 1, 'zhuge'),
    ('spade', 2, 'cixiong'), ('spade', 6, 'qinggang'), ('spade', 5, 'qinglong'),
    ('spade', 12, 'zhangba'), ('diamond', 5, 'guanshi'), ('diamond', 12, 'fangtian'),
    ('heart', 5, 'qilin'), ('spade', 2, 'hanbing'),
    # armor x3
    ('spade', 2, 'bagua'), ('club', 2, 'bagua'), ('club', 2, 'renwang'),
    # +1 horse x3
    ('spade', 5, 'jueying'), ('club', 5, 'dilu'), ('heart', 13, 'zhuahuang'),
    # -1 horse x3
    ('heart', 5, 'chitu'), ('spade', 13, 'dawan'), ('diamond', 13, 'zixin'),
    # tricks: Wugu x2, Taoyuan x1, Nanman x3, Wanjian x1, Juedou x3
    ('heart', 3, 'wugu'), ('heart', 4, 'wugu'),
    ('heart', 1, 'taoyuan'),
    ('spade', 7, 'nanman'), ('spade', 13, 'nanman'), ('club', 7, 'nanman'),
    ('heart', 1, 'wanjian'),
    ('spade', 1, 'juedou'), ('club', 1, 'juedou'), ('diamond', 1, 'juedou'),
    # Wuzhong Shengyou x4
    ('heart', 7, 'wuzhong'), ('heart', 8, 'wuzhong'), ('heart', 9, 'wuzhong'), ('heart', 11, 'wuzhong'),
    # Shunshou Qianyang x5
    ('spade', 3, 'shunshou'), ('spade', 4, 'shunshou'), ('spade', 11, 'shunshou'),
    ('diamond', 3, 'shunshou'), ('diamond', 4, 'shunshou'),
    # Guohe Chaiqiao x6
    ('spade', 3, 'guohe'), ('spade', 4, 'guohe'), ('spade', 12, 'guohe'),
    ('club', 3, 'guohe'), ('club', 4, 'guohe'), ('heart', 12, 'guohe'),
    # Jiedao Sharen x2
    ('club', 12, 'jiedao'), ('club', 13, 'jiedao'),
    # Wuxie Keji x4
    ('spade', 11, 'wuxie'), ('club', 12, 'wuxie'), ('club', 13, 'wuxie'), ('diamond', 12, 'wuxie'),
    # Lebusishu x3
    ('spade', 6, 'lebu'), ('club', 6, 'lebu'), ('heart', 6, 'lebu'),
    # Shandian x2
    ('spade', 1, 'shandian'), ('heart', 12, 'shandian'),
]

# ---- Junzheng pile (card/extra.js L988-1046, cross-validated against the official set) ----
# Format: (suit, rank, name, nature); nature fire/thunder drives Iron Chain conduction
JUNZHENG_DECK = [
    # Fire Slash x5
    ('heart', 4, 'sha', 'fire'), ('heart', 7, 'sha', 'fire'),
    ('heart', 10, 'sha', 'fire'), ('diamond', 4, 'sha', 'fire'),
    ('diamond', 5, 'sha', 'fire'),
    # Thunder Slash x9
    ('spade', 4, 'sha', 'thunder'), ('spade', 5, 'sha', 'thunder'),
    ('spade', 6, 'sha', 'thunder'), ('spade', 7, 'sha', 'thunder'),
    ('spade', 8, 'sha', 'thunder'),
    ('club', 5, 'sha', 'thunder'), ('club', 6, 'sha', 'thunder'),
    ('club', 7, 'sha', 'thunder'), ('club', 8, 'sha', 'thunder'),
    # Dodge x9
    ('heart', 8, 'shan'), ('heart', 9, 'shan'), ('heart', 11, 'shan'), ('heart', 12, 'shan'),
    ('diamond', 6, 'shan'), ('diamond', 7, 'shan'), ('diamond', 8, 'shan'),
    ('diamond', 10, 'shan'), ('diamond', 11, 'shan'),
    # Peach x4
    ('heart', 5, 'tao'), ('heart', 6, 'tao'),
    ('diamond', 2, 'tao'), ('diamond', 3, 'tao'),
    # Wine x5
    ('diamond', 9, 'jiu'), ('spade', 3, 'jiu'), ('spade', 9, 'jiu'),
    ('club', 3, 'jiu'), ('club', 9, 'jiu'),
    # equipment: +1 horse Hualiu / Baiyin Shizi / Tengjia x2 / Guding Dao / Zhuque Yushan / Muniu Liuma
    ('diamond', 13, 'hualiu'),
    ('club', 1, 'baiyin'),
    ('spade', 2, 'tengjia'), ('club', 2, 'tengjia'),
    ('spade', 1, 'guding'),
    ('diamond', 1, 'zhuque'),
    # tricks: Huogong x3 / Tiesuo x6 / Bingliang x2 (delayed) / Wuxie x3
    ('heart', 2, 'huogong'), ('heart', 3, 'huogong'), ('diamond', 12, 'huogong'),
    ('spade', 11, 'tiesuo'), ('spade', 12, 'tiesuo'),
    ('club', 10, 'tiesuo'), ('club', 11, 'tiesuo'), ('club', 12, 'tiesuo'), ('club', 13, 'tiesuo'),
    ('spade', 10, 'bingliang'), ('club', 4, 'bingliang'),
    ('heart', 1, 'wuxie'), ('heart', 13, 'wuxie'), ('spade', 13, 'wuxie'),
    # treasures
    ('diamond', 5, 'muniu'),
]

# ---- Binglin Chengxia replacePile (doudizhu.js L30-53) ----
# original name -> replacement (Lebusishu is dispatched by suit)
REPLACE_MAP = {
    'shuiyanqijunx': 'shuiyanqijuny',   # Shuiyan Qijun (variant) -> Shuiyan Qijun
    'bingliang': 'binglinchengxia',     # Bingliang Cunduan -> Binglin Chengxia
    'fangtian': 'toushiche',            # Fangtian Huaji -> Catapult
    'wutiesuolian': 'toushiche',        # Wutie Suolian -> Catapult
}
LEBU_REPLACE = {
    'spade': 'shuiyanqijuny',   # Le (spade) -> Shuiyan Qijun
    'club': 'luojingxiashi',    # Le (club) -> Luojing Xiashi
    'heart': 'baiyidujiang',    # Le (heart) -> Baiyi Dujiang
    'diamond': 'baiyidujiang',  # Le (diamond) -> Baiyi Dujiang
}

# New cards introduced by the Binglin replacement (effects live in rules.py; only names here)
BINGLIN_NEW_CARD_NAMES = {
    'shuiyanqijuny', 'luojingxiashi', 'baiyidujiang', 'binglinchengxia', 'toushiche',
}


def build_std_deck(include_junzheng=False):
    """Build the standard Card list. include_junzheng=True appends the 52 Junzheng cards (160-card unified pile)."""
    deck = [Card(name, suit, number, cid=i) for i, (suit, number, name) in enumerate(STD_DECK)]
    if include_junzheng:
        base = len(deck)
        for i, (suit, number, name, *rest) in enumerate(JUNZHENG_DECK):
            c = Card(name, suit, number, cid=base + i)
            if rest:
                c.nature = [rest[0]]   # fire/thunder
            deck.append(c)
    return deck


def apply_binglin_replace(deck):
    """Binglin Chengxia replacement (doudizhu.js replacePile). Takes a Card list and rewrites name in place."""
    for c in deck:
        if c.name in REPLACE_MAP:
            c.name = REPLACE_MAP[c.name]
        elif c.name == 'lebu':
            c.name = LEBU_REPLACE[c.suit]
    return deck


def build_binglin_deck():
    """Full Binglin pile = standard 108 + Junzheng 52 + replacePile (Bingliang, Fangtian and friends)."""
    deck = build_std_deck(include_junzheng=True)
    apply_binglin_replace(deck)
    return deck


def build_full_deck():
    """Casual/official full pile = standard 108 + Junzheng 52 (no replacement)."""
    return build_std_deck(include_junzheng=True)


if __name__ == '__main__':
    d = build_binglin_deck()
    from collections import Counter
    cnt = Counter(c.name for c in d)
    print('Binglin pile size:', len(d))
    for name, n in sorted(cnt.items()):
        print(f'  {name}: {n}')
    print('Binglin-exclusive cards after replacement:', {n: cnt[n] for n in BINGLIN_NEW_CARD_NAMES if cnt[n]})