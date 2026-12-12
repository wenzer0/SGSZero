# Engine can_use completeness table (action-space consistency audit)

> Purpose: can_use must agree with the Noname rules, otherwise the action space is larger than
> reality and B will pick "cards that cannot actually be played".
> This is the third train/deploy mismatch (the first two: deck bucketing, legal_mask).

## Completeness table (2026-11-01)

| Card | Target type | Precondition | can_use status |
|---|---|---|---|
| sha | single target | uses not exhausted, within range | ✅ |
| tao | single target (self / dying) | someone is dying, or self is wounded | ✅ |
| shunshou | single target | distance 1, target holds cards | ✅ fixed |
| guohe | single target | target holds cards | ✅ fixed |
| wuzhong | no target | none | ✅ |
| huogong | single target | **target holds hand cards** | ❌ to be added |
| juedou | single target | **target holds hand cards (can play sha)** | ❌ to be added |
| lebu | single target | **no lebu in target's judgement area** | ❌ to be added |
| bingliang | single target | **no bingliang in target's judgement area** | ❌ to be added |
| tiesuo | single target | **target is not chained** | ❌ to be added |
| nanman | AOE, all other players | at least 1 other living player (sha/shan not checked) | ❓ to confirm |
| wanjian | AOE, all other players | at least 1 other living player (shan not checked) | ❓ to confirm |
| wuxie | reactive | a trick card is being resolved | ❓ to confirm |
| shan | reactive | a sha is aimed at self | ✅ no active can_use needed |

## Key distinctions (easy to get wrong)

- **huogong / juedou**: must check "target holds hand cards" — an empty-handed target cannot be resolved at all
- **nanman / wanjian**: only check "is there a legal target" (≥1 other living player); do not check whether the target holds sha/shan — losing HP without a sha is the rule itself

## Discipline

- Order for adding a card: **add can_use first, then put the card into the deck** (never write only the resolution)
- Suggested assertion in cards.py: `assert card_name in CAN_USE_HANDLERS`
- Once can_use is completed, all historical results are void (the action space changed, results are no longer comparable)
- After completing it, re-run the 12-game audit and check three numbers: execution rate >95% / average rounds ~16 / B plays ~40 cards
