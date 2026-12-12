# Deployment consistency checklist (systematic risk control)

> Background: this project has already hit 2 bugs caused by train/deploy mismatch
> (deck bucketing, legal_mask). This is the most frequent bug class here.
> Run this 10-minute checklist before every deployment (changing deploy code, adding a task, retraining a model).

## Check items

- [ ] **Same tokenizer version**: deployment uses the same tokenizer file and the same vocab.json (not a copy that merely "looks like" it)
- [ ] **Same vocabulary hash**: md5/sha of the deployment vocab equals the training vocab (guards against build-order or content drift)
- [ ] **State encoding aligned token by token**: sample 100 records and compare "state encoding emitted by the engine" against "encoding used in training data", token by token (already implemented in gate_encoding.py)
- [ ] **legal_mask from the same can_use function**: at deployment, mask = computed live from the engine's can_use, never the all-ones default (root cause of this bug)
- [ ] **Same action format**: token id semantics of action[0] match training (ACT_USE etc.)
- [ ] **Same model input dimensions**: token length cap, hand_pos/max_hand, self_pos position match training
- [ ] **deck bucketing uses the same _deck_bucket**: at inference the deck must also pass through the same bucketing function (root cause of the first bug)
- [ ] **Report execution rate before win rate**: first line of any experiment report = execution rate % (only look at win rate if >95%)

## Run before every deployment (10 minutes)

1. `python engine/gate_encoding.py --n 100` (encoding aligned token by token)
2. Execution-rate audit (same approach as audit_exec2.py): cards B selects → cards the engine actually plays, hit rate >95%
3. If any check fails → stop, fix it first, do not proceed to win-rate comparison

## Known pitfall cases

| Date | Bug | Symptom | Root cause |
|---|---|---|---|
| 2026-10-31 | deck bucketing | rebuilt pile count ≠ training record | rebuild does not rebuild piles (161) vs 146 in training |
| 2026-11-01 | legal_mask all ones | 29% of decisions picked unplayable cards, average rounds 16→47.9 | deployment passed all ones, training computed can_use live |
