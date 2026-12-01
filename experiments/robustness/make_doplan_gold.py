"""Held-out doPlan instructions with hand gold: the first driving action a reader takes from the text.
Default = the rule label, which a reader checked row by row; OVERRIDES are the rows the reader disagrees with."""
import csv, sys
sys.path.insert(0, 'src')
from core.config import EVAL_LOGS
from language.text import load_annotations

OVERRIDES = {   # annotation_id: (gold, reason)
    'doplan_000690': ('straight', '"Proceed past this traffic light and turn left ..." - first action is to go through'),
    'doplan_001343': ('straight', '"Drive through this light and turn left ..." - first action is to go through'),
    'doplan_002308': ('straight', '"Go straight through this intersection and make a left ..."'),
    'doplan_003687': ('straight', '"Go past this light, and at the next light make a left."'),
    'doplan_003918': ('straight', '"Pass this traffic light, then take a left at the next one."'),
    'doplan_002353': ('lane_right', '"Change to right line before the white van" - "line" is a typo for lane'),
    'doplan_005101': ('stop', '"let the 2 cars from behind pass you then go back on the road" - first wait'),
}
city = {r['clip_id']: r['city'] for r in csv.DictReader(open('data/nuplan/doplan_clip_inventory.csv'))}
rows = [i for i in load_annotations('data/nuplan/doplan/release_annotationsV1.csv') if i.clip_id in EVAL_LOGS]
assert set(OVERRIDES) <= {i.annotation_id for i in rows}
with open(sys.argv[1], 'w', newline='', encoding='utf-8') as f:
    w = csv.writer(f)
    w.writerow(['case_id', 'clip_id', 'city', 'text', 'gold', 'rule_label', 'override_reason'])
    for i in rows:
        gold, why = OVERRIDES.get(i.annotation_id, (i.rule_intent, ''))
        w.writerow([i.annotation_id, i.clip_id, city[i.clip_id], i.text, gold, i.rule_intent, why])
print(len(rows), 'rows,', len(OVERRIDES), 'overrides')
