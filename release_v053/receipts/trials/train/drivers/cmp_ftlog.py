"""line-by-line comparison of the first part of a fine-tune log with the frozen log (same args, same data)."""
import json, sys


def parse(p):
    head = {}; steps = {}
    for l in open(p, errors='replace'):
        l = l.strip()
        if l.startswith('class counts'):
            head['class_counts'] = l
        elif l.startswith('{'):
            try:
                x = json.loads(l)
            except Exception:
                continue
            if 'clouds' in x: head['clouds'] = x
            elif 'selection_goal_mIoU' in x and 'step' in x: steps[('sel', x['step'])] = x
            elif 'loss' in x: steps[('loss', x['step'])] = x
    return head, steps


a, sa = parse(sys.argv[1]); b, sb = parse(sys.argv[2])
print('clouds equal', a.get('clouds') == b.get('clouds'), a.get('clouds'))
print('class counts equal', a.get('class_counts') == b.get('class_counts'), a.get('class_counts'))
for k in sorted(sa, key=lambda t: (t[1], t[0])):
    if k not in sb: continue
    x, y = sa[k], sb[k]
    if k[0] == 'sel':
        print('step', k[1], 'selection mIoU trial', round(x['selection_goal_mIoU'], 6), 'frozen', round(y['selection_goal_mIoU'], 6), 'abs diff', round(abs(x['selection_goal_mIoU'] - y['selection_goal_mIoU']), 6))
    else:
        print('step', k[1], 'loss trial', x['loss'], 'frozen', y['loss'], 'lr equal', x['lr'] == y['lr'], 's/cloud', x['s_per_cloud'], y['s_per_cloud'])
