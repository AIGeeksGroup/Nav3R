#!/usr/bin/env python3
"""Journalled serial execution of the unchanged v30 per-video audit.

No acceptance thresholds, source videos, records or navigation outcomes change.
Failures retain identity/path/traceback and do not prevent checking other cases.
"""
import hashlib
import json
import os
from pathlib import Path
import sys
import traceback
from datetime import datetime, timezone
import fcntl

from finalize_cpl983_r21 import CPL, OUT
sys.path.insert(0, str(CPL / 'code/scripts'))
from audit_navigation_videos_v30 import audit_video

def now():
    return datetime.now(timezone.utc).isoformat()

def dump(path, payload):
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + '\n')

def sha(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda: f.read(1 << 20), b''):
            h.update(block)
    return h.hexdigest()

def main():
    target = OUT / 'video_audit_r22'
    target.mkdir(exist_ok=True)
    lock = (target / 'lock').open('a')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    journal = target / 'journal.jsonl'
    previous = {}
    if journal.exists():
        for line in journal.read_text().splitlines():
            item = json.loads(line)
            key = item['arm'] + '/' + item['identity_sha256']
            if key in previous:
                raise RuntimeError('duplicate journal entry')
            previous[key] = item
    failures = []
    checked = 0
    dump(target / 'status.json', {'status': 'running', 'pid': os.getpid(), 'started_at': now(),
        'original_audit_sha256': sha(CPL / 'code/scripts/audit_navigation_videos_v30.py'),
        'thresholds_changed': False, 'parallel_video_jobs': 1})
    with journal.open('a', buffering=1) as stream:
        for arm in ('baseline', 'correct'):
            rows = []
            for file in sorted((OUT / 'fresh917' / arm).glob('records_*.jsonl')):
                with file.open() as source:
                    for line in source:
                        if line.strip():
                            rows.append(json.loads(line))
            identities = [r['identity_sha256'] for r in rows]
            if len(rows) != 917 or len(set(identities)) != 917:
                raise RuntimeError('unexpected record coverage')
            for row in rows:
                video = Path(row['video'])
                identity = row['identity_sha256']
                key = arm + '/' + identity
                print(now(), 'checking', checked + 1, arm, identity, str(video), flush=True)
                if key in previous:
                    item = previous[key]
                    if item['video_sha256'] != sha(video):
                        raise RuntimeError('video changed since prior journal entry')
                else:
                    item = {'arm': arm, 'identity_sha256': identity, 'video': str(video), 'started_at': now()}
                    try:
                        item['video_sha256'] = sha(video)
                        item['audit'] = audit_video(row)
                        item['status'] = 'passed'
                    except Exception:
                        item.setdefault('video_sha256', None)
                        item['status'] = 'failed'
                        item['traceback'] = traceback.format_exc()
                    item['finished_at'] = now()
                    stream.write(json.dumps(item) + '\n')
                    stream.flush()
                checked += 1
                if item['status'] != 'passed':
                    failures.append(item)
                dump(target / 'status.json', {'status': 'running', 'pid': os.getpid(),
                    'checked': checked, 'expected': 1834, 'failures': len(failures), 'updated_at': now()})
    dump(target / 'failures.json', failures)
    dump(target / 'status.json', {'status': 'passed' if not failures else 'failed',
         'checked': checked, 'expected': 1834, 'failures': len(failures), 'completed_at': now(),
         'criteria': 'Unchanged v30: dimensions/frame count/FPS and first-middle-last frame quality; not full-frame decode.'})

if __name__ == '__main__':
    main()
