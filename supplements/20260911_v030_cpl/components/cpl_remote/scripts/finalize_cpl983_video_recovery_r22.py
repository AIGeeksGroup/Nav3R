#!/usr/bin/env python3
"""Close the journalled unchanged-criteria video audit without erasing r21 failure."""
import json
from pathlib import Path
import subprocess
import sys
from finalize_cpl983_r21 import CPL, OUT, now, sha, write

def main():
    status = json.loads((OUT / 'video_audit_r22/status.json').read_text())
    if status.get('status') != 'passed' or status.get('checked') != 1834 or status.get('failures') != 0:
        raise RuntimeError('video audit not complete/passed; do not finalize')
    manifest = json.loads((OUT / 'source_manifest.json').read_text())
    for item in manifest['files']:
        if sha(Path(item['path'])) != item['sha256']:
            raise RuntimeError('source record changed after identity audit')
    journal_path = OUT / 'video_audit_r22/journal.jsonl'
    journal = [json.loads(x) for x in journal_path.read_text().splitlines() if x.strip()]
    if len(journal) != 1834:
        raise RuntimeError('journal cardinality mismatch')
    expected = {x['identity_sha256'] for x in json.loads((CPL / 'selections/v191_cpl_fresh917.json').read_text())['episodes']}
    for arm in ('baseline', 'correct'):
        rows = [x for x in journal if x['arm'] == arm]
        if len(rows) != 917 or {x['identity_sha256'] for x in rows} != expected:
            raise RuntimeError('journal missing/duplicate identity')
        if any(x['status'] != 'passed' or x['audit']['identity_sha256'] != x['identity_sha256'] for x in rows):
            raise RuntimeError('nonpassed/misaligned journal')
        for item in rows:
            if sha(Path(item['video'])) != item['video_sha256']:
                raise RuntimeError('video changed after audit')
        output = OUT / 'fresh917' / f'{arm}_video_audit.json'
        if output.exists():
            raise RuntimeError('audit output already exists; no overwrite')
        write(output, {'schema': 'nav3r-navigation-video-audit/v30', 'status': 'passed',
            'video_count': 917, 'encoded_resolution_exact': True,
            'frame_count_equals_recorded_action_count': True, 'sampled_frames_nonblank': True,
            'sampled_video_not_frozen': True, 'videos': [x['audit'] for x in rows],
            'recovery_journal': str(journal_path), 'recovery_journal_sha256': sha(journal_path),
            'unchanged_v30_audit_function': True, 'full_frame_decode_claimed': False})
    command = [sys.executable, str(CPL / 'scripts/analyze_cpl983.py'),
        '--new-root', str(OUT / 'fresh917'), '--fresh-selection', str(CPL / 'selections/v191_cpl_fresh917.json'),
        '--full-selection', str(CPL / 'selections/full_val36_all_valid.json'),
        '--prior-selection', str(CPL / 'selections/v187_cpl_val36_balanced66.json'),
        '--prior-main-root', str(OUT / 'prior66'), '--prior-control-root', str(OUT / 'prior66'),
        '--preregistration', str(CPL / 'protocol/preregistration_v187_v189_v191_cpl.json'),
        '--skip-fresh-raw-rgbd', '--output', str(OUT / 'analysis_full983.json')]
    with (OUT / 'logs/analysis_after_video_recovery_r22.log').open('x') as log:
        subprocess.run(command, stdout=log, stderr=subprocess.STDOUT, check=True)
    result = json.loads((OUT / 'analysis_full983.json').read_text())
    if result['status'] != 'passed':
        raise RuntimeError('analysis integrity gate failed')
    write(OUT / 'finalization_after_video_recovery_r22.json', {
        'status': 'passed', 'completed_at': now(), 'episode_count_per_arm': 983,
        'source_records_unchanged': True, 'fresh_videos_sha256_rechecked': 1834,
        'prior_video_audit_count': 132, 'total_videos_audited': 1966,
        'r21_failure_record_preserved': str(OUT / 'status.json'),
        'failure_interpretation': 'r21 FFmpeg metadata reads failed; unchanged videos passed serial v30 audit. Specific native cause not proven.',
        'analysis_sha256': sha(OUT / 'analysis_full983.json'),
        'publication_complete': False})
    print('Full983 records/chains and 1966 video audits passed; publishing remains pending.', flush=True)

if __name__ == '__main__':
    main()
