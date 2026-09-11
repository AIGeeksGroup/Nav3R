"""Restore an independently SHA-verified asset tree on the research machine.

Requires huggingface_hub and an authorized account (both repositories are private
at release time). Existing destinations are never silently overwritten.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import shutil
import tarfile
from huggingface_hub import hf_hub_download

REPO='AIGeeksGroup/Nav3R'
PREFIX='experiments/nav3r_v030_supplement_cpl_20260911'

def digest(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for b in iter(lambda:f.read(8<<20),b''):h.update(b)
    return h.hexdigest()

def safe(root,rel):
    p=PurePosixPath(rel)
    if p.is_absolute() or '..' in p.parts:raise ValueError('Unsafe asset path '+rel)
    dst=root/Path(*p.parts)
    if not dst.resolve().is_relative_to(root.resolve()):raise ValueError('Path escapes destination '+rel)
    return dst

def main():
    p=argparse.ArgumentParser();p.add_argument('--revision',required=True,help='Pin the supplementary Hub commit, not moving main')
    p.add_argument('--asset-root',required=True,type=Path);p.add_argument('--group',action='append',help='Repeat for groups; omit for all assets')
    p.add_argument('--include-videos',action='store_true',help='Without this flag, omit videos and qualitative replay frames from materialized tree')
    a=p.parse_args();a.asset_root.mkdir(parents=True,exist_ok=True)
    manifest=Path(hf_hub_download(REPO,PREFIX+'/asset_manifest.json',revision=a.revision))
    m=json.loads(manifest.read_text());allfiles={f['path']:f for f in m['files']};archives={x['path']:x for x in m['archives']}
    groups=set(a.group or m['groups'])
    if groups-set(m['groups']):raise ValueError('Unknown group '+str(groups-set(m['groups'])))
    selected=[f for f in m['files'] if f['group'] in groups and (a.include_videos or Path(f['path']).suffix!='.mp4')]
    downloads={};complete={}
    def restore(f):
        name=f['path'];dst=safe(a.asset_root,name)
        if name in complete:return complete[name]
        if dst.exists():
            if dst.stat().st_size!=f['bytes'] or digest(dst)!=f['sha256']:raise RuntimeError('Conflicting destination '+str(dst))
        else:
            dst.parent.mkdir(parents=True,exist_ok=True)
            if 'same_content_as' in f:
                source=restore(allfiles[f['same_content_as']])
                try:os.link(source,dst)
                except OSError:shutil.copyfile(source,dst)
            elif 'existing_hub_path' in f:
                src=Path(hf_hub_download(REPO,f['existing_hub_path'],revision=m['existing_hub_revision']))
                if digest(src)!=f['sha256']:raise RuntimeError('Existing Hub source SHA mismatch')
                shutil.copyfile(src,dst)
            else:
                archive=f['archive']
                if archive not in downloads:
                    src=Path(hf_hub_download(REPO,PREFIX+'/'+archive,revision=a.revision))
                    if digest(src)!=archives[archive]['sha256']:raise RuntimeError('Archive SHA mismatch '+archive)
                    downloads[archive]=tarfile.open(src,'r:*')
                tf=downloads[archive];member=tf.getmember(f['member'])
                if not member.isfile() or member.size!=f['bytes']:raise RuntimeError('Invalid archive member '+name)
                with tf.extractfile(member) as src,dst.open('xb') as out:shutil.copyfileobj(src,out,8<<20)
            if dst.stat().st_size!=f['bytes'] or digest(dst)!=f['sha256']:raise RuntimeError('Restored SHA mismatch '+name)
        complete[name]=dst;return dst
    for i,f in enumerate(selected):
        restore(f)
        if i%100==0:print('Verified',i+1,'/',len(selected),flush=True)
    for tf in downloads.values():tf.close()
    receipt={'status':'passed','revision':a.revision,'groups':sorted(groups),'verified_files':len(complete),'manifest_sha256':digest(manifest)}
    (a.asset_root/'materialization_receipt.json').write_text(json.dumps(receipt,indent=2)+'\n')
    print(json.dumps(receipt,indent=2))

if __name__=='__main__':main()
