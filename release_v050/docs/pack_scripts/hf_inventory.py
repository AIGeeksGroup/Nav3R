"""Read-only inventory of the AIGeeksGroup Hugging Face repos that belong to Nav3R. Writes JSON next to itself; never prints a token."""
import json, os, sys, collections
from huggingface_hub import HfApi
out = sys.argv[1]
os.makedirs(out, exist_ok=True)
api = HfApi()
me = api.whoami()
acc = me.get('auth', {}).get('accessToken', {})
print('user', me.get('name'), '| token name', acc.get('displayName'), '| role', acc.get('role'))
fg = acc.get('fineGrained') or {}
print('fine-grained global', fg.get('global'), '| scoped', json.dumps(fg.get('scoped'), ensure_ascii=False)[:600])
for o in me.get('orgs', []):
    print('org', o.get('name'), 'role', o.get('roleInOrg'), 'plan', o.get('plan'), 'enterprise', o.get('isEnterprise'))
org = 'AIGeeksGroup'
seen = []
for kind, fn in (('model', api.list_models), ('dataset', api.list_datasets), ('space', api.list_spaces)):
    items = list(fn(author=org, limit=500))
    priv = [x.id for x in items if getattr(x, 'private', False)]
    print(kind, 'visible', len(items), 'private', len(priv))
    print('  private ids', priv)
    for x in items:
        if 'nav3r' in x.id.lower() or 'nav-3r' in x.id.lower():
            seen.append((kind, x.id))
print('nav3r repos', seen)
res = {}
for kind, rid in seen:
    info = api.repo_info(rid, repo_type=kind, files_metadata=True)
    refs = api.list_repo_refs(rid, repo_type=kind)
    commits = api.list_repo_commits(rid, repo_type=kind)
    files = [dict(path=s.rfilename, size=s.size, blob=s.blob_id, lfs=(s.lfs.sha256 if s.lfs else None)) for s in info.siblings]
    tot = sum(f['size'] or 0 for f in files)
    top = collections.Counter(); cnt = collections.Counter()
    for f in files:
        k = '/'.join(f['path'].split('/')[:2]); top[k] += f['size'] or 0; cnt[k] += 1
    print(f"\n=== {kind} {rid} private={info.private} gated={info.gated} sha={info.sha} files={len(files)} GB={tot/1e9:.2f} usedStorage={getattr(info,'used_storage',None) or getattr(info,'usedStorage',None)}")
    print('branches', [b.name for b in refs.branches], 'tags', [t.name for t in refs.tags], 'commits', len(commits))
    for k, v in top.most_common(40):
        print(f'  {v/1e9:9.3f} GB {cnt[k]:6d} {k}')
    res[f'{kind}:{rid}'] = dict(private=info.private, sha=info.sha, files=files,
        commits=[dict(id=c.commit_id, date=str(c.created_at), title=c.title, authors=c.authors) for c in commits])
    for f in files:
        if f['path'].endswith('data.tar.gz'):
            print('  DATA.TAR.GZ', f)
json.dump(res, open(os.path.join(out, 'hf_inventory.json'), 'w'), indent=0, default=str)
print('saved')
