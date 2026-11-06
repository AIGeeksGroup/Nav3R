"""Upload one local folder to a path in a repo as a single commit, then compare remote sizes and sha256 to the local files."""
import hashlib, json, os, sys, time
from concurrent.futures import ThreadPoolExecutor
from huggingface_hub import HfApi
repo, rtype, folder, path_in_repo, msg, receipt = sys.argv[1:7]
api = HfApi()
t0 = time.time()
c = api.upload_folder(repo_id=repo, repo_type=rtype, folder_path=folder, path_in_repo=path_in_repo, commit_message=msg)
print('commit', c.oid, 'seconds', round(time.time() - t0))
def sha(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(1 << 24), b''):
            h.update(b)
    return h.hexdigest()
local = {}
for d, _, fs in os.walk(folder):
    for f in fs:
        p = os.path.join(d, f)
        local[os.path.join(path_in_repo, os.path.relpath(p, folder)).replace(os.sep, '/')] = p
with ThreadPoolExecutor(8) as ex:
    hs = dict(zip(local, ex.map(sha, local.values())))
info = api.repo_info(repo, repo_type=rtype, revision=c.oid, files_metadata=True)
remote = {s.rfilename: s for s in info.siblings}
bad = []
for k, p in local.items():
    s = remote.get(k)
    if s is None or s.size != os.path.getsize(p) or (s.lfs and s.lfs.sha256 != hs[k]):
        bad.append(k)
json.dump(dict(repo=repo, type=rtype, commit=c.oid, files={k: dict(size=os.path.getsize(p), sha256=hs[k]) for k, p in local.items()}, mismatched=bad), open(receipt, 'w'), indent=0)
print('checked', len(local), 'mismatched', len(bad), bad[:5])
print('UPLOAD_OK' if not bad else 'UPLOAD_MISMATCH')
