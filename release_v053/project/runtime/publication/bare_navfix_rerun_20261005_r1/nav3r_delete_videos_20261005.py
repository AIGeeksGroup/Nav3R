"""User-approved 2026-10-05 ("全部删除"): delete the 39,626 automatic rollout mp4 files listed in
/tmp/nav3r_video_delete_candidates.tsv (all under .../physbench_nav3r_objectnav_20260814/runtime/, inside a directory named
videos/, curated video folders excluded).  Each path is re-checked before removal; directories are left in place."""
import os, json, time
W = "/mnt/einsia/aws01-nvme/einsia-shared/homes/gaomingju/workspace/physbench_nav3r_objectnav_20260814/runtime/"
KEEP = ("clean_video", "video_single", "video_clean", "icra", "attachment", "anonym", "paper_video", "supp")
freed = 0; n = 0; skipped = []
log = open("/tmp/nav3r_delete_videos_20261005.log", "w")
for l in open("/tmp/nav3r_video_delete_candidates.tsv"):
    s, p = l.rstrip("\n").split("\t", 1)
    rel = p[len(W):] if p.startswith(W) else None
    ok = rel is not None and "/videos/" in "/" + rel and rel.lower().endswith(".mp4") and not any(k in rel.lower() for k in KEEP) and os.path.isfile(p) and not os.path.islink(p)
    if not ok:
        skipped.append(p); continue
    sz = os.path.getsize(p); os.remove(p); freed += sz; n += 1
    log.write(p + "\n")
log.close()
json.dump(dict(deleted=n, freed_gb=round(freed / 1e9, 2), skipped=len(skipped), skipped_examples=skipped[:20], t=time.time()), open("/tmp/nav3r_delete_videos_20261005.json", "w"), indent=1)
