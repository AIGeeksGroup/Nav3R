#!/bin/bash
# Restore the Nav3R v050 archive from Hugging Face into a new, empty directory, then check every file against the sha256 manifests.
# Usage: restore_from_hf.sh DEST
# Needs: hf (huggingface_hub CLI), zstd, tar, and read access to both private repos below.
# Each tier is deleted after extraction, so peak disk use is the restored tree plus one tier.
set -eu
DEST=$1
ORG_REPO=AIGeeksGroup/Nav3R;     ORG_REV=8ecd1feb7188869a8c2beb499aaaf5c595dbc344
ARCHIVE_REPO=ZplusM/Nav3R-archive; ARCHIVE_REV=6904ceccba61cffaaa5d2ec1c11cbfaf245b7028
HF=${HF:-hf}
if [ -e "$DEST" ] && [ -n "$(ls -A "$DEST" 2>/dev/null)" ]; then echo "DEST must be new or empty: $DEST"; exit 2; fi
mkdir -p "$DEST"; DEST=$(cd "$DEST" && pwd); DL="$DEST/.hf_download"; mkdir -p "$DL"
fetch() { "$HF" download "$1" --repo-type dataset --revision "$2" --include "$3" --local-dir "$DL" >/dev/null; }
unpack() {  # archive [tar options]
  a=$1; shift
  zstd -dcq "$a" | tar -xf - -C "$DEST" "$@"
}
fetch "$ORG_REPO" "$ORG_REV" 'release_v050/manifests/*'
fetch "$ORG_REPO" "$ORG_REV" 'release_v050/tier1/*'
for a in "$DL"/release_v050/tier1/*.tar.zst; do [ "$(basename "$a")" = symlinks.tar.zst ] || unpack "$a"; done
fetch "$ARCHIVE_REPO" "$ARCHIVE_REV" 'release_v050/manifests_b/*'
for t in 1b 2 3; do
  fetch "$ARCHIVE_REPO" "$ARCHIVE_REV" "release_v050/tier$t/*"
  for a in "$DL/release_v050/tier$t"/*.tar.zst; do unpack "$a"; rm -f "$a"; done
done
fetch "$ARCHIVE_REPO" "$ARCHIVE_REV" 'release_v050/tier4/*'
for a in "$DL"/release_v050/tier4/physbench_envs_*.tar.zst; do unpack "$a"; rm -f "$a"; done
mkdir -p "$DEST/_home"
zstd -dcq "$DL/release_v050/tier4/home_miniconda_physbench-objectnav-main.tar.zst" | tar -xf - -C "$DEST/_home"
zstd -dcq "$DL/release_v050/tier4/conda_history_files.tar.zst" | tar -xf - -C "$DEST" --transform 's,^miniconda3,_home/miniconda3,'
fetch "$ARCHIVE_REPO" "$ARCHIVE_REV" 'release_v050/extra/*'
# every directory of the original project: some are empty but checked at startup
(cd "$DEST" && zstd -dcq "$DL/release_v050/extra/all_dirs.list0.zst" | xargs -0 -n 2000 mkdir -p)
unpack "$DL/release_v050/tier1/symlinks.tar.zst"
fail=0; n=0
cd "$DEST"
for m in "$DL"/release_v050/manifests/*.files.sha256.zst "$DL"/release_v050/manifests_b/*.files.sha256.zst; do
  n=$((n+1))
  zstd -dcq "$m" | sha256sum -c --quiet - || fail=$((fail+1))
done
echo "manifests checked: $n, failed: $fail"
[ "$fail" = 0 ] || exit 1
rm -rf "$DL"
echo RESTORE_OK
