#!/bin/bash
# read-only inventory 1. Writes only to AGENT dir.
W=/mnt/einsia/aws01-nvme/einsia-shared/homes/gaomingju/workspace/physbench_nav3r_objectnav_20260814
R=$W/runtime
A=$R/publication/release_prep_20261105_r1/wipe_audit/agent
mkdir -p $A
exec > $A/inv1.out 2>&1
echo "== workspace root"; ls -la $W
echo "== runtime root"; ls -la $R
echo "== du top-level runtime (excluding publication)"
for d in $R/*; do
  [ -L "$d" ] && { echo "LINK $d -> $(readlink -f $d)"; continue; }
  case "$d" in */publication) ;; *) du -sh --apparent-size "$d" 2>/dev/null;; esac
done
echo "== workspace siblings du"
for d in $W/*; do [ "$d" = "$R" ] && continue; [ -L "$d" ] && { echo "LINK $d -> $(readlink -f $d)"; continue; }; du -sh --apparent-size "$d" 2>/dev/null; done
