"""PTS2 v1_1 build (2026-10-08, lead decision on open item 1): far-band sensor-consistency filter ON.
Generates NEW files from the (unchanged, sha-pinned) v1 files of this package:
  pts2_capture_worker_entry_v1_1.py  = v1 worker entry + P-FAR block (config package_config_v1_1.json)
  run_pts2_capture_v1_1.py           = v1 scheduler + far_filter in PTS2 / audit / env, config package_config_v1_1.json,
                                       worker v1_1, prereg v1_1
  pts2_capture_validate_v1_1.py      = v1 validator + far-filter checks / counts, config package_config_v1_1.json
Usage: build_pts2_v1_1.py PKG_DIR"""
import hashlib
import sys
from pathlib import Path

D = Path(sys.argv[1])
PINS = {"pts2_capture_worker_entry_v1.py": "01b006468e50c192e17888a7b23f5b2907570d06c60b055d7338edefea133e9f",
        "run_pts2_capture_v1.py": "a85a2995768dbc392725ce4ad66c705605a19f04971ff591f907437296a73ca2",
        "pts2_capture_validate_v1.py": "ab725d6411e00a9df1a9"}
for k, v in PINS.items():
    assert hashlib.sha256((D / k).read_bytes()).hexdigest().startswith(v), k


def rep(t, old, new, count=1):
    assert t.count(old) == count, (t.count(old), old[:90])
    return t.replace(old, new)


def write(name, text):
    assert "\r" not in text
    compile(text, name, "exec")
    (D / name).write_text(text, encoding="utf-8", newline="\n")
    print(name, hashlib.sha256(text.encode()).hexdigest())


RULE = "abs0.10_rel0.05"

# ------------------------------------------------------------------------------------------------------------- worker
w = (D / "pts2_capture_worker_entry_v1.py").read_text(encoding="utf-8")
w = rep(w, '"""PTS2 train capture worker (2026-10-08, scope build-pts2;',
        '"""PTS2 train capture worker v1_1 (2026-10-08, lead decision: far-band sensor-consistency filter ON) = VERBATIM\n'
        'pts2_capture_worker_entry_v1.py (sha 01b00646...) except: config package_config_v1_1.json, and the P-FAR block after the\n'
        'PTS2 v1 block (applied to the text AFTER all v1 patches; every anchor asserted unique):\n'
        '  (P-FAR) far band = pixels of the merge window outside the deployed calibration window (sensor depth d in [5.0, 10.0) m,\n'
        '          i.e. _nav3r_merge_valid & ~finite).  With NAV3R_PTS2_FAR_FILTER=abs0.10_rel0.05 a far pixel is merged only if\n'
        '          |calibrated depth - d| <= max(0.10 m, 0.05 * d) (calibrated = predicted * depth_scale + depth_offset, exactly the\n'
        '          depth the merged ray gets).  Near pixels (< 5 m) and every gate / accept / reject decision are untouched.\n'
        '          NAV3R_PTS2_FAR_FILTER unset / off = v1 behaviour.  Per accepted update pts2_merge_band (computed on the FILTERED\n'
        '          mask, i.e. what is merged) gets far_filter = {rule, n_far_candidates, n_far_consistent, n_far_kept, n_far_dropped};\n'
        '          the bare audit row pts2 dict gets far_filter.\n'
        '--- v1 docstring ---\n'
        'PTS2 train capture worker (2026-10-08, scope build-pts2;')
w = rep(w, 'CFG = json.loads((P / "package_config.json").read_text())\n', 'CFG = json.loads((P / "package_config_v1_1.json").read_text())\n')
P_FAR = r'''
# ---------------------------------------------------------------------------------------------------------------------
# P-FAR block (v1_1, 2026-10-08, lead decision).  Applied AFTER the PTS2 v1 block above.
# ---------------------------------------------------------------------------------------------------------------------
assert SPEC["pts2"].get("far_filter") == "%(rule)s" and os.environ.get("NAV3R_PTS2_FAR_FILTER") == SPEC["pts2"]["far_filter"], (SPEC["pts2"], os.environ.get("NAV3R_PTS2_FAR_FILTER"))
replace_once("import pts2_support as _nav3r_pts2\n", """import pts2_support as _nav3r_pts2
NAV3R_PTS2_FAR_FILTER = os.environ.get("NAV3R_PTS2_FAR_FILTER", "off")
assert NAV3R_PTS2_FAR_FILTER in ("off", "%(rule)s"), NAV3R_PTS2_FAR_FILTER
""")
replace_once("""        _nav3r_band = _nav3r_pts2.band_stats(predicted_depth, depth, confidence, _nav3r_merge_valid, finite,
                                             depth_scale, depth_offset, NAV3R_PTS2_MERGE_MAX_DEPTH_M)
""", """        # PTS2 v1_1 (P-FAR): far-band sensor-consistency filter (near pixels and all gates untouched)
        _nav3r_far_cand = _nav3r_merge_valid & ~finite
        _nav3r_far_err = np.abs(predicted_depth * depth_scale + depth_offset - depth)
        _nav3r_far_ok = _nav3r_far_cand & (_nav3r_far_err <= np.maximum(0.10, 0.05 * depth))
        if NAV3R_PTS2_FAR_FILTER == "%(rule)s":
            _nav3r_merge_valid = _nav3r_merge_valid & (finite | _nav3r_far_ok)
        _nav3r_far_filter = dict(rule=NAV3R_PTS2_FAR_FILTER, n_far_candidates=int(_nav3r_far_cand.sum()), n_far_consistent=int(_nav3r_far_ok.sum()),
                                 n_far_kept=int((_nav3r_merge_valid & ~finite).sum()))
        _nav3r_far_filter["n_far_dropped"] = _nav3r_far_filter["n_far_candidates"] - _nav3r_far_filter["n_far_kept"]
        _nav3r_band = _nav3r_pts2.band_stats(predicted_depth, depth, confidence, _nav3r_merge_valid, finite,
                                             depth_scale, depth_offset, NAV3R_PTS2_MERGE_MAX_DEPTH_M)
        _nav3r_band["far_filter"] = _nav3r_far_filter
""")
replace_once("""            pts2=dict(merge_max_depth_m=NAV3R_PTS2_MERGE_MAX_DEPTH_M, tx_sidecar=True, inflow_scan_index=True))
""", """            pts2=dict(merge_max_depth_m=NAV3R_PTS2_MERGE_MAX_DEPTH_M, tx_sidecar=True, inflow_scan_index=True, far_filter=NAV3R_PTS2_FAR_FILTER))
""")
for _needle in ('_nav3r_far_filter["n_far_dropped"]', "NAV3R_PTS2_FAR_FILTER = os.environ", "far_filter=NAV3R_PTS2_FAR_FILTER"):
    assert text.count(_needle) == 1, _needle

''' % dict(rule=RULE)
DRY = 'if os.environ.get("NAV3R_PTS2_WORKER_DRYRUN"):\n'
w = rep(w, DRY, P_FAR + DRY)
write("pts2_capture_worker_entry_v1_1.py", w)

# ------------------------------------------------------------------------------------------------------------- scheduler
s = (D / "run_pts2_capture_v1.py").read_text(encoding="utf-8")
s = rep(s, '"""PTS2 train capture scheduler (2026-10-08, scope build-pts2;',
        '"""PTS2 train capture scheduler v1_1 (far-band sensor-consistency filter ON; config package_config_v1_1.json, worker\n'
        'pts2_capture_worker_entry_v1_1.py, prereg PREREG_PTS2_CAPTURE_V1_1_ZH.md, env NAV3R_PTS2_FAR_FILTER) = run_pts2_capture_v1.py\n'
        '(sha a85a2995...) otherwise.  --- v1 docstring ---\nPTS2 train capture scheduler (2026-10-08, scope build-pts2;')
s = rep(s, "PTS2 = {'schedule': 'every_observation', 'merge_max_depth_m': 10.0}\n",
        "PTS2 = {'schedule': 'every_observation', 'merge_max_depth_m': 10.0, 'far_filter': '%s'}\n" % RULE)
s = rep(s, "PTS2_AUDIT = {'merge_max_depth_m': 10.0, 'tx_sidecar': True, 'inflow_scan_index': True}\n",
        "PTS2_AUDIT = {'merge_max_depth_m': 10.0, 'tx_sidecar': True, 'inflow_scan_index': True, 'far_filter': '%s'}\n" % RULE)
s = rep(s, "PKG_FILES = ('pts2_runner_entry_v1.py', 'pts2_capture_worker_entry_v1.py', 'pts2_support.py', 'writeoff_control.py', 'selection_train600.json', 'expected_fp_train600.json', 'PREREG_PTS2_CAPTURE_ZH.md')\n",
        "PKG_FILES = ('pts2_runner_entry_v1.py', 'pts2_capture_worker_entry_v1_1.py', 'pts2_support.py', 'writeoff_control.py', 'selection_train600.json', 'expected_fp_train600.json', 'PREREG_PTS2_CAPTURE_V1_1_ZH.md')\n")
s = rep(s, "    return json.loads((P / 'package_config.json').read_text())\n", "    return json.loads((P / 'package_config_v1_1.json').read_text())\n")
s = rep(s, "    save(P / 'package_config.json', j); ", "    save(P / 'package_config_v1_1.json', j); ")
s = rep(s, "    j = dict(schema='nav3r-pts2-train-capture-package-config/v1', ", "    j = dict(schema='nav3r-pts2-train-capture-package-config/v1_1', ")
s = rep(s, "                             memory='LRU 131072 @ 0.03 m, write-disabled (unchanged); M5 re-selected downstream', ",
        "                             far_filter='far pixels (sensor depth 5..10 m) merged only if |calibrated - sensor| <= max(0.10 m, 5% d)',\n"
        "                             memory='LRU 131072 @ 0.03 m, write-disabled (unchanged); M5 re-selected downstream', ")
s = rep(s, "NAV3R_PTS2_MERGE_MAX_DEPTH_M=str(float(c['pts2']['merge_max_depth_m'])),\n",
        "NAV3R_PTS2_MERGE_MAX_DEPTH_M=str(float(c['pts2']['merge_max_depth_m'])), NAV3R_PTS2_FAR_FILTER=c['pts2']['far_filter'],\n")
# audit only the run dirs launched by THIS scheduler version (the v1 smoke dirs in runs/ carry v1 audit rows without
# far_filter and would stop a v1_1 production schedule; found by the v1_1 smoke 2026-10-08)
s = rep(s, """        st = f.stat().st_size; ent = _AUDIT_CACHE.get(f)
        if ent is not None and ent[0] == st:
            n += ent[1]; continue
        k = _audit_file(f, c, exp); _AUDIT_CACHE[f] = (st, k); n += k
""", """        if not _launched_by_me(f.parent):
            continue
        st = f.stat().st_size; ent = _AUDIT_CACHE.get(f)
        if ent is not None and ent[0] == st:
            n += ent[1]; continue
        k = _audit_file(f, c, exp); _AUDIT_CACHE[f] = (st, k); n += k
""")
s = rep(s, "def audit_ok():\n", """_LAUNCHER = {}


def _launched_by_me(run_dir):
    \"\"\"v1_1: True iff the run dir's launch.json names this scheduler file (v1 smoke dirs are skipped).\"\"\"
    if run_dir not in _LAUNCHER:
        try:
            _LAUNCHER[run_dir] = json.loads((run_dir / 'launch.json').read_text()).get('scheduler') == Path(__file__).name
        except Exception:
            return False  # launch.json not written yet: re-checked on the next pass
    return _LAUNCHER[run_dir]


def audit_ok():
""")
assert "'package_config.json'" not in s.replace("publication/bare_e5x_panel66_20260919_r1/package_config.json", "")
write("run_pts2_capture_v1_1.py", s)

# ------------------------------------------------------------------------------------------------------------- validator
v = (D / "pts2_capture_validate_v1.py").read_text(encoding="utf-8")
v = rep(v, '"""PTS2 capture validity checks (read-only; PREREG_PTS2_CAPTURE_ZH.md).',
        '"""PTS2 capture validity checks v1_1 (read-only; PREREG_PTS2_CAPTURE_V1_1_ZH.md) = pts2_capture_validate_v1.py + far-filter\n'
        'checks (every accepted update: band far_filter.rule == config rule, kept + dropped == candidates, kept == band far n, and\n'
        'kept == consistent when the filter is on) and pooled kept / dropped counts; config package_config_v1_1.json.\n--- v1 ---\n'
        'PTS2 capture validity checks (read-only; PREREG_PTS2_CAPTURE_ZH.md).')
v = rep(v, "CFG = json.loads((P / 'package_config.json').read_text())\n", "CFG = json.loads((P / 'package_config_v1_1.json').read_text())\n")
v = rep(v, "            out['band']['near_n'] += b['near']['n']; out['band']['far_n'] += b['far']['n']\n",
        "            ff = b.get('far_filter') or {}\n"
        "            if ff.get('rule') != PTS2.get('far_filter', 'off') or ff['n_far_kept'] + ff['n_far_dropped'] != ff['n_far_candidates'] or ff['n_far_kept'] != b['far']['n'] \\\n"
        "                    or (ff['rule'] != 'off' and ff['n_far_kept'] != ff['n_far_consistent']):\n"
        "                e.append(f'step {a[\"step\"]}: far filter {ff}'); break\n"
        "            for k_ in ('n_far_candidates', 'n_far_consistent', 'n_far_kept', 'n_far_dropped'):\n"
        "                out['far_filter'][k_] += ff[k_]\n"
        "            out['far_filter']['updates'] += 1\n"
        "            out['band']['near_n'] += b['near']['n']; out['band']['far_n'] += b['far']['n']\n")
v = rep(v, "               band_acc=collections.defaultdict(collections.Counter))\n",
        "               band_acc=collections.defaultdict(collections.Counter), far_filter=collections.Counter())\n")
v = rep(v, "    out['spin'] = dict(out['spin']); out['tx'] = dict(out['tx'])\n",
        "    out['spin'] = dict(out['spin']); out['tx'] = dict(out['tx'])\n"
        "    out['far_filter'] = dict(out['far_filter'], rule=PTS2.get('far_filter', 'off'),\n"
        "                             kept_fraction=out['far_filter']['n_far_kept'] / max(1, out['far_filter']['n_far_candidates']))\n")
write("pts2_capture_validate_v1_1.py", v)
