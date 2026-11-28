"""build-m5 TEST ONLY (v2_2): synthetic stage-C files so the RISK-4 code path can be tested before
bare_redo_confirm_select_20261007_r1/{confirm_select.json, bare_outcomes_C.json} exist.  NEVER used for selection.
  tests/v2_2/stub_confirm_select_C0.json + stub_bare_outcomes_C0.json : rule C0; outcome = capture record (complete records),
      SYNTHETIC placeholders for train600 identities without a complete record yet (marked)
  tests/v2_2/stub_confirm_select_R2.json + stub_bare_outcomes_R2.json : rule radius(2.0); as C0 except TA episode 0a6ed8ab
      (C0 failure, 7 decisions) STOPs successfully at the step of its decision 4 (cf_step) -> decisions 5, 6 cut
  tests/v2_2/stub_bare_outcomes_C0_missing1.json : C0 with one train600 identity removed (must be refused)
  tests/v2_2/stub_bare_outcomes_C0_inconsistent.json : C0 rule but the R2 episode outcomes (must be refused)
  components_OLD_PLACEHOLDER_v2_2.json : components_OLD_PLACEHOLDER.json + confirm_rule / bare_outcomes -> the C0 stubs
Usage: make_outcome_stubs_v2_2.py"""
import copy, json, sys
from pathlib import Path
sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import m5_common_v2 as M  # noqa: E402

T = M.PKG / 'tests/v2_2'; T.mkdir(parents=True, exist_ok=False)
base = json.load(open(M.PKG / 'components_OLD_PLACEHOLDER.json'))
sel = [e['identity_sha256'] for e in json.load(open(base['capture']['selection_file']))['episodes']]
recs = M.load_complete_records(base['capture']['run_glob'])
eps = {}
for i in sel:
    if i in recs:
        r = recs[i][0]; d = float(r['final_dtg_m']); s = bool(r['stop_called'])
        eps[i] = dict(stop=s, dtg=d, path=float(r['path_length_m']), cf_step=None, success_010m=float(r['success_010m']), stop025=float(s and d <= 0.25),
                      spl_010m=float(r.get('spl_010m') or 0.0), mtu3d025=float(d <= 0.25))
    else:
        eps[i] = dict(stop=False, dtg=99.0, path=0.0, cf_step=None, success_010m=0.0, stop025=0.0, spl_010m=0.0, mtu3d025=0.0, SYNTHETIC_PLACEHOLDER=True)


def write(tag, adopted, name, prm, episodes):
    cs = T / f'stub_confirm_select_{tag}.json'
    cs.write_text(json.dumps(dict(TEST_STUB=True, ok=True, choice=dict(adopted=adopted, best_variant='radius(2.0)'))))
    o = dict(schema='nav3r-redo-bare-outcomes-C/v1', TEST_STUB=True, confirm_rule=dict(name=name, prm=prm, adopted=adopted),
             confirm_select_sha256=M.sha256_file(cs), episodes=episodes)
    (T / f'stub_bare_outcomes_{tag}.json').write_text(json.dumps(o))
    return cs


cs0 = write('C0', 'C0', 'C0', None, eps)
e2 = copy.deepcopy(eps); tgt = [i for i in sel if i.startswith('0a6ed8ab')][0]; rec = recs[tgt][0]
e2[tgt].update(stop=True, dtg=0.05, cf_step=int(rec['decision_trace'][4]['step']), success_010m=1.0, stop025=1.0, mtu3d025=1.0)
write('R2', 'radius(2.0)', 'radius', 2.0, e2)
bad = dict(json.load(open(T / 'stub_bare_outcomes_C0.json')), episodes=e2); (T / 'stub_bare_outcomes_C0_inconsistent.json').write_text(json.dumps(bad))   # C0 rule, one outcome != record
miss = json.load(open(T / 'stub_bare_outcomes_C0.json')); miss['episodes'].pop(sel[0]); (T / 'stub_bare_outcomes_C0_missing1.json').write_text(json.dumps(miss))
c = dict(base); c['label'] = 'OLD_PLACEHOLDER_v2_2__CODE_TEST_ONLY (stage-C files = tests/v2_2 STUBS)'
c['confirm_rule'] = dict(adopted='C0', source=str(cs0), source_sha256=M.sha256_file(cs0))
c['bare_outcomes'] = dict(path=str(T / 'stub_bare_outcomes_C0.json'), path_sha256=M.sha256_file(T / 'stub_bare_outcomes_C0.json'))
out = M.PKG / 'components_OLD_PLACEHOLDER_v2_2.json'; assert not out.exists()
out.write_text(json.dumps(c, indent=1) + '\n')
print(json.dumps(dict(n_sel=len(sel), n_records=sum(i in recs for i in sel), r2_target=tgt[:12], r2_cf_step=e2[tgt]['cf_step'], components=str(out))))
