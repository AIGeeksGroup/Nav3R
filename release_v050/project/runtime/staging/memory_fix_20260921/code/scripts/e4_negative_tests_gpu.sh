#!/usr/bin/env bash
# GPU-5 negative test of the fixed E4 evaluator: a bare cache whose stored baseline is NOT the bare
# frozen MTU3D output must abort the evaluation (fresh-baseline contract), plus aggregate refusals.
set -u
root=/mnt/einsia/aws01-nvme/einsia-shared/homes/gaomingju/workspace/physbench_nav3r_objectnav_20260814
R="$root/runtime"; S="$R/staging/bare_frame_20260918/code"
PY="$R/physbench_envs/envs/physbench-objectnav-mtu3d/bin/python"
OUT="${E4_OUT:-$R/ptv3/bare_e4_offline_gate_smoke_r3_20260918}"; NEG="$OUT/negative_tests_gpu"
FIX="$R/objectnav_hm3d_v2/bare_e4_negative_fixture_20260918"
mkdir -p "$NEG"
export PYTHONPATH="$S:$S/third_party/MTU3D" MTU3D_QUERY_ONLY=1 MTU3D_OFFLINE_CHECKPOINT_INIT=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export TOKENIZERS_PARALLELISM=false CUBLAS_WORKSPACE_CONFIG=:4096:8 OMP_NUM_THREADS=8
CAP="$R/objectnav_hm3d_v2/bare_onpolicy_capture_smoke_r1_20260918"
LABEL="$CAP/teacher_labels_complete2.jsonl"
OLD_SRC="$R/ptv3/objectnav_v182_layer34_source_formal_r2_seed123_20260823/best_source_v182.pt"
OLD_GATE="$R/ptv3/objectnav_v182_layer34_gate_formal_r2_seed123_20260823/best_adapter_v182.pt"

echo "== build fixture: copy of the 13 smoke caches with ONE baseline_ground_logits element perturbed by +1e-3 (row #3)"
CUDA_VISIBLE_DEVICES= "$PY" - "$LABEL" "$FIX" <<'PY'
import hashlib, json, pathlib, shutil, sys, torch
label, fix = pathlib.Path(sys.argv[1]), pathlib.Path(sys.argv[2])
caches = fix / "decision_caches"
if (fix / "teacher_labels_fixture.jsonl").exists():
    print("fixture exists; reusing", fix); raise SystemExit(0)
caches.mkdir(parents=True, exist_ok=True)
rows = [json.loads(l) for l in label.read_text(encoding="utf-8").splitlines() if l.strip()]
rows.sort(key=lambda r: (r["scene_id"], r["episode_identity_sha256"], int(r["decision_index"])))
perturbed = None
for i, row in enumerate(rows):
    src = pathlib.Path(row["training_cache_path"]); dst = caches / src.name
    if i == 2:
        payload = torch.load(src, map_location="cpu", weights_only=False)
        g = payload["baseline_ground_logits"]
        idx = torch.isfinite(g).nonzero()[0]
        before = float(g[tuple(idx)]); g[tuple(idx)] = g[tuple(idx)] + 1e-3
        payload["baseline_ground_logits"] = g
        torch.save(payload, dst)
        perturbed = {"row": f"{row['episode_identity_sha256']}:{row['decision_index']}", "cache": str(dst), "index": idx.tolist(), "before": before, "after": float(g[tuple(idx)])}
    else:
        shutil.copyfile(src, dst)
    row["training_cache_path"] = str(dst)
    row["training_cache_sha256"] = hashlib.sha256(dst.read_bytes()).hexdigest()
with (fix / "teacher_labels_fixture.jsonl").open("x", encoding="utf-8") as s:
    for row in rows: s.write(json.dumps(row) + "\n")
(fix / "README.md").write_text("Negative-test fixture for scripts/evaluate_v182b_offline_gate.py (2026-09-18): copies of the E2 bare smoke caches; "
    "exactly one baseline_ground_logits element of one cache is perturbed by +1e-3 so the cached baseline is NOT the bare frozen MTU3D output. "
    "The evaluator must abort on that row. Never use for training.\n" + json.dumps(perturbed, indent=2) + "\n", encoding="utf-8")
print(json.dumps(perturbed, indent=2))
PY

echo "== N1 evaluator on the fixture (smoke role, GPU 5) -> must abort on the perturbed row with the fresh-baseline error"
CUDA_VISIBLE_DEVICES=5 "$PY" "$S/scripts/evaluate_v182b_offline_gate.py" \
  --project-root "$S" --mtu3d-root "$S/third_party/MTU3D" \
  --stage2-checkpoint "$R/mtu3d/checkpoints/stage2-fine-tune-ovon/pytorch_model.bin" --stage2-checkpoint-profile ovon \
  --sonata-checkpoint "$R/ptv3/checkpoints/sonata.pth" --source-checkpoint "$OLD_SRC" --gate-checkpoint "$OLD_GATE" \
  --label "$FIX/teacher_labels_fixture.jsonl" --cache-root "$FIX/decision_caches" --scenes 741Fdj7NLF9,fRZhp6vWGw7 \
  --minimum-decision-index 4 --bootstrap-replicates 1000 --seed 20260918 --verify-cache-sha256 --device cuda:0 \
  --allow-v132-frame-checkpoint-for-pipeline-smoke --output "$NEG/n1_fixture.json" >"$NEG/n1.log" 2>&1; rc=$?
echo "   rc=$rc (expect 1); outputs written: $(ls "$NEG"/n1_fixture* 2>/dev/null | wc -l) (expect 0)"
grep -E "RuntimeError" "$NEG/n1.log" | tail -1 | cut -c1-600

echo "== N2 same fixture with --skip-fresh-baseline-check (smoke role) -> runs, but the fresh-baseline threshold FAILS and is marked skipped"
CUDA_VISIBLE_DEVICES=5 "$PY" "$S/scripts/evaluate_v182b_offline_gate.py" \
  --project-root "$S" --mtu3d-root "$S/third_party/MTU3D" \
  --stage2-checkpoint "$R/mtu3d/checkpoints/stage2-fine-tune-ovon/pytorch_model.bin" --stage2-checkpoint-profile ovon \
  --sonata-checkpoint "$R/ptv3/checkpoints/sonata.pth" --source-checkpoint "$OLD_SRC" --gate-checkpoint "$OLD_GATE" \
  --label "$FIX/teacher_labels_fixture.jsonl" --cache-root "$FIX/decision_caches" --scenes 741Fdj7NLF9,fRZhp6vWGw7 \
  --minimum-decision-index 4 --bootstrap-replicates 1000 --seed 20260918 --device cuda:0 --skip-fresh-baseline-check \
  --allow-v132-frame-checkpoint-for-pipeline-smoke --output "$NEG/n2_fixture_skipped.json" >"$NEG/n2.log" 2>&1; rc=$?
echo "   rc=$rc (expect 0)"
"$PY" - "$NEG/n2_fixture_skipped.json" <<'PY'
import json, sys; d = json.load(open(sys.argv[1]))
print("   role", d["role"], "fresh check:", d["timing"]["fresh_baseline_check"], "| verdict fresh:", d["verdict"]["fresh_bare_baseline_reproduces_cache_every_row"], "| all_decidable_passed", d["verdict"]["all_decidable_passed"])
print("   ptv3_zero_exact_baseline_rate", d["subsets"]["all"]["checks"]["ptv3_zero_exact_baseline_rate"], "(perturbed cache: PTv3-zero vs the (perturbed) cached baseline is no longer bitwise on that row -> expected < 1)")
PY

echo "== A1 aggregate: smoke output without --allow-smoke-outputs -> refused"
"$PY" "$S/scripts/evaluate_v182b_offline_gate.py" --aggregate-seed-outputs "$OUT/e4_smoke_seed123.json" --output "$NEG/a1.json" >"$NEG/a1.log" 2>&1; echo "   rc=$? (expect 1): $(grep RuntimeError "$NEG/a1.log" | cut -c1-200)"
echo "== A2 aggregate: same output twice -> refused"
"$PY" "$S/scripts/evaluate_v182b_offline_gate.py" --aggregate-seed-outputs "$OUT/e4_smoke_seed123.json" "$OUT/e4_smoke_seed123.json" --allow-smoke-outputs --output "$NEG/a2.json" >"$NEG/a2.log" 2>&1; echo "   rc=$? (expect 1): $(grep RuntimeError "$NEG/a2.log" | cut -c1-300)"
echo "== A3 aggregate: smoke + r3 preregistration (pins seed123) -> accepted, role pipeline_smoke_only"
"$PY" "$S/scripts/evaluate_v182b_offline_gate.py" --aggregate-seed-outputs "$OUT/e4_smoke_seed123.json" --allow-smoke-outputs --preregistration "$OUT/preregistration_smoke.json" --output "$NEG/a3_seed_aggregate.json" >"$NEG/a3.log" 2>&1; echo "   rc=$? (expect 0): $(tr -d '\n' < "$NEG/a3.log" | cut -c1-200)"
echo "== A4 aggregate: smoke + a preregistration pinning a DIFFERENT seed set -> refused"
"$PY" "$S/scripts/evaluate_v182b_offline_gate.py" --aggregate-seed-outputs "$OUT/e4_smoke_seed123.json" --allow-smoke-outputs --preregistration "$OUT/negative_tests/t8_prereg.json" --output "$NEG/a4.json" >"$NEG/a4.log" 2>&1; echo "   rc=$? (expect 1): $(grep RuntimeError "$NEG/a4.log" | cut -c1-300)"
echo "== A5 aggregate: refuse to overwrite an existing aggregate output"
"$PY" "$S/scripts/evaluate_v182b_offline_gate.py" --aggregate-seed-outputs "$OUT/e4_smoke_seed123.json" --allow-smoke-outputs --preregistration "$OUT/preregistration_smoke.json" --output "$NEG/a3_seed_aggregate.json" >"$NEG/a5.log" 2>&1; echo "   rc=$? (expect 1): $(grep FileExistsError "$NEG/a5.log" | cut -c1-200)"
echo "== O1 evaluator refuses to overwrite existing --output/--markdown/--records (dry-run skips the check; real run refuses before loading the model)"
CUDA_VISIBLE_DEVICES= "$PY" "$S/scripts/evaluate_v182b_offline_gate.py" --project-root "$S" --label "$LABEL" --cache-root "$CAP/decision_caches" --scenes "$OUT/smoke_scenes.json" --stage2-checkpoint /dev/null --sonata-checkpoint /dev/null --source-checkpoint "$OLD_SRC" --gate-checkpoint "$OLD_GATE" --output "$NEG/o1.json" --markdown "$OUT/e4_smoke_seed123.md" --allow-v132-frame-checkpoint-for-pipeline-smoke >"$NEG/o1.log" 2>&1; echo "   rc=$? (expect 1): $(grep FileExistsError "$NEG/o1.log" | cut -c1-200)"
echo "== L1 launcher refuses default seed123 checkpoints without E4_SMOKE_ALLOW_V132_FRAME=1"
E4_OUT="$OUT" bash "$S/scripts/launch_e4_offline_gate_smoke_h100.sh" >"$NEG/l1.log" 2>&1; echo "   rc=$? (expect 2): $(cat "$NEG/l1.log" | cut -c1-200)"
echo "== L2 launcher refuses to clobber an existing run in the same E4_OUT"
E4_SMOKE_ALLOW_V132_FRAME=1 E4_OUT="$OUT" bash "$S/scripts/launch_e4_offline_gate_smoke_h100.sh" >"$NEG/l2.log" 2>&1; echo "   rc=$? (expect 2): $(cat "$NEG/l2.log" | cut -c1-200)"
