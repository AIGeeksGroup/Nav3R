"""Instrumentation only: call the SHA-pinned original replay, retain exact boxes.

No modifications to source files, scores, weights, clustering or memory rules.
Original replay uses persist=1 for proposal export; deployment's theta=.6,
persist=2, radius=1 and index>=4 must be applied by the separate evaluator.
"""
import hashlib
import importlib.util
import json
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent/'bare_redo_und_readout_20261007_r1'
SOURCE = ROOT/'r4_proposal_replay_v1_1.py'
PIN = '8b0d41fa23c08bd5719e758a0d495d713c58cc5197e6582c3d089a4586c0fe79'


def main():
    assert hashlib.sha256(SOURCE.read_bytes()).hexdigest() == PIN, 'original replay changed'
    gate = json.loads((HERE/'smoke_r5/smoke_status.json').read_text())
    assert gate['stage'] == 'input_smoke_passed_ready_replay'
    assert gate['weight_pins_passed'] and gate['gt_full_boxes_passed']
    assert os.environ.get('CUDA_VISIBLE_DEVICES') == '5', 'respect original reserved GPU guard'
    sys.dont_write_bytecode = True
    sys.path.insert(0, str(ROOT))
    spec = importlib.util.spec_from_file_location('original_r4_boxes', SOURCE)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    original_init = mod.Runtime.__init__
    original_slot = mod.slot_proposals

    def audited_init(self, *args, **kwargs):
        original_init(self, *args, **kwargs)
        propose = self.proposer.propose

        def capture(*p_args, **p_kwargs):
            result = propose(*p_args, **p_kwargs)
            self._exact_box_audit = result[1]
            return result

        self.proposer.propose = capture

    def audited_slot(rt, encd, prob, pose, goal, z, gt):
        row = original_slot(rt, encd, prob, pose, goal, z, gt)
        exact = rt._exact_box_audit['proposals']
        assert len(exact) == len(row['proposals'])
        for exported, deployed in zip(row['proposals'], exact):
            assert exported['n'] == deployed['n'] and exported['q'] == float(deployed['q'])
            assert exported['center'] == [round(float(x), 4) for x in deployed['center_habitat']]
            exported['center_exact'] = [float(x) for x in deployed['center_habitat']]
            exported['size_habitat'] = [float(x) for x in deployed['size_habitat']]
            assert all(x >= .2-1e-7 for x in exported['size_habitat'])
        # Native input, retained verbatim; evaluator will reorder x,z,y into world x,y,z.
        row['native_query_locs_mtu3d'] = z['query_locs_mtu3d'].tolist()
        row['native_real_obj_mask'] = z['real_obj_mask'].tolist()
        row['native_ground_logits'] = z['baseline_ground_logits'].tolist()
        row['native_decision_logits'] = z['baseline_decision_logits'].tolist()
        row['exact_box_instrumentation_sha256'] = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
        return row

    mod.Runtime.__init__ = audited_init
    mod.slot_proposals = audited_slot
    mod.main()


if __name__ == '__main__':
    main()
