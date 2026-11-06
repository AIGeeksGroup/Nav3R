"""Evaluation-only helpers. No labels are available to the model-side helper."""
import hashlib
import json
import os
from pathlib import Path
import time


def plain_tensor(value):
    import torch
    if torch.is_tensor(value):
        return value.detach().cpu().clone()
    if isinstance(value, dict):
        return {k: plain_tensor(v) for k, v in value.items()}
    if isinstance(value, (tuple, list)):
        return type(value)(plain_tensor(v) for v in value)
    return value


def logits(value):
    import torch
    flat = value.detach().cpu().float().reshape(-1)
    return [float(v) if torch.isfinite(v) else None for v in flat]


def pack_scores(output):
    return {k: logits(output[k]) for k in ('ground_logits', 'decision_logits')}


def save_pair(*, batch, local_memory, baseline, raw, deployed, identity, scene,
              decision_index, fusion_active):
    import torch
    from nav3r.integration.objectnav_shared_counterfactual_v152 import candidate_snapshot_sha256
    root = Path(os.environ['NAV3R_UNDERSTANDING_OUTPUT'])
    dest = root / 'decision_caches' / f'{identity}_{decision_index:04d}.pt'
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists():
        raise FileExistsError(dest)
    pair = dict(schema='nav3r-v182-frozen-understanding-pair/v1',
                episode_identity_sha256=identity, scene_id=scene,
                decision_index=decision_index, same_state=True,
                candidate_snapshot_sha256=candidate_snapshot_sha256(batch),
                baseline=pack_scores(baseline), correct_raw_v182=pack_scores(raw),
                correct_deployed=pack_scores(deployed), fusion_active=bool(fusion_active),
                rollout_controller=os.environ['NAV3R_UNDERSTANDING_CONTROLLER'], teacher_used_by_model=False,
                candidate_valid=batch['query_pad_masks'].detach().cpu().bool().reshape(-1).tolist(),
                candidate_is_object=batch['real_obj_pad_masks'].detach().cpu().bool().reshape(-1).tolist())
    payload = dict(pair=pair, batch=plain_tensor(batch), local_memory=plain_tensor(local_memory),
                   baseline=plain_tensor(baseline), raw=plain_tensor(raw), deployed=plain_tensor(deployed),
                   cached_before_evaluation_labels=True, goal_coordinates_in_artifact=False)
    temporary = dest.with_suffix('.tmp')
    torch.save(payload, temporary)
    os.replace(temporary, dest)
    from long_history_support import point_summary
    pair['point_evidence_summary'] = point_summary(local_memory,batch)
    pair['cache_path'] = str(dest)
    pair['cache_sha256'] = hashlib.sha256(dest.read_bytes()).hexdigest()
    return pair


def score_pair(pair, teacher):
    import numpy as np
    if teacher is None:
        return None
    real = np.asarray(pair['candidate_is_object'], dtype=bool)
    valid = np.asarray(pair['candidate_valid'], dtype=bool)
    label = int(teacher['decision_label'])
    positive = set(teacher['target_candidate_indices'])
    mask = valid & (real == bool(label))
    if not mask.any() or not positive.issubset(set(np.flatnonzero(mask))):
        raise ValueError('teacher/candidate topology mismatch')
    result = {}
    for arm in ('baseline', 'correct_raw_v182', 'correct_deployed'):
        ground = np.asarray([v if v is not None else -np.inf for v in pair[arm]['ground_logits']])
        decision = np.asarray(pair[arm]['decision_logits'], dtype=float)
        if len(ground) != len(real) or len(decision) != 2:
            raise ValueError('unexpected score shape')
        pred = int(np.argmax(np.where(mask, ground, -np.inf)))
        choice = int(np.argmax(decision))
        # Reproduce deployment's first-four frontier rule; nonempty fallback.
        online_object = bool(pair['decision_index'] > 3 and decision[1] >= decision[0] and (real & valid).any())
        if not ((~real) & valid).any():
            online_object = bool((real & valid).any())
        active = valid & (real == online_object)
        action = int(np.argmax(np.where(active, ground, -np.inf))) if active.any() else -1
        result[arm] = dict(ground=int(pred in positive), decision=int(choice == label),
                           joint=int(pred in positive and choice == label),
                           online_action=int(online_object == bool(label) and action in positive),
                           ground_prediction=pred, decision_prediction=choice, action_prediction=action)
    return result


def write_evaluation_row(*, out, selected, decision_index, details, teacher, distances, endpoint=None):
    pair = details.get('understanding_pair')
    if pair is None:
        raise RuntimeError('missing same-process paired model outputs')
    if pair['episode_identity_sha256'] != selected['identity_sha256'] or pair['decision_index'] != decision_index:
        raise ValueError('pair identity/decision mismatch')
    row = dict(pair=pair, scene_id=selected['scene_id'],
               object_category=selected['object_category'],
               support=details['semantic_support_export'],
               label_status='pending_independent_semantic_evaluator',
               teacher_used_by_model=False, navigation_distance_proxy_used=False,
               long_history=endpoint)
    path = Path(out) / 'paired_evaluation.jsonl'
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('a') as stream:
        stream.write(json.dumps(row, allow_nan=False) + '\n')
        stream.flush()


def time_limit_reached():
    return time.time() >= float(os.environ['NAV3R_UNDERSTANDING_DEADLINE'])
