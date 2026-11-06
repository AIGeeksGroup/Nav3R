# REDO closed-loop analysis (PARTIAL; components PLACEHOLDER_OLD_DEPLOYED_NOT_FOR_PRODUCTION e30ebb2f2a80)

n_done {'E1': 2, 'head_q_dec': 2, 'p3mh': 2} common 2; success_010m field mismatches 0

## primary (std SR@0.10, all common episodes)

- p3mh-head_q_dec: 0.0 pp [0.0, 0.0], scene sign-flip p 1.0
- head_q_dec-E1: 0.0 pp [0.0, 0.0], scene sign-flip p 1.0

## all

| arm | n | std SR | StopSR@0.25 | MTU3D SR | SPL | SoftSPL | DTG med | steps | decisions | spins |
|---|---|---|---|---|---|---|---|---|---|---|
| E1 | 2 | 100.0 | 100.0 | 100.0 | 48.77 | 48.2 | 0.039 | 126.0 | 6.0 | 5.0 |
| head_q_dec | 2 | 100.0 | 100.0 | 100.0 | 56.24 | 55.44 | 0.048 | 106.0 | 5.0 | 4.0 |
| p3mh | 2 | 100.0 | 100.0 | 100.0 | 56.24 | 55.44 | 0.048 | 106.0 | 5.0 | 4.0 |

| pair | std [CI] (p) | StopSR@0.25 [CI] (p) | SPL [CI] (p) | MTU3D SR [CI] (p) |
|---|---|---|---|---|
| p3mh-head_q_dec | [0.0, 0.0, 0.0] (1.0) | [0.0, 0.0, 0.0] (1.0) | [0.0, 0.0, 0.0] (1.0) | [0.0, 0.0, 0.0] (1.0) |
| head_q_dec-E1 | [0.0, 0.0, 0.0] (1.0) | [0.0, 0.0, 0.0] (1.0) | [7.47, 2.4, 12.54] (0.49955) | [0.0, 0.0, 0.0] (1.0) |
| p3mh-E1 | [0.0, 0.0, 0.0] (1.0) | [0.0, 0.0, 0.0] (1.0) | [7.47, 2.4, 12.54] (0.49955) | [0.0, 0.0, 0.0] (1.0) |

## half1

| arm | n | std SR | StopSR@0.25 | MTU3D SR | SPL | SoftSPL | DTG med | steps | decisions | spins |
|---|---|---|---|---|---|---|---|---|---|---|
| E1 | 2 | 100.0 | 100.0 | 100.0 | 48.77 | 48.2 | 0.039 | 126.0 | 6.0 | 5.0 |
| head_q_dec | 2 | 100.0 | 100.0 | 100.0 | 56.24 | 55.44 | 0.048 | 106.0 | 5.0 | 4.0 |
| p3mh | 2 | 100.0 | 100.0 | 100.0 | 56.24 | 55.44 | 0.048 | 106.0 | 5.0 | 4.0 |

| pair | std [CI] (p) | StopSR@0.25 [CI] (p) | SPL [CI] (p) | MTU3D SR [CI] (p) |
|---|---|---|---|---|
| p3mh-head_q_dec | [0.0, 0.0, 0.0] (1.0) | [0.0, 0.0, 0.0] (1.0) | [0.0, 0.0, 0.0] (1.0) | [0.0, 0.0, 0.0] (1.0) |
| head_q_dec-E1 | [0.0, 0.0, 0.0] (1.0) | [0.0, 0.0, 0.0] (1.0) | [7.47, 2.4, 12.54] (0.49955) | [0.0, 0.0, 0.0] (1.0) |
| p3mh-E1 | [0.0, 0.0, 0.0] (1.0) | [0.0, 0.0, 0.0] (1.0) | [7.47, 2.4, 12.54] (0.49955) | [0.0, 0.0, 0.0] (1.0) |

## new (redo) vs old (depthspin re-run, old components) per arm, same identities (descriptive)

| arm | n | std old -> new [delta CI] | StopSR@0.25 old -> new | SPL old -> new | MTU3D SR old -> new | steps | decisions |
|---|---|---|---|---|---|---|---|
| E1 | 2 | 100.0 -> 100.0 [0.0, 0.0, 0.0] | 100.0 -> 100.0 | 48.77 -> 48.77 | 100.0 -> 100.0 | 126.0 -> 126.0 | 6.0 -> 6.0 |
| head_q_dec | 2 | 100.0 -> 100.0 [0.0, 0.0, 0.0] | 100.0 -> 100.0 | 56.24 -> 56.24 | 100.0 -> 100.0 | 106.0 -> 106.0 | 5.0 -> 5.0 |
| p3mh | 2 | 100.0 -> 100.0 [0.0, 0.0, 0.0] | 100.0 -> 100.0 | 56.24 -> 56.24 | 100.0 -> 100.0 | 106.0 -> 106.0 | 5.0 -> 5.0 |

## per category std SR (new / old), descriptive

- E1: sofa 100.0 / 100.0 (n=1), tv_monitor 100.0 / 100.0 (n=1)
- head_q_dec: sofa 100.0 / 100.0 (n=1), tv_monitor 100.0 / 100.0 (n=1)
- p3mh: sofa 100.0 / 100.0 (n=1), tv_monitor 100.0 / 100.0 (n=1)

## notes

- half0/half1 = seed-20260919 scene halves kept for continuity; all redo parameters were selected on TRAIN, so neither half is a selection or dev half
- primary: p3mh - head_q_dec and head_q_dec - E1 on std SR@0.10 over all common episodes; everything else secondary / descriptive
