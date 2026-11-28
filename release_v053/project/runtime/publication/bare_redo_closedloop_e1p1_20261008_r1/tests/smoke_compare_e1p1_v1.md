# E1+P1 closed-loop analysis (PARTIAL; components PRODUCTION ac26da2ebcdf)

n_done {'e1p1': 2, 'E1': 592, 'head_q_dec': 592, 'p3mh': 580} paired 2; success_010m field mismatches 0

## PRIMARY: e1p1 - E1, std SR@0.10

- e1p1-E1: 0.0 pp [0.0, 0.0], scene sign-flip p 1.0

## all

| arm | n | std SR | StopSR@0.25 | MTU3D SR | SPL | SoftSPL | DTG med | steps | decisions |
|---|---|---|---|---|---|---|---|---|---|
| e1p1 | 2 | 100.0 | 100.0 | 100.0 | 52.35 | 52.06 | 0.021 | 139.5 | 7.0 |
| E1 | 2 | 100.0 | 100.0 | 100.0 | 53.2 | 52.49 | 0.049 | 136.5 | 7.0 |

| pair | std [CI] (p) | StopSR@0.25 [CI] (p) | SPL [CI] (p) | MTU3D SR [CI] (p) |
|---|---|---|---|---|
| e1p1-E1 | [0.0, 0.0, 0.0] (1.0) | [0.0, 0.0, 0.0] (1.0) | [-0.85, -1.7, -0.01] (0.49955) | [0.0, 0.0, 0.0] (1.0) |

## half0

| arm | n | std SR | StopSR@0.25 | MTU3D SR | SPL | SoftSPL | DTG med | steps | decisions |
|---|---|---|---|---|---|---|---|---|---|
| e1p1 | 1 | 100.0 | 100.0 | 100.0 | 46.38 | 46.19 | 0.013 | 160.0 | 8.0 |
| E1 | 1 | 100.0 | 100.0 | 100.0 | 48.08 | 47.6 | 0.033 | 153.0 | 8.0 |

| pair | std [CI] (p) | StopSR@0.25 [CI] (p) | SPL [CI] (p) | MTU3D SR [CI] (p) |
|---|---|---|---|---|
| e1p1-E1 | [0.0, 0.0, 0.0] (1.0) | [0.0, 0.0, 0.0] (1.0) | [-1.7, -1.7, -1.7] (1.0) | [0.0, 0.0, 0.0] (1.0) |

## half1

| arm | n | std SR | StopSR@0.25 | MTU3D SR | SPL | SoftSPL | DTG med | steps | decisions |
|---|---|---|---|---|---|---|---|---|---|
| e1p1 | 1 | 100.0 | 100.0 | 100.0 | 58.32 | 57.92 | 0.028 | 119.0 | 6.0 |
| E1 | 1 | 100.0 | 100.0 | 100.0 | 58.33 | 57.39 | 0.066 | 120.0 | 6.0 |

| pair | std [CI] (p) | StopSR@0.25 [CI] (p) | SPL [CI] (p) | MTU3D SR [CI] (p) |
|---|---|---|---|---|
| e1p1-E1 | [0.0, 0.0, 0.0] (1.0) | [0.0, 0.0, 0.0] (1.0) | [-0.01, -0.01, -0.01] (1.0) | [0.0, 0.0, 0.0] (1.0) |

## context (main package, partial, descriptive)

- head_q_dec (n=2): std 100.0 vs E1 100.0 vs e1p1 100.0; head_q_dec-E1 std [0.0, 0.0, 0.0]; e1p1-head_q_dec std [0.0, 0.0, 0.0]
- p3mh (n=2): std 100.0 vs E1 100.0 vs e1p1 100.0; p3mh-E1 std [0.0, 0.0, 0.0]; e1p1-p3mh std [0.0, 0.0, 0.0]

## P1 statistics: {'episodes_with_insertion': 2, 'insertions': 4, 'persistence_pending': 2}

## per category std SR (e1p1 / E1)

- bed: 100.0 / 100.0 (n=1)
- toilet: 100.0 / 100.0 (n=1)

## notes

- PRIMARY: e1p1 - E1 on std SR@0.10 over the paired identities (user decision 2026-10-08); everything else secondary / descriptive
- half0/half1 are not selection halves in the redo (all selection on train); continuity only
- head_q_dec / p3mh: main loop paused (STOP_REQUEST) at partial counts; context only
