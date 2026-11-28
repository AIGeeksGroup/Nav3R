# E1+P1 closed-loop analysis (PARTIAL; components PRODUCTION ac26da2ebcdf)

n_done {'e1p1': 47, 'E1': 761, 'head_q_dec': 765, 'p3mh': 662} paired 47; success_010m field mismatches 0

## PRIMARY: e1p1 - E1, std SR@0.10

- e1p1-E1: 4.26 pp [0.0, 11.63], scene sign-flip p 0.50011

## all

| arm | n | std SR | StopSR@0.25 | MTU3D SR | SPL | SoftSPL | DTG med | steps | decisions |
|---|---|---|---|---|---|---|---|---|---|
| e1p1 | 47 | 70.21 | 70.21 | 70.21 | 20.25 | 21.93 | 0.047 | 251.4 | 7.74 |
| E1 | 47 | 65.96 | 68.09 | 68.09 | 18.51 | 20.52 | 0.047 | 271.6 | 8.6 |

| pair | std [CI] (p) | StopSR@0.25 [CI] (p) | SPL [CI] (p) | MTU3D SR [CI] (p) |
|---|---|---|---|---|
| e1p1-E1 | [4.26, 0.0, 11.63] (0.50011) | [2.13, 0.0, 7.69] (1.0) | [1.74, 0.49, 3.43] (0.01011) | [2.13, 0.0, 7.69] (1.0) |

## half0

| arm | n | std SR | StopSR@0.25 | MTU3D SR | SPL | SoftSPL | DTG med | steps | decisions |
|---|---|---|---|---|---|---|---|---|---|
| e1p1 | 21 | 66.67 | 66.67 | 66.67 | 18.15 | 21.34 | 0.044 | 240.2 | 7.48 |
| E1 | 21 | 61.9 | 66.67 | 66.67 | 17.05 | 20.47 | 0.044 | 252.6 | 7.81 |

| pair | std [CI] (p) | StopSR@0.25 [CI] (p) | SPL [CI] (p) | MTU3D SR [CI] (p) |
|---|---|---|---|---|
| e1p1-E1 | [4.76, 0.0, 17.65] (1.0) | [0.0, 0.0, 0.0] (1.0) | [1.1, 0.06, 2.31] (0.12531) | [0.0, 0.0, 0.0] (1.0) |

## half1

| arm | n | std SR | StopSR@0.25 | MTU3D SR | SPL | SoftSPL | DTG med | steps | decisions |
|---|---|---|---|---|---|---|---|---|---|
| e1p1 | 26 | 73.08 | 73.08 | 73.08 | 21.95 | 22.41 | 0.05 | 260.5 | 7.96 |
| E1 | 26 | 69.23 | 69.23 | 69.23 | 19.69 | 20.56 | 0.049 | 286.9 | 9.23 |

| pair | std [CI] (p) | StopSR@0.25 [CI] (p) | SPL [CI] (p) | MTU3D SR [CI] (p) |
|---|---|---|---|---|
| e1p1-E1 | [3.85, 0.0, 15.0] (1.0) | [3.85, 0.0, 15.0] (1.0) | [2.26, 0.18, 5.36] (0.08626) | [3.85, 0.0, 15.0] (1.0) |

## context (main package, partial, descriptive)

- head_q_dec (n=47): std 74.47 vs E1 65.96 vs e1p1 70.21; head_q_dec-E1 std [8.51, 0.0, 19.51]; e1p1-head_q_dec std [-4.26, -12.77, 3.7]
- p3mh (n=47): std 72.34 vs E1 65.96 vs e1p1 70.21; p3mh-E1 std [6.38, -2.04, 17.39]; e1p1-p3mh std [-2.13, -10.0, 4.44]

## P1 statistics: {'episodes_with_insertion': 19, 'insertions': 44, 'persistence_pending': 49}

## per category std SR (e1p1 / E1)

- bed: 100.0 / 100.0 (n=7)
- chair: 83.3 / 66.7 (n=12)
- plant: 50.0 / 50.0 (n=10)
- sofa: 66.7 / 66.7 (n=3)
- toilet: 72.7 / 72.7 (n=11)
- tv_monitor: 25.0 / 25.0 (n=4)

## notes

- PRIMARY: e1p1 - E1 on std SR@0.10 over the paired identities (user decision 2026-10-08); everything else secondary / descriptive
- half0/half1 are not selection halves in the redo (all selection on train); continuity only
- head_q_dec / p3mh: main loop paused (STOP_REQUEST) at partial counts; context only
