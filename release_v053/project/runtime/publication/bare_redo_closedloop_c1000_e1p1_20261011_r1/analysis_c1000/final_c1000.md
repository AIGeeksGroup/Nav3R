# E1+P1 closed-loop analysis, c1000 = old + new packages (final; components PRODUCTION ac26da2ebcdf)

n_done {'e1p1': 1000, 'E1': 1000, 'head_q_dec': 765, 'p3mh': 662} paired 1000; success_010m field mismatches 0; duplicates (old wins) {'e1p1': 0, 'E1': 0, 'head_q_dec': 0, 'p3mh': 0}

## PRIMARY: e1p1 - E1, std SR@0.10

- e1p1-E1: 3.6 pp [1.71, 5.77], scene sign-flip p 0.00074

## all

| arm | n | std SR | StopSR@0.25 | MTU3D SR | SPL | SoftSPL | DTG med | steps | decisions |
|---|---|---|---|---|---|---|---|---|---|
| e1p1 | 1000 | 69.0 | 70.1 | 71.7 | 19.49 | 21.71 | 0.041 | 254.3 | 8.02 |
| E1 | 1000 | 65.4 | 66.4 | 68.9 | 18.01 | 20.56 | 0.042 | 270.0 | 8.52 |

| pair | std [CI] (p) | StopSR@0.25 [CI] (p) | SPL [CI] (p) | MTU3D SR [CI] (p) |
|---|---|---|---|---|
| e1p1-E1 | [3.6, 1.71, 5.77] (0.00074) | [3.7, 1.89, 5.86] (0.00034) | [1.47, 0.93, 2.11] (0.0) | [2.8, 1.0, 4.98] (0.00703) |

## half0

| arm | n | std SR | StopSR@0.25 | MTU3D SR | SPL | SoftSPL | DTG med | steps | decisions |
|---|---|---|---|---|---|---|---|---|---|
| e1p1 | 497 | 69.22 | 70.82 | 72.23 | 18.76 | 21.28 | 0.041 | 248.9 | 7.91 |
| E1 | 497 | 67.81 | 69.22 | 71.43 | 17.73 | 20.4 | 0.041 | 262.1 | 8.26 |

| pair | std [CI] (p) | StopSR@0.25 [CI] (p) | SPL [CI] (p) | MTU3D SR [CI] (p) |
|---|---|---|---|---|
| e1p1-E1 | [1.41, 0.0, 2.98] (0.14969) | [1.61, 0.0, 3.42] (0.14184) | [1.03, 0.52, 1.58] (0.00083) | [0.8, -0.6, 2.24] (0.43771) |

## half1

| arm | n | std SR | StopSR@0.25 | MTU3D SR | SPL | SoftSPL | DTG med | steps | decisions |
|---|---|---|---|---|---|---|---|---|---|
| e1p1 | 503 | 68.79 | 69.38 | 71.17 | 20.2 | 22.13 | 0.042 | 259.6 | 8.12 |
| E1 | 503 | 63.02 | 63.62 | 66.4 | 18.3 | 20.72 | 0.043 | 277.9 | 8.77 |

| pair | std [CI] (p) | StopSR@0.25 [CI] (p) | SPL [CI] (p) | MTU3D SR [CI] (p) |
|---|---|---|---|---|
| e1p1-E1 | [5.77, 2.58, 9.52] (0.00426) | [5.77, 2.78, 9.36] (0.00236) | [1.9, 0.99, 3.02] (0.0004) | [4.77, 1.59, 8.55] (0.01474) |

## context (main package, partial, descriptive)

- head_q_dec (n=765): std 71.5 vs E1 64.31 vs e1p1 68.1; head_q_dec-E1 std [7.19, 4.2, 10.26]; e1p1-head_q_dec std [-3.4, -5.96, -1.04]
- p3mh (n=662): std 72.51 vs E1 64.05 vs e1p1 68.28; p3mh-E1 std [8.46, 4.91, 12.08]; e1p1-p3mh std [-4.23, -7.18, -1.22]

## P1 statistics: {'episodes_with_insertion': 496, 'insertions': 1298, 'persistence_pending': 956}

## per category std SR (e1p1 / E1)

- bed: 88.5 / 84.8 (n=165)
- chair: 86.2 / 74.9 (n=195)
- plant: 53.9 / 53.9 (n=152)
- sofa: 72.7 / 72.7 (n=187)
- toilet: 62.7 / 61.4 (n=166)
- tv_monitor: 40.0 / 35.6 (n=135)

## notes

- PRIMARY: e1p1 - E1 on std SR@0.10 over the paired identities (user decision 2026-10-08); everything else secondary / descriptive
- half0/half1 are not selection halves in the redo (all selection on train); continuity only
- head_q_dec / p3mh: main loop paused (STOP_REQUEST) at partial counts; context only
