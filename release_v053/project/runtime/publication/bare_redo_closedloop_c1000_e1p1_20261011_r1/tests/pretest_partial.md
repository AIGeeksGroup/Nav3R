# E1+P1 closed-loop analysis, c1000 = old + new packages (PARTIAL; components PRODUCTION ac26da2ebcdf)

n_done {'e1p1': 783, 'E1': 761, 'head_q_dec': 765, 'p3mh': 662} paired 752; success_010m field mismatches 0; duplicates (old wins) {'e1p1': 0, 'E1': 0, 'head_q_dec': 0, 'p3mh': 0}

## PRIMARY: e1p1 - E1, std SR@0.10

- e1p1-E1: 3.86 pp [1.64, 6.46], scene sign-flip p 0.00198

## all

| arm | n | std SR | StopSR@0.25 | MTU3D SR | SPL | SoftSPL | DTG med | steps | decisions |
|---|---|---|---|---|---|---|---|---|---|
| e1p1 | 752 | 67.69 | 68.75 | 69.95 | 18.95 | 21.22 | 0.042 | 255.8 | 8.12 |
| E1 | 752 | 63.83 | 64.76 | 66.89 | 17.56 | 20.13 | 0.044 | 271.3 | 8.64 |

| pair | std [CI] (p) | StopSR@0.25 [CI] (p) | SPL [CI] (p) | MTU3D SR [CI] (p) |
|---|---|---|---|---|
| e1p1-E1 | [3.86, 1.64, 6.46] (0.00198) | [3.99, 1.75, 6.58] (0.00139) | [1.39, 0.78, 2.14] (2e-05) | [3.06, 0.95, 5.64] (0.01115) |

## half0

| arm | n | std SR | StopSR@0.25 | MTU3D SR | SPL | SoftSPL | DTG med | steps | decisions |
|---|---|---|---|---|---|---|---|---|---|
| e1p1 | 384 | 70.31 | 71.61 | 72.4 | 19.13 | 21.48 | 0.041 | 246.1 | 7.86 |
| E1 | 384 | 69.01 | 70.31 | 72.14 | 18.21 | 20.66 | 0.041 | 258.7 | 8.2 |

| pair | std [CI] (p) | StopSR@0.25 [CI] (p) | SPL [CI] (p) | MTU3D SR [CI] (p) |
|---|---|---|---|---|
| e1p1-E1 | [1.3, -0.51, 3.36] (0.34311) | [1.3, -0.52, 3.47] (0.37544) | [0.92, 0.39, 1.55] (0.00331) | [0.26, -1.27, 1.85] (1.0) |

## half1

| arm | n | std SR | StopSR@0.25 | MTU3D SR | SPL | SoftSPL | DTG med | steps | decisions |
|---|---|---|---|---|---|---|---|---|---|
| e1p1 | 368 | 64.95 | 65.76 | 67.39 | 18.77 | 20.96 | 0.044 | 266.0 | 8.39 |
| E1 | 368 | 58.42 | 58.97 | 61.41 | 16.88 | 19.59 | 0.05 | 284.5 | 9.09 |

| pair | std [CI] (p) | StopSR@0.25 [CI] (p) | SPL [CI] (p) | MTU3D SR [CI] (p) |
|---|---|---|---|---|
| e1p1-E1 | [6.52, 2.75, 11.05] (0.00625) | [6.79, 3.21, 11.17] (0.00293) | [1.89, 0.79, 3.24] (0.00213) | [5.98, 2.42, 10.43] (0.00701) |

## context (main package, partial, descriptive)

- head_q_dec (n=750): std 71.47 vs E1 64.0 vs e1p1 67.87; head_q_dec-E1 std [7.47, 4.66, 10.39]; e1p1-head_q_dec std [-3.6, -5.96, -1.34]
- p3mh (n=653): std 72.28 vs E1 63.71 vs e1p1 67.99; p3mh-E1 std [8.58, 5.12, 12.09]; e1p1-p3mh std [-4.29, -7.06, -1.37]

## P1 statistics: {'episodes_with_insertion': 364, 'insertions': 961, 'persistence_pending': 714}

## per category std SR (e1p1 / E1)

- bed: 90.6 / 86.7 (n=128)
- chair: 82.5 / 70.6 (n=143)
- plant: 54.6 / 53.7 (n=108)
- sofa: 68.8 / 68.8 (n=141)
- toilet: 62.1 / 60.6 (n=132)
- tv_monitor: 37.0 / 33.0 (n=100)

## notes

- PRIMARY: e1p1 - E1 on std SR@0.10 over the paired identities (user decision 2026-10-08); everything else secondary / descriptive
- half0/half1 are not selection halves in the redo (all selection on train); continuity only
- head_q_dec / p3mh: main loop paused (STOP_REQUEST) at partial counts; context only
