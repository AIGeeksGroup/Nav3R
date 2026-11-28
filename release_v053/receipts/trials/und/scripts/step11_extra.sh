#!/bin/bash
# inside the sandbox: CPU-only extras.  selection rebuild check, and the older 180-episode route panel, compared with its frozen panel.
. $HOME/trial/und/scripts/env.sh
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=4
cd $KR; $HPY -B make_selection360_v1.py --check-only 2>&1 | tail -6 | cut -c1-400; echo selection_check_rc=${PIPESTATUS[0]}
cd $PK; $MPY -B make_panel.py --route orig180 --out $PK/trialund_orig180_panel.json --compare-original $PUB/bare_understanding_iou_e1p1_20261009_r1/panel.json 2>&1 | grep -E "compare_original|identical|field_differences|built_states|original_states|Error|error|Traceback|states" | cut -c1-200; echo orig180_panel_rc=${PIPESTATUS[0]}
