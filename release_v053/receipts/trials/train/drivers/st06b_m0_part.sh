source $HOME/trial/train/drivers/common.sh
cd $S || exit 9
# the chain's STAGE=check script on the first 30 episodes (the full check took 5774 s single-threaded in October; prepare_full already applied the same fatal M0 sha check at all 5170 decisions)
run m0_check_first30 $PY m0_replay_check_v2.py --limit-episodes 30 --out $T/runs/m0_check_first30.json
$PY -c "
import json
a=json.load(open('$T/runs/m0_check_first30.json')); b=json.load(open('$S/runs/m0_check_full.json'))
fz={(r['identity'],r['decision']):r for r in b['rows']}
same=sum(fz.get((r['identity'],r['decision']))==r for r in a['rows'])
s=a['summary']; print('rows',len(a['rows']),'identical to frozen rows',same,{k:s[k] for k in ('episodes','decisions','sha_match_v2','sha_match_v1','rollbacks','all_sha_match_v2','seconds')})
"
