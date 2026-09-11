import json
import sys
from pathlib import Path
import cv2
import numpy as np

d = Path(sys.argv[1])
row = json.loads((d/'source_record.json').read_text())
cap = cv2.VideoCapture(row['video'])
all_old = []
while True:
    ok, frame = cap.read()
    if not ok:
        break
    all_old.append(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
cap.release()
panels = []
for step in [94,95,96]:
    rgb = np.load(d/'observations'/f'{step:04d}.npz')['rgb']
    old = all_old[step]
    print(step, [(j, float(np.abs(all_old[j][120:].astype(float)-rgb[120:].astype(float)).mean())) for j in range(step-2,step+3)])
    panels.append(np.concatenate([old,rgb,np.clip(np.abs(old.astype(float)-rgb.astype(float))*3,0,255).astype(np.uint8)],axis=1))
cv2.imwrite(str(d/'rgb_alignment_diagnostic.jpg'), cv2.cvtColor(np.concatenate(panels,axis=0),cv2.COLOR_RGB2BGR))
