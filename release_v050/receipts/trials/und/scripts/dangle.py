import os
W=os.environ['W']; pub=W+'/runtime/publication'
import sys
names=sys.argv[1:]
for n in names:
    bad=[]; tot=0
    for d,ds,fs in os.walk(pub+'/'+n):
        for f in ds+fs:
            p=os.path.join(d,f)
            if os.path.islink(p):
                tot+=1
                if not os.path.exists(p): bad.append((os.path.relpath(p,W),os.readlink(p)))
    print(n,'symlinks',tot,'dangling',len(bad)); [print('   ',b[0],'->',b[1][-90:]) for b in bad[:12]]
