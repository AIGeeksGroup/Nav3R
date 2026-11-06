import hashlib,json,os,sys
m=json.load(open(sys.argv[1])); root=sys.argv[2]
rows=[f for f in m['files'] if f['archive']=='reconstruction_test_inputs.tar.gz']
bad=[]
for f in rows:
    p=os.path.join(root,f['path'])
    if not os.path.isfile(p) or hashlib.sha256(open(p,'rb').read()).hexdigest()!=f['sha256']: bad.append(f['path'])
print('manifest rows',len(rows),'bad',len(bad),bad[:5])
sys.exit(1 if bad else 0)
