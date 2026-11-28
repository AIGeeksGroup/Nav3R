import hashlib,json,os,sys
m=json.load(open(sys.argv[1])); root=sys.argv[2]
rows=[f for f in m['files'] if f['archive']=='reconstruction_test_inputs.tar.gz']
bad=[f['path'] for f in rows if not os.path.isfile(os.path.join(root,f['path'])) or hashlib.sha256(open(os.path.join(root,f['path']),'rb').read()).hexdigest()!=f['sha256']]
print('manifest rows',len(rows),'bad',len(bad),bad[:5]); sys.exit(1 if bad else 0)
