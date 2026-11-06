"""Append an operational note to package_config.json config_history (no protocol change).  Usage: <package_config.json> <note>"""
import json, os, sys, time
p = sys.argv[1]; c = json.load(open(p))
c.setdefault('config_history', []).append(dict(t=time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()), note=sys.argv[2]))
t = p + '.tmp'; json.dump(c, open(t, 'w'), indent=2); os.replace(t, p); print('noted', len(c['config_history']))
