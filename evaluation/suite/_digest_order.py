import hashlib
import json

m = json.load(open('evaluation/datasets/fact_manifest.json', encoding='utf-8'))
disk = hashlib.sha256(open('evaluation/datasets/books_v2.json', 'rb').read()).hexdigest()
rec = m['index_fingerprint']['evaluation/datasets/books_v2.json']['sha256']
print('disk books_v2 :', disk[:24])
print('manifest says :', rec[:24])
print('EQUAL NOW?', rec == disk)

c = open('evaluation/suite/regen_manifest_fingerprint.py', encoding='utf-8').read()
i_write = c.find('BV2.write_text')
i_fp = c.find('fingerprint(["evaluation')
print('digest at char', i_fp, '| first write at char', i_write)
print('order:', 'digest BEFORE write (BUG)' if i_fp < i_write else 'digest AFTER write (ok)')
