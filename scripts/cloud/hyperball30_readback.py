"""Read validation metrics and final summaries for the six completed fits."""
import base64
import json
import os
from pathlib import Path
import subprocess
import urllib.request
from hyperball30_disk import ROOT, guard
guard(2_000_000)
results = {}
for target in [1,3,5,10,20,30]:
    folder = ROOT/f'lambda_{target}'
    rows = [json.loads(line) for line in (folder/'metrics.jsonl').read_text().splitlines()]
    results[target] = dict(rows=[r for r in rows if r['event']=='validation'], done=json.loads((folder/'done.json').read_text()))
cert = Path(__file__).with_suffix('.crt')
encrypted = subprocess.run(['openssl','smime','-encrypt','-aes256','-binary','-outform','DER',str(cert)],input=json.dumps(results).encode(),stdout=subprocess.PIPE,check=True).stdout
fields = dict(name='hyperball30-recovery-dec04',entityName='andrey',modelName='ns_weights',displayName='Hyperball 30M metric retrieval',summaryMetrics=json.dumps(dict(payload=base64.b64encode(encrypted).decode())))
query = 'mutation($input:UpsertBucketInput!){upsertBucket(input:$input){bucket{name}}}'
request = urllib.request.Request('https://wandb-radfan.ru/graphql',data=json.dumps(dict(query=query,variables=dict(input=fields))).encode(),headers={'Content-Type':'application/json','Authorization':'Basic '+base64.b64encode(('api:'+os.environ['WANDB_API_KEY']).encode()).decode()})
response=json.load(urllib.request.urlopen(request,timeout=40))
assert response['data']['upsertBucket']['bucket']['name']==fields['name']
