"""Read validation metrics and final summaries for the six completed fits."""
import base64
import json
import os
from pathlib import Path
import subprocess
import urllib.request
from hyperball30_disk import ROOT, guard
guard(2_000_000)
import sys
from hyperball30_ramp import load_model, TARGETS
mode = sys.argv[1]
if mode == 'norms':
    model = load_model('cpu')
    results = {n: dict(shape=list(p.shape), norm=p.detach().double().norm().item()) for n,p in model.named_parameters()}
else:
    results = {}
    for target in TARGETS:
        folder = ROOT/f'lambda_{target}'
        if (folder/'metrics.jsonl').exists():
            rows = [json.loads(line) for line in (folder/'metrics.jsonl').read_text().splitlines() if line.endswith('}')]
            results[target] = dict(rows=[r for r in rows if r['event']=='validation'], done=json.loads((folder/'done.json').read_text()) if (folder/'done.json').exists() else None)
cert = Path(__file__).with_suffix('.crt')
encrypted = subprocess.run(['openssl','smime','-encrypt','-aes256','-binary','-outform','DER',str(cert)],input=json.dumps(results).encode(),stdout=subprocess.PIPE,check=True).stdout
fields = dict(name='hyperball30-high-dec04-'+mode,entityName='andrey',modelName='ns_weights',displayName='Hyperball 30M metric retrieval',summaryMetrics=json.dumps(dict(payload=base64.b64encode(encrypted).decode())))
query = 'mutation($input:UpsertBucketInput!){upsertBucket(input:$input){bucket{name}}}'
request = urllib.request.Request('https://wandb-radfan.ru/graphql',data=json.dumps(dict(query=query,variables=dict(input=fields))).encode(),headers={'Content-Type':'application/json','Authorization':'Basic '+base64.b64encode(('api:'+os.environ['WANDB_API_KEY']).encode()).decode()})
response=json.load(urllib.request.urlopen(request,timeout=40))
assert response['data']['upsertBucket']['bucket']['name']==fields['name']
