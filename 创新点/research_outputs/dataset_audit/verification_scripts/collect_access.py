"""Collect anonymous endpoint evidence without credentials or access-control changes."""
import concurrent.futures
import hashlib
import json
from pathlib import Path
from datetime import datetime, timezone
import requests

ROOT = Path(__file__).resolve().parents[1]
EVIDENCE = ROOT / 'evidence'
EVIDENCE.mkdir(parents=True, exist_ok=True)

HF_REPOS = ['HeverLaw/Ref-EndoVis17', 'HeverLaw/Ref-EndoVis18',
            'HeverLaw/SurgSLOT-demo', 'mjahmadi/Cataract-LMM']
GITHUB_REPOS = ['jinlab-imvr/ReSurgSAM2', 'jinlab-imvr/SurgSLOT',
                'weimengmeng1999/SurgRef', 'whq-xxh/RSVIS',
                'VAIL-Fan/LD-RSVIS', 'zanwang01/LD-RSVIS',
                'cai4cai/cholec_instance_seg', 'BCV-Uniandes/GraSP',
                'CAMMA-public/Endoscapes', 'CAMMA-public/cholectrack20',
                'CAMMA-public/cholect50', 'TimJaspers0801/ATLAS',
                'MJAHMADEE/Cataract-LMM']

def fetch(item):
    name, url = item
    result = {'name': name, 'url': url,
              'utc': datetime.now(timezone.utc).isoformat()}
    try:
        response = requests.get(url, timeout=35)
        result.update(status=response.status_code, bytes=len(response.content),
                      content_type=response.headers.get('Content-Type'),
                      sha256=hashlib.sha256(response.content).hexdigest())
        (EVIDENCE / (name + '.txt')).write_bytes(response.content)
    except requests.RequestException as error:
        result['error'] = str(error)
    return result

def main():
    urls = []
    for repo in HF_REPOS:
        name = repo.replace('/', '__')
        urls.extend([(name + '_api', 'https://huggingface.co/api/datasets/' + repo),
                     (name + '_tree', 'https://huggingface.co/api/datasets/' + repo + '/tree/main?recursive=true&limit=1000'),
                     (name + '_readme', 'https://huggingface.co/datasets/' + repo + '/raw/main/README.md')])
    for repo in GITHUB_REPOS:
        urls.append((repo.replace('/', '__') + '_readme', 'https://api.github.com/repos/' + repo + '/readme'))
    for record in ['15740620', '18231909']:
        urls.append(('zenodo_' + record, 'https://zenodo.org/api/records/' + record))
    urls.extend([('endovis17', 'https://endovissub2017-roboticinstrumentsegmentation.grand-challenge.org/Data/'),
                 ('endovis18', 'https://endovissub2018-roboticscenesegmentation.grand-challenge.org/Data/'),
                 ('appendix300', 'https://doi.org/10.25532/OPARA-1173'),
                 ('heichole', 'https://www.synapse.org/Synapse:syn18824884/wiki'),
                 ('camma', 'https://camma.unistra.fr/datasets/')])
    with concurrent.futures.ThreadPoolExecutor(max_workers=6) as pool:
        rows = list(pool.map(fetch, urls))
    (EVIDENCE / 'access_log.json').write_text(json.dumps(rows, ensure_ascii=False, indent=2), encoding='utf-8')
    for row in rows:
        print(row['name'], row.get('status', row.get('error')), row.get('bytes', 0))

if __name__ == '__main__':
    main()
