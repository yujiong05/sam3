"""Collect additional official metadata and download one bounded official sample."""
import concurrent.futures
import base64
import hashlib
import json
from pathlib import Path
import requests
from download_public import range_download

ROOT = Path(__file__).resolve().parents[1]
EVIDENCE = ROOT / 'evidence'
URLS = {
 'sar_train': 'https://api.figshare.com/v2/articles/24932529',
 'sar_test': 'https://api.figshare.com/v2/articles/24932499',
 'atlas_api': 'https://huggingface.co/api/datasets/TimJaspersTue/ATLAS-120k',
 'cholecseg_kaggle': 'https://www.kaggle.com/api/v1/datasets/list?search=cholecseg8k',
 'grasp_drive': 'https://drive.google.com/drive/folders/1uoxZQXdMcslkp0lWvd_w4G4XLfhO5Jx1',
 'unipvos_project': 'https://jinlab-imvr.github.io/UniSurgSAM/',
 'cholec80_page': 'https://camma.unistra.fr/datasets/',
 'cholecinstance_annotations': 'https://repo-prod.prod.sagebase.org/repo/v1/entity/syn60239970',
 'cholecinstance_rgb': 'https://repo-prod.prod.sagebase.org/repo/v1/entity/syn64826192',
 'cholectrack20_entity': 'https://repo-prod.prod.sagebase.org/repo/v1/entity/syn53182642',
}

def fetch(item):
    key, url = item
    try:
        response = requests.get(url, timeout=30)
        (EVIDENCE / (key + '.txt')).write_bytes(response.content)
        return {'name': key, 'url': url, 'status': response.status_code, 'bytes': len(response.content)}
    except Exception as error:
        return {'name': key, 'url': url, 'error': str(error)}

def main():
    with concurrent.futures.ThreadPoolExecutor(max_workers=5) as pool:
        rows = list(pool.map(fetch, URLS.items()))
    (EVIDENCE / 'supplemental_log.json').write_text(json.dumps(rows, indent=2), encoding='utf-8')
    for path in EVIDENCE.glob('*_readme.txt'):
        try:
            item = json.loads(path.read_text(encoding='utf-8'))
            text = base64.b64decode(item['content']).decode('utf-8')
            path.with_suffix('.md').write_text(text, encoding='utf-8')
        except (KeyError, ValueError):
            pass
    data = json.loads((EVIDENCE / 'sar_train.txt').read_text(encoding='utf-8'))
    sample = min((x for x in data['files'] if x['name'].endswith('.zip')), key=lambda x: x['size'])
    assert sample['size'] < 300 * 2**20
    target = ROOT / 'downloads' / ('SAR-RARP50__' + sample['name'])
    if not target.exists():
        range_download(sample['download_url'], target, sample['size'])
    sample['sha256_local'] = hashlib.file_digest(target.open('rb'), 'sha256').hexdigest()
    sample['md5_local'] = hashlib.file_digest(target.open('rb'), 'md5').hexdigest()
    sample['local_bytes'] = target.stat().st_size
    (EVIDENCE / 'sar_sample_download.json').write_text(json.dumps(sample, indent=2), encoding='utf-8')
    print(json.dumps(sample), flush=True)

if __name__ == '__main__':
    main()
