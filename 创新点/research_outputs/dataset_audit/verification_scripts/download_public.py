"""Download listed public HF ZIPs after checking the published size."""
import hashlib
import json
from pathlib import Path
import requests
import zipfile
import concurrent.futures
import time
import argparse
from datetime import datetime, timezone

ROOT = Path(__file__).resolve().parents[1]
DEST = ROOT / 'downloads'
DEST.mkdir(parents=True, exist_ok=True)

def range_download(url, target, size):
    chunk_size = 4 * 2**20
    def fetch(start):
        end = min(start + chunk_size, size) - 1
        for attempt in range(3):
            try:
                response = requests.get(url + '?audit_range=' + str(start),
                    headers={'Range': f'bytes={start}-{end}'}, timeout=(15, 40))
                response.raise_for_status()
                expected = f'bytes {start}-{end}/{size}'
                if response.status_code != 206 or response.headers.get('Content-Range') != expected:
                    raise RuntimeError('server did not honor exact requested range')
                if len(response.content) != end - start + 1:
                    raise RuntimeError('incomplete range')
                return start, response.content
            except Exception:
                if attempt == 2:
                    raise
                time.sleep(1)
    partial = target.with_suffix('.partial')
    with partial.open('wb') as output:
        output.truncate(size)
        with concurrent.futures.ThreadPoolExecutor(max_workers=6) as pool:
            futures = [pool.submit(fetch, start) for start in range(0, size, chunk_size)]
            for future in concurrent.futures.as_completed(futures):
                start, content = future.result()
                output.seek(start)
                output.write(content)
    partial.replace(target)

def download(repo, limit):
    entries = requests.get('https://huggingface.co/api/datasets/' + repo + '/tree/main', timeout=30).json()
    results = []
    for item in entries:
        if not item['path'].lower().endswith('.zip'):
            continue
        row = {'repo': repo, 'path': item['path'], 'published_bytes': item['size'],
               'utc': datetime.now(timezone.utc).isoformat()}
        if item['size'] > limit:
            row['skipped'] = 'size exceeds limit'
            results.append(row)
            continue
        target = DEST / (repo.split('/')[-1] + '__' + Path(item['path']).name)
        url = 'https://huggingface.co/datasets/' + repo + '/resolve/main/' + item['path']
        row['url'] = url
        try:
            if not target.exists() or target.stat().st_size != item['size']:
                range_download(url, target, item['size'])
                row['http_status'] = 206
            row['local_bytes'] = target.stat().st_size
            row['sha256'] = hashlib.file_digest(target.open('rb'), 'sha256').hexdigest()
            with zipfile.ZipFile(target) as archive:
                row['members'] = len(archive.infolist())
                row['bad_crc_member'] = archive.testzip()
                (ROOT / 'evidence' / (target.stem + '_members.json')).write_text(
                    json.dumps([{'name': x.filename, 'size': x.file_size} for x in archive.infolist()], indent=2), encoding='utf-8')
            row['file'] = str(target.relative_to(ROOT))
            row['size_matches'] = row['local_bytes'] == item['size']
        except Exception as error:
            row['error'] = str(error)
        results.append(row)
        print(json.dumps(row, ensure_ascii=False), flush=True)
    return results

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--refs-only', action='store_true')
    args = parser.parse_args()
    results = []
    repos = ['HeverLaw/Ref-EndoVis17', 'HeverLaw/Ref-EndoVis18']
    if not args.refs_only:
        repos.append('HeverLaw/SurgSLOT-demo')
    for repo in repos:
        results.extend(download(repo, 650 * 2**20))
        (ROOT / 'evidence' / 'download_log.json').write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding='utf-8')

if __name__ == '__main__':
    main()
