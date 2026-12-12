"""Read small members of large public ZIPs using validated anonymous ranges."""
import io
import json
from pathlib import Path
import requests
import zipfile
import argparse
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]

class RangeReader(io.RawIOBase):
    def __init__(self, url, size):
        self.url, self.size, self.position = url, size, 0
        self.transferred = 0

    def seekable(self):
        return True

    def readable(self):
        return True

    def tell(self):
        return self.position

    def seek(self, offset, whence=0):
        self.position = offset if whence == 0 else self.position + offset if whence == 1 else self.size + offset
        if self.position < 0:
            raise ValueError('negative seek')
        return self.position

    def read(self, length=-1):
        end = self.size if length < 0 else min(self.size, self.position + length)
        start = self.position
        if end <= start:
            return b''
        if end - start > 20 * 2**20:
            raise ValueError('single member exceeds sample budget')
        separator = '&' if '?' in self.url else '?'
        url = self.url + separator + f'audit_range={start}-{end}'
        for attempt in range(3):
            try:
                response = requests.get(url, headers={'Range':f'bytes={start}-{end-1}'}, timeout=(15,35))
                response.raise_for_status()
                break
            except requests.RequestException:
                if attempt == 2:
                    raise
        response.raise_for_status()
        if response.status_code != 206 or response.headers.get('Content-Range') != f'bytes {start}-{end-1}/{self.size}':
            raise ValueError('exact public range unavailable')
        if len(response.content) != end-start:
            raise ValueError('range length mismatch')
        self.position = end
        self.transferred += len(response.content)
        return response.content

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--key',default='Task II Raw Data.zip')
    args = parser.parse_args()
    metadata = json.loads((ROOT/'evidence'/'zenodo_18231909.txt').read_text(encoding='utf-8'))
    sample = next(x for x in metadata['files'] if x['key'] == args.key)
    reader = RangeReader(sample['links']['self'],sample['size'])
    result = {'source':sample['links']['self'], 'published_bytes':sample['size']}
    try:
        with zipfile.ZipFile(reader) as archive:
            members = archive.infolist()
            result['members'] = [{'name':x.filename,'size':x.file_size} for x in members]
            result['sample_read'] = []
            candidates = [x for x in members if x.filename.lower().endswith(('.jpg','.png'))]
            # Select by suffix and path first, then sample both image modalities.
            choices = [next((x for x in candidates if x.filename.lower().endswith(ext)),None) for ext in ['.jpg','.png']]
            for item in choices:
                if item is None:
                    continue
                content = archive.read(item)
                image = Image.open(io.BytesIO(content)); image.load()
                dest = ROOT/'samples'/'MIGS'/Path(item.filename).name
                dest.parent.mkdir(parents=True,exist_ok=True)
                dest.write_bytes(content)
                result['sample_read'].append({'name':item.filename,'mode':image.mode,'size':image.size})
    except Exception as error:
        result['error'] = str(error)
    result['bytes_transferred'] = reader.transferred
    output_name = 'migs_zip_probe.json' if args.key == 'Task II Raw Data.zip' else 'migs_video21_probe.json'
    (ROOT/'evidence'/output_name).write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8')
    print({k:v for k,v in result.items() if k!='members'})

if __name__ == '__main__':
    main()
