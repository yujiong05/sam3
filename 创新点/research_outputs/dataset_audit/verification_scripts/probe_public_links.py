"""Probe public download headers with a 64-byte budget per endpoint."""
import concurrent.futures
import json
from pathlib import Path
import requests

ROOT=Path(__file__).resolve().parents[1]
URLS={
 'endoscapes_zip':'https://s3.unistra.fr/camma_public/datasets/endoscapes/endoscapes.zip',
 'cholect50_challenge_val':'https://s3.unistra.fr/camma_public/datasets/cholect50/CholecT50-Challenge-Validation.zip',
 'cholecseg8k_zip':'https://www.kaggle.com/api/v1/datasets/download/newslab/cholecseg8k',
}

def probe(item):
    name,url=item
    result={'name':name,'url':url}
    try:
        with requests.get(url,headers={'Range':'bytes=0-63'},stream=True,timeout=(15,25)) as response:
            result.update(status=response.status_code,content_range=response.headers.get('Content-Range'),
                content_type=response.headers.get('Content-Type'),content_length=response.headers.get('Content-Length'))
            result['first64_hex']=next(response.iter_content(64),b'').hex()
    except Exception as error:
        result['error']=str(error)
    return result

def main():
    with concurrent.futures.ThreadPoolExecutor(max_workers=3) as pool:
        results=list(pool.map(probe,URLS.items()))
    (ROOT/'evidence'/'public_download_probes.json').write_text(json.dumps(results,indent=2),encoding='utf-8')
    print(json.dumps(results),flush=True)

if __name__=='__main__':
    main()
