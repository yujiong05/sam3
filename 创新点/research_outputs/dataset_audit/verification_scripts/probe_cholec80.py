"""Inspect the official large Cholec80 archive without downloading video payloads."""
import json
from pathlib import Path
import zipfile
from probe_archives import RangeReader

ROOT=Path(__file__).resolve().parents[1]

def main():
    url='https://s3.unistra.fr/camma_public/datasets/cholec80/cholec80.zip'
    reader=RangeReader(url,74916858781)
    result={'url':url,'published_bytes':reader.size,'sample_files':[]}
    try:
        with zipfile.ZipFile(reader) as archive:
            result['members']=[{'name':x.filename,'size':x.file_size}for x in archive.infolist()]
            for item in archive.infolist():
                if item.filename.lower().endswith('.txt') and item.file_size<200000 and len(result['sample_files'])<3:
                    content=archive.read(item)
                    target=ROOT/'samples'/'Cholec80'/item.filename
                    target.parent.mkdir(parents=True,exist_ok=True)
                    target.write_bytes(content)
                    result['sample_files'].append({'name':item.filename,'bytes':len(content)})
    except Exception as error:
        result['error']=str(error)
    result['transferred_bytes']=reader.transferred
    (ROOT/'evidence'/'cholec80_zip_probe.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
    print({k:v for k,v in result.items()if k!='members'})

if __name__=='__main__':
    main()
