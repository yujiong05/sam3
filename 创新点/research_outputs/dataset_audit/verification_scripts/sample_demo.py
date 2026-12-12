"""Fetch only selected public demo ZIP members when a full transfer is unreliable."""
import io
import json
from pathlib import Path
import zipfile
from PIL import Image
from probe_archives import RangeReader

ROOT = Path(__file__).resolve().parents[1]

def main():
    url = 'https://huggingface.co/datasets/HeverLaw/SurgSLOT-demo/resolve/main/VOS-Endovis_demo.zip'
    reader = RangeReader(url,591625380)
    result = {'url':url,'full_download':False,'sample_files':[]}
    try:
        with zipfile.ZipFile(reader) as archive:
            result['members'] = [{'name':x.filename,'size':x.file_size} for x in archive.infolist()]
            groups = {}
            for name in archive.namelist():
                if name.endswith(('.jpg','.png','.jpeg')) and not name.startswith('__MACOSX'):
                    groups.setdefault(str(Path(name).parent),[]).append(name)
            result['image_groups'] = {k:len(v) for k,v in groups.items()}
            for folder,names in groups.items():
                names.sort()
                for index in sorted(set([0,len(names)//2,len(names)-1])):
                    name = names[index]
                    content = archive.read(name)
                    image = Image.open(io.BytesIO(content)); image.load()
                    dest = ROOT/'samples'/'SurgSLOT-demo'/name
                    dest.parent.mkdir(parents=True,exist_ok=True)
                    dest.write_bytes(content)
                    result['sample_files'].append({'name':name,'size':image.size,'mode':image.mode,
                        'local':str(dest.relative_to(ROOT))})
    except Exception as error:
        result['error'] = str(error)
    result['transferred_bytes'] = reader.transferred
    (ROOT/'evidence'/'demo_sample_checks.json').write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8')
    print({k:v for k,v in result.items()if k!='members'})

if __name__ == '__main__':
    main()
