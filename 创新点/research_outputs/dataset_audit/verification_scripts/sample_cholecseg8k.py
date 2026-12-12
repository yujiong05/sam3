"""Read a small image/mask group from the official Kaggle archive."""
import io
import json
from pathlib import Path
import zipfile
import numpy as np
from PIL import Image
from probe_archives import RangeReader

ROOT=Path(__file__).resolve().parents[1]

def main():
    url='https://www.kaggle.com/api/v1/datasets/download/newslab/cholecseg8k'
    reader=RangeReader(url,3106240233)
    result={'url':url,'published_bytes':reader.size,'samples':[]}
    try:
        with zipfile.ZipFile(reader) as archive:
            result['members']=[{'name':x.filename,'size':x.file_size}for x in archive.infolist()]
            name=next(n for n in archive.namelist()if n.endswith('_endo.png'))
            prefix=name[:-len('_endo.png')]
            candidates=[n for n in archive.namelist()if n.startswith(prefix+'_endo') and n.endswith('.png')]
            for name in candidates:
                content=archive.read(name)
                image=Image.open(io.BytesIO(content));image.load()
                target=ROOT/'samples'/'CholecSeg8k'/name
                target.parent.mkdir(parents=True,exist_ok=True)
                target.write_bytes(content)
                array=np.asarray(image)
                values=np.unique(array.reshape(-1,array.shape[-1]),axis=0).tolist() if array.ndim==3 else np.unique(array).tolist()
                result['samples'].append({'name':name,'mode':image.mode,'size':image.size,
                    'unique_value_count':len(values),'values_if_small':values if len(values)<=50 else None})
    except Exception as error:
        result['error']=str(error)
    result['transferred_bytes']=reader.transferred
    (ROOT/'evidence'/'cholecseg8k_sample.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
    print({k:v for k,v in result.items()if k!='members'},flush=True)

if __name__=='__main__':
    main()
