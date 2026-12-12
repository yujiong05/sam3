"""Compare downloaded demo masks with independently released Ref labels."""
import io
import json
from pathlib import Path
import zipfile
import numpy as np
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[1]

def main():
    results = []
    tiles = []
    for year,sequence in [(17,'seq_5'),(18,'seq_2')]:
        base=ROOT/'samples'/'SurgSLOT-demo'/f'VOS-Endovis{year}_demo'/'test'
        with zipfile.ZipFile(ROOT/'downloads'/f'Ref-EndoVis{year}__Ref-Endovis{year}.zip') as archive:
            for rgb_path in sorted((base/'images'/sequence).glob('*.png')):
                mask_path=base/'masks'/sequence/rgb_path.name
                if not mask_path.exists():
                    continue
                rgb=Image.open(rgb_path).convert('RGB');rgb.load()
                mask=Image.open(mask_path);mask.load()
                ref_name=f'Ref-Endovis{year}/valid/Annotations/{sequence}/{rgb_path.name}'
                ref=Image.open(io.BytesIO(archive.read(ref_name)));ref.load()
                a,b=np.asarray(mask),np.asarray(ref)
                equal_size=rgb.size==mask.size==ref.size
                row={'year':year,'sequence':sequence,'frame':rgb_path.stem,'rgb_size':rgb.size,
                     'demo_mask_size':mask.size,'ref_mask_size':ref.size,'dimensions_match':equal_size,
                     'pixel_exact':bool(equal_size and np.array_equal(a,b)),
                     'demo_labels':np.unique(a).tolist(),'ref_labels':np.unique(b).tolist()}
                if equal_size:
                    row['pixel_agreement']=float((a==b).mean())
                    values=np.unique(b)
                    row['per_ref_label_iou']={str(int(v)):float(np.logical_and(a==v,b==v).sum()/np.logical_or(a==v,b==v).sum()) for v in values if v!=0}
                    color=np.asarray(rgb).copy()
                    palette=np.array([[0,0,0],[245,90,80],[70,210,130],[90,150,250],[240,210,50]],dtype=np.uint8)
                    fg=b>0
                    color[fg]=(0.55*color[fg]+0.45*palette[b[fg]%len(palette)]).astype(np.uint8)
                    tile=Image.fromarray(color);tile.thumbnail((480,384))
                    ImageDraw.Draw(tile).text((5,5),f'EV{year} {sequence} frame {rgb_path.stem}',fill='white')
                    tiles.append(tile)
                results.append(row)
    (ROOT/'evidence'/'cross_package_pairs.json').write_text(json.dumps(results,indent=2),encoding='utf-8')
    if tiles:
        sheet=Image.new('RGB',(960,384*((len(tiles)+1)//2)))
        for index,tile in enumerate(tiles):sheet.paste(tile,((index%2)*480,(index//2)*384))
        sheet.save(ROOT/'evidence'/'sample_overlays.jpg')
    print(json.dumps(results),flush=True)

if __name__=='__main__':
    main()
