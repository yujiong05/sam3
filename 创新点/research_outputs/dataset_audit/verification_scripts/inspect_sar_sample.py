"""Check one complete official video archive and frame-indexed semantic masks."""
import hashlib
import io
import json
from pathlib import Path
import zipfile
import cv2
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]

def main():
    source = ROOT/'downloads'/'SAR-RARP50__video_34.zip'
    dest = ROOT/'samples'/'SAR-RARP50_video34'
    dest.mkdir(parents=True,exist_ok=True)
    result = {'source':str(source.relative_to(ROOT)),'errors':[]}
    with zipfile.ZipFile(source) as archive:
        result['bad_crc_member'] = archive.testzip()
        names = sorted(n for n in archive.namelist() if n.startswith('segmentation/') and n.endswith('.png'))
        indices = [int(Path(n).stem) for n in names]
        result['mask_count'] = len(names)
        result['mask_frame_indices'] = indices
        result['mask_intervals'] = sorted(set(b-a for a,b in zip(indices[:-1],indices[1:])))
        result['mask_values'] = set()
        for name in names:
            im = Image.open(io.BytesIO(archive.read(name)));im.load()
            result['mask_values'].update(map(int,np.unique(np.asarray(im))))
        result['mask_values'] = sorted(result['mask_values'])
        video_path = dest/'video_left.avi'
        if not video_path.exists():
            video_path.write_bytes(archive.read('video_left.avi'))
        capture = cv2.VideoCapture(str(video_path))
        result.update(fps=capture.get(cv2.CAP_PROP_FPS),video_frames=int(capture.get(cv2.CAP_PROP_FRAME_COUNT)),
            video_width=int(capture.get(cv2.CAP_PROP_FRAME_WIDTH)),video_height=int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT)))
        result['duration_seconds'] = result['video_frames']/result['fps']
        result['sample_pairs'] = []
        for index in [0,len(names)//2,len(names)-1]:
            frame_index = indices[index]
            capture.set(cv2.CAP_PROP_POS_FRAMES,frame_index)
            ok, frame = capture.read()
            if not ok:
                result['errors'].append(f'frame {frame_index} unreadable')
                continue
            mask = Image.open(io.BytesIO(archive.read(names[index])));mask.load()
            result['sample_pairs'].append({'frame_index':frame_index,'rgb_size':frame.shape[1::-1],
                                          'mask_size':mask.size,'matches':frame.shape[1::-1]==mask.size})
            cv2.imwrite(str(dest/f'{frame_index:09d}.jpg'),frame)
            mask.save(dest/f'{frame_index:09d}_mask.png')
        capture.release()
        # Sequential read verifies actual video decode rather than relying on the AVI header alone.
        capture = cv2.VideoCapture(str(video_path))
        decoded = 0
        while True:
            ok,_ = capture.read()
            if not ok:
                break
            decoded += 1
        capture.release()
        result['sequentially_decoded_frames'] = decoded
    (ROOT/'evidence'/'sar_sample_checks.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
    print(json.dumps(result),flush=True)

if __name__ == '__main__':
    main()
