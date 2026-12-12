"""Decode published data, preserve label indices, and measure candidate gaps."""
from pathlib import Path
from collections import Counter, defaultdict
import io
import json
import zipfile
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]

def gaps(visible):
    present = np.flatnonzero(visible)
    return [{'after_index': int(a), 'before_index': int(b), 'missing_samples': int(b-a-1)}
            for a, b in zip(present[:-1], present[1:]) if b-a > 1]

def inspect_ref(path):
    result = {'file': path.name, 'sequences': [], 'errors': []}
    with zipfile.ZipFile(path) as archive:
        result['bad_crc_member'] = archive.testzip()
        groups = defaultdict(list)
        for name in archive.namelist():
            if '/Annotations/' in name and name.endswith('.png'):
                parts = name.split('/')
                if parts[-4] in ('train', 'valid'):
                    groups[(parts[-4], parts[-2])].append(name)
        meta_name = next(n for n in archive.namelist() if n.endswith('valid/meta_expressions.json'))
        metadata = json.loads(archive.read(meta_name))['videos']
        for (split, seq), names in sorted(groups.items()):
            names.sort(key=lambda n: int(Path(n).stem))
            counts = []
            sizes = Counter()
            for name in names:
                try:
                    image = Image.open(io.BytesIO(archive.read(name)))
                    image.load()
                    sizes[str(image.size)] += 1
                    values, amounts = np.unique(np.asarray(image), return_counts=True)
                    counts.append(dict(zip(map(int, values), map(int, amounts))))
                except Exception as error:
                    result['errors'].append({'file': name, 'error': str(error)})
            row = {'split': split, 'sequence': seq, 'frames': len(names), 'sizes': dict(sizes),
                   'frame_numbers': [int(Path(n).stem) for n in names],
                   'label_values': sorted(set().union(*(c.keys() for c in counts)))}
            row['missing_numeric_frames'] = sorted(set(range(min(row['frame_numbers']), max(row['frame_numbers'])+1))-set(row['frame_numbers']))
            if split == 'valid':
                meta = metadata[seq]
                declared = list(map(int, meta['frames']))
                row['metadata_order_sorted'] = declared == sorted(declared)
                row['metadata_mask_set_matches'] = set(declared) == set(row['frame_numbers'])
                row['expressions'] = meta['expressions']
                row['objects'] = {}
                for expr in meta['expressions'].values():
                    identity = int(expr['obj_id'])
                    vis = [c.get(identity, 0)>0 for c in counts]
                    row['objects'][str(identity)] = {'visible_frames': sum(vis), 'candidate_gaps': gaps(vis)}
                row['co_visible_pairs'] = {f'{a},{b}': sum(c.get(int(a),0)>0 and c.get(int(b),0)>0 for c in counts)
                    for a in row['objects'] for b in row['objects'] if int(a)<int(b)}
            result['sequences'].append(row)
    return result

def inspect_demo(path):
    result = {'file': path.name, 'groups': {}, 'errors': [], 'paired_checks': []}
    with zipfile.ZipFile(path) as archive:
        result['bad_crc_member'] = archive.testzip()
        groups = defaultdict(list)
        for name in archive.namelist():
            if name.lower().endswith(('.png','.jpg','.jpeg')) and not name.startswith('__MACOSX'):
                groups[str(Path(name).parent)].append(name)
        for folder, names in sorted(groups.items()):
            sizes = Counter()
            modes = Counter()
            for name in names:
                try:
                    image = Image.open(io.BytesIO(archive.read(name)))
                    image.load()
                    sizes[str(image.size)] += 1
                    modes[image.mode] += 1
                except Exception as error:
                    result['errors'].append({'file':name,'error':str(error)})
            result['groups'][folder] = {'files':len(names), 'sizes':dict(sizes), 'modes':dict(modes),
                'first_names':sorted(names)[:2], 'last_names':sorted(names)[-2:]}
        result['all_members'] = archive.namelist()
    return result

def main():
    results = {}
    for path in (ROOT/'downloads').glob('Ref-*.zip'):
        results[path.stem] = inspect_ref(path)
    for path in (ROOT/'downloads').glob('SurgSLOT*.zip'):
        results[path.stem] = inspect_demo(path)
    (ROOT/'evidence'/'annotation_checks.json').write_text(json.dumps(results,ensure_ascii=False,indent=2),encoding='utf-8')
    for key,value in results.items():
        print(key,'errors',len(value['errors']))
        if 'sequences' in value:
            print([(r['split'],r['sequence'],r['frames'],r.get('metadata_order_sorted')) for r in value['sequences']])
        else:
            print(value['groups'])

if __name__ == '__main__':
    main()
