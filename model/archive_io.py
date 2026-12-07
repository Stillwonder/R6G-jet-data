"""Named read-only access to consolidated model datasets.

Original file identities remain in archive/index.json. No pickle is used.
"""
from pathlib import Path
import base64,json,hashlib
import numpy as np

MODEL=Path(__file__).resolve().parent

def _index(model):return json.loads((Path(model)/'archive/index.json').read_text(encoding='utf-8'))

def load_npz(relative_path,model=MODEL):
    entry=_index(model)['files'][str(relative_path).replace('\\','/')]
    assert entry['type']=='npz'
    with np.load(Path(model)/'archive/arrays.npz',allow_pickle=False) as z:
        return {name:z[ref['key']].copy() for name,ref in entry['arrays'].items()}

def load_text(relative_path,model=MODEL):
    entry=_index(model)['files'][str(relative_path).replace('\\','/')]
    assert entry['type']=='text'
    record=json.loads((Path(model)/'archive/records.json').read_text(encoding='utf-8'))[entry['record_key']]
    return base64.b64decode(record['bytes_base64']).decode('utf-8-sig')

def load_json(relative_path,model=MODEL):return json.loads(load_text(relative_path,model))

def materialize(destination,model=MODEL):
    """Restore archived data into a new working directory for original drivers."""
    destination=Path(destination).resolve();index=_index(model);destination.mkdir(parents=True,exist_ok=True)
    records=json.loads((Path(model)/'archive/records.json').read_text(encoding='utf-8'))
    with np.load(Path(model)/'archive/arrays.npz',allow_pickle=False) as z:
        for rel,entry in index['files'].items():
            p=(destination/rel).resolve()
            if destination not in p.parents:raise ValueError('Archive path escapes working directory')
            if p.exists():raise FileExistsError(p)
            p.parent.mkdir(parents=True,exist_ok=True)
            if entry['type']=='npz':np.savez_compressed(p,**{name:z[r['key']] for name,r in entry['arrays'].items()})
            else:p.write_bytes(base64.b64decode(records[entry['record_key']]['bytes_base64']))
    return destination

def verify(model=MODEL):
    index=_index(model);n=0
    with np.load(Path(model)/'archive/arrays.npz',allow_pickle=False) as z:
        for rel,entry in index['files'].items():
            if entry['type']!='npz':continue
            for name,ref in entry['arrays'].items():
                a=z[ref['key']];assert a.dtype.str==ref['dtype'] and list(a.shape)==ref['shape']
                assert hashlib.sha256(a.tobytes(order='C')).hexdigest()==ref['data_sha256'],(rel,name)
                n+=1
    records=json.loads((Path(model)/'archive/records.json').read_text(encoding='utf-8'))
    for rel,entry in index['files'].items():
        if entry['type']=='text':assert hashlib.sha256(base64.b64decode(records[entry['record_key']]['bytes_base64'])).hexdigest()==entry['original_sha256'],rel
    return dict(original_files=len(index['files']),original_npz_files=sum(e['type']=='npz' for e in index['files'].values()),array_references_verified=n,unique_arrays=len(index['unique_arrays']),lossless_array_values_and_text=True)
