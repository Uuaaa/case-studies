"""Check package identity and bundled upstream inputs (Python standard library)."""
import hashlib,json
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
manifest=json.loads((ROOT/'source-manifest.json').read_text(encoding='utf-8'))
lock=json.loads((ROOT/'upstream.lock.json').read_text(encoding='utf-8'))
for name,expected in manifest['files'].items():
    p=ROOT/name
    if not p.is_file() or hashlib.sha256(p.read_bytes()).hexdigest()!=expected:
        raise RuntimeError('Published file differs from manifest: '+name)
for name,expected in lock['bundled_upstream_files'].items():
    if hashlib.sha256((ROOT/name).read_bytes()).hexdigest()!=expected:
        raise RuntimeError('Upstream file differs from lock: '+name)
print('Verified',len(manifest['files']),'published files and',len(lock['bundled_upstream_files']),'upstream inputs')
