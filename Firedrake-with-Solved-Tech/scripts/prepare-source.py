"""Download or verify the pinned Firedrake source archive; refuse unsafe extraction."""
import argparse,hashlib,json,tarfile,urllib.request
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
p=argparse.ArgumentParser(description=__doc__)
p.add_argument('--archive',type=Path)
p.add_argument('--output',type=Path,required=True)
args=p.parse_args();lock=json.loads((ROOT/'upstream.lock.json').read_text(encoding='utf-8'))
archive=args.archive or ROOT/'work/firedrake-2026.10.0.tar.gz'
if not archive.exists():
    if args.archive:raise FileNotFoundError(archive)
    archive.parent.mkdir(parents=True,exist_ok=True)
    with urllib.request.urlopen(lock['archive_url'],timeout=120) as src,archive.open('xb') as dst:
        import shutil
        shutil.copyfileobj(src,dst)
if hashlib.sha256(archive.read_bytes()).hexdigest()!=lock['archive_sha256']:
    raise RuntimeError('Firedrake archive checksum mismatch')
if args.output.exists():raise FileExistsError(args.output)
with tarfile.open(archive,'r:gz') as tar:
    for member in tar.getmembers():
        path=Path(member.name)
        if path.is_absolute() or '..' in path.parts or member.isdev():
            raise ValueError('Unsafe archive member: '+member.name)
    tar.extractall(args.output,filter='data')
print('Verified and extracted Firedrake source to',args.output)
