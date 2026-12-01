"""Archive the reviewed project without caches, tools or draft results."""
import hashlib,json,zipfile
from pathlib import Path

root=Path(__file__).resolve().parents[1]
assert (root/'results/submission_checks.json').is_file(), 'Run check_submission.py first'
folders={'checkpoints','data','docs','quartus','reference','results','rtl','scripts','software','tb','vectors'}
top_files={'.gitignore','.gitattributes','README.md','config.json','requirements-model.txt','requirements-docs.txt'}
files=[]
for path in sorted(root.rglob('*')):
    rel=path.relative_to(root)
    if not path.is_file() or path.is_symlink():continue
    if rel.parts[0] not in folders and str(rel) not in top_files:continue
    if any(part in {'__pycache__','db','incremental_db','output_files','model_preview'} for part in rel.parts):continue
    if path.suffix in {'.pyc','.vcd'} or 'draft' in path.name:continue
    if str(rel)=='results/artifact_manifest.json':continue
    files.append(path)
manifest={str(p.relative_to(root)):{'bytes':p.stat().st_size,'sha256':hashlib.sha256(p.read_bytes()).hexdigest()} for p in files}
manifest_path=root/'results/artifact_manifest.json'
manifest_path.write_text(json.dumps(manifest,indent=2)+'\n')
files.append(manifest_path)
archive=root.parent/'ECE284_Zanyi_Wang_project.zip'
with zipfile.ZipFile(archive,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=6) as z:
    for path in files:z.write(path,'ece284-project/'+str(path.relative_to(root)))
with zipfile.ZipFile(archive) as z:assert z.testzip() is None
digest=hashlib.sha256(archive.read_bytes()).hexdigest()
archive.with_suffix('.zip.sha256').write_text(digest+'  '+archive.name+'\n')
print(json.dumps({'archive':str(archive),'files':len(files),'bytes':archive.stat().st_size,'sha256':digest},indent=2))
