"""Export/import private training state without Google Drive."""
import argparse
from pathlib import Path
import zipfile
import shutil
import os

def export(root, archive):
    root, archive=Path(root),Path(archive)
    if not root.is_dir():
        raise FileNotFoundError(root)
    if archive.resolve().is_relative_to(root.resolve()):
        raise ValueError("Archive must be outside run directory")
    archive.parent.mkdir(parents=True,exist_ok=True)
    tmp=archive.with_suffix(archive.suffix+".tmp")
    with zipfile.ZipFile(tmp,"w",compression=zipfile.ZIP_DEFLATED,compresslevel=1) as z:
        for path in sorted(root.rglob("*")):
            if path.is_file() and not path.is_symlink() and not path.name.endswith(".tmp"):
                z.write(path, "runs/main/"+path.relative_to(root).as_posix())
    os.replace(tmp,archive)
    print("Private backup:",archive,archive.stat().st_size,"bytes")

def restore(root,archive):
    root,archive=Path(root),Path(archive)
    if root.exists() and any(root.iterdir()):
        raise RuntimeError("Existing run; refusing to overwrite files")
    stage=root.with_name(root.name+".restore_tmp")
    if stage.exists():
        raise RuntimeError("Remove previous incomplete restore staging directory after inspection")
    with zipfile.ZipFile(archive) as z:
        entries=[]
        seen=set()
        for e in z.infolist():
            if e.is_dir(): continue
            if not e.filename.startswith("runs/main/"):
                raise ValueError("Not a main-run backup")
            rel=Path(e.filename).relative_to("runs/main")
            dest=(stage/rel).resolve()
            if not dest.is_relative_to(stage.resolve()) or dest in seen:
                raise ValueError("Unsafe or duplicate archive path")
            seen.add(dest); entries.append((e,dest))
        if not entries: raise ValueError("Empty backup")
        stage.mkdir(parents=True)
        for e,dest in entries:
            dest.parent.mkdir(parents=True,exist_ok=True)
            with z.open(e) as src, dest.open("wb") as dst:
                shutil.copyfileobj(src,dst)
    if root.exists(): root.rmdir()
    stage.rename(root)
    print("Restored:",root)

def main():
    p=argparse.ArgumentParser()
    p.add_argument("mode",choices=("export","restore"))
    p.add_argument("--run",default="runs/main")
    p.add_argument("--archive",required=True)
    a=p.parse_args()
    (export if a.mode=="export" else restore)(a.run,a.archive)
if __name__=="__main__":
    main()
