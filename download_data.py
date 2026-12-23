"""Install the three course datasets from the same archive as the notebook."""
import argparse
import hashlib
import json
import shutil
import tempfile
from pathlib import Path
from urllib.parse import urlencode
from urllib.request import urlopen
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parent
URL = "https://disk.360.yandex.ru/d/n3acP-rbP8QdXQ"
EXPECTED = {
    "data/dev.jsonl": "6e81b459044e220ed198f35a109005287dcd5d8f1b9f67e339e012f072fcabe2",
    "data/test_inputs.jsonl": "4a21b4eb450162769fca6a3ca9d366a3139f14f082785a5410be3b59f680fc08",
    "data/train.jsonl": "580526f3e24eb925a5eeae0211ce9df3a201b21cb924e1f3195b24030736849d",
}

def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, help="Local HW4_data.zip")
    args = parser.parse_args()
    missing = []
    for rel, expected in EXPECTED.items():
        path = ROOT / rel
        if not path.exists():
            missing.append(rel)
        elif not path.is_file() or sha(path) != expected:
            raise RuntimeError(f"Different local dataset version: {path}")
    if not missing:
        print("All three datasets verified.")
        return
    with tempfile.TemporaryDirectory() as folder:
        stage = Path(folder)
        archive = args.archive
        if archive is None:
            archive = stage / "HW4_data.zip"
            endpoint = "https://cloud-api.yandex.net/v1/disk/public/resources/download?"
            with urlopen(endpoint + urlencode({"public_key": URL}), timeout=60) as response:
                href = json.load(response)["href"]
            with urlopen(href, timeout=120) as response, archive.open("wb") as target:
                shutil.copyfileobj(response, target)
        with ZipFile(archive) as z:
            for rel in missing:
                if z.namelist().count(rel) != 1:
                    raise RuntimeError(f"Missing or duplicate entry: {rel}")
                path = stage / rel
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_bytes(z.read(rel))
                if sha(path) != EXPECTED[rel]:
                    raise RuntimeError(f"SHA-256 mismatch: {rel}")
            for rel in missing:
                target = ROOT / rel
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(stage / rel, target)
    print("All three datasets verified.")

if __name__ == "__main__":
    main()
