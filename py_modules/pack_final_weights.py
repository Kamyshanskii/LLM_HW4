"""Create the minimal inference archive from the saved light ZIP; no GPU or external dependencies."""
import argparse
import hashlib
import json
from pathlib import Path, PurePosixPath
from zipfile import ZipFile, ZIP_DEFLATED

EXPECTED = json.loads((Path(__file__).resolve().parents[1]/"results/expected_weights.json").read_text())

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("backup", type=Path, help="HW4_main_final_light.zip")
    parser.add_argument("--output", type=Path, default=Path("HW4_weights.zip"))
    a = parser.parse_args()
    if a.output.exists():
        raise FileExistsError(f"Choose a new output: {a.output}")
    with ZipFile(a.backup) as z:
        selected = {}
        for model, files in EXPECTED.items():
            for filename, expected in files.items():
                suffix = ("runs", "main", model, "adapter", filename)
                names = [name for name in z.namelist()
                         if PurePosixPath(name).parts[-len(suffix):] == suffix]
                if len(names) != 1:
                    raise RuntimeError(f"Expected one saved adapter file: {suffix}, found {len(names)}")
                raw = z.read(names[0])
                actual = hashlib.sha256(raw).hexdigest()
                if actual != expected:
                    raise RuntimeError(f"Wrong adapter version: {names[0]} ({actual})")
                selected[f"weights/{model}/adapter/{filename}"] = raw
                print(f"Verified: {model}/{filename}")
    a.output.parent.mkdir(parents=True, exist_ok=True)
    tmp = a.output.with_suffix(".zip.tmp")
    try:
        with ZipFile(tmp, "w", ZIP_DEFLATED) as z:
            for name, raw in selected.items():
                z.writestr(name, raw)
        tmp.replace(a.output)
    finally:
        tmp.unlink(missing_ok=True)
    print(f"{a.output}: {a.output.stat().st_size/1024**2:.2f} MiB")

if __name__ == "__main__":
    main()
