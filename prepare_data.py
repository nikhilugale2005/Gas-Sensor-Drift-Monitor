"""Stage the official dataset and audit every source row."""
import json
import math
import re
import shutil
from pathlib import Path
from urllib.request import urlretrieve
from zipfile import ZipFile

import pandas as pd

ROOT = Path(__file__).resolve().parent
RAW = ROOT / "data" / "raw"
ARTIFACTS = ROOT / "artifacts"
URL = ("https://archive.ics.uci.edu/static/public/270/"
       "gas+sensor+array+drift+dataset+at+different+concentrations.zip")
GASES = dict(enumerate(("Ethanol", "Ethylene", "Ammonia", "Acetaldehyde",
                        "Acetone", "Toluene"), 1))
FEATURES = [f"feature_{index}" for index in range(1, 129)]
BATCH_FILE = re.compile(r"batch(10|[1-9])\.dat")
UCI_RANGES = {1: (10, 600), 2: (10, 300), 3: (50, 1000),
              4: (5, 500), 5: (12, 1000), 6: (10, 100)}
EXPECTED = [
    [83, 30, 70, 98, 90, 74], [100, 109, 532, 334, 164, 5],
    [216, 240, 275, 490, 365, 0], [12, 30, 12, 43, 64, 0],
    [20, 46, 63, 40, 28, 0], [110, 29, 606, 574, 514, 467],
    [360, 744, 630, 662, 649, 568], [40, 33, 143, 30, 30, 18],
    [100, 75, 78, 55, 61, 101], [600, 600, 600, 600, 600, 600],
]


def stage_raw():
    RAW.mkdir(parents=True, exist_ok=True)
    expected = [f"batch{number}.dat" for number in range(1, 11)]
    for name in expected:
        source = ROOT / "data" / name
        if source.is_file() and not (RAW / name).exists():
            shutil.copyfile(source, RAW / name)
    missing = {name for name in expected if not (RAW / name).is_file()}
    if not missing:
        return
    archive = ROOT / "uci-gas-sensor-drift.zip"
    if not archive.is_file():
        temporary = archive.with_suffix(".download")
        urlretrieve(URL, temporary)
        temporary.replace(archive)
    with ZipFile(archive) as zipped:
        for member in zipped.infolist():
            name = Path(member.filename).name
            if name in missing and not member.is_dir():
                with zipped.open(member) as source, (RAW / name).open("xb") as target:
                    shutil.copyfileobj(source, target)
                missing.remove(name)
    if missing:
        raise ValueError(f"Official archive missing batch files: {sorted(missing)}")


def parse_row(line):
    target, *pairs = line.split()
    gas_text, concentration_text = target.split(";")
    gas, concentration = int(gas_text), float(concentration_text)
    if gas not in GASES or not math.isfinite(concentration) or concentration < 0:
        raise ValueError("invalid gas ID or concentration")
    features = {}
    for pair in pairs:
        index_text, value_text = pair.split(":")
        index, value = int(index_text), float(value_text)
        if not 1 <= index <= 128 or index in features or not math.isfinite(value):
            raise ValueError(f"invalid, duplicate or nonfinite feature at index {index}")
        features[index] = value
    if len(features) != 128:
        raise ValueError(f"expected 128 feature indices, found {len(features)}")
    return gas, concentration, [features[index] for index in range(1, 129)]


def load_and_audit():
    records, invalid, discrepancies, coverage = [], [], [], []
    paths = {int(match[1]): path for path in RAW.iterdir()
             if path.is_file() and (match := BATCH_FILE.fullmatch(path.name))}
    for batch, path in sorted(paths.items()):
        with path.open(encoding="utf-8") as source:
            for row_number, line in enumerate(source, 1):
                try:
                    gas, concentration, features = parse_row(line)
                except ValueError as error:
                    invalid.append({"file": path.name, "row": row_number, "error": str(error)})
                    continue
                records.append([batch, row_number, gas, concentration, *features])
    data = pd.DataFrame(records, columns=["batch", "source_row", "gas_id",
                                         "concentration_ppmv", *FEATURES])
    for batch, expected in enumerate(EXPECTED, 1):
        for gas, name in GASES.items():
            values = data.loc[(data.batch == batch) & (data.gas_id == gas), "concentration_ppmv"]
            coverage.append({"batch": batch, "gas": name, "count": len(values),
                             "min_ppmv": float(values.min()) if len(values) else None,
                             "max_ppmv": float(values.max()) if len(values) else None})
            if len(values) != expected[gas - 1]:
                discrepancies.append(
                    f"Batch {batch}, {name}: {len(values)} valid rows; UCI lists {expected[gas - 1]}.")
    if len(data) != 13910:
        discrepancies.append(f"UCI total: 13910; parsed: {len(data)}.")
    ranges = []
    for gas, name in GASES.items():
        values = data.loc[data.gas_id == gas, "concentration_ppmv"]
        observed = [float(values.min()), float(values.max())] if len(values) else None
        documented = list(UCI_RANGES[gas])
        ranges.append({"gas": name, "observed_ppmv": observed, "uci_summary_ppmv": documented})
        if observed != documented:
            discrepancies.append(f"{name} range: observed {observed} ppmv; "
                                 f"UCI summary lists {documented} ppmv.")
    audit = {"batches": sorted(paths), "valid_rows": len(data),
             "source_rows": len(data) + len(invalid), "features_per_valid_row": 128,
             "invalid_rows": invalid, "discrepancies": discrepancies,
             "coverage": coverage, "concentration_ranges": ranges}
    ARTIFACTS.mkdir(exist_ok=True)
    (ARTIFACTS / "audit.json").write_text(json.dumps(audit, indent=2), encoding="utf-8")
    print(f"Audited {audit['source_rows']} rows: {len(invalid)} invalid; "
          f"{len(discrepancies)} documentation discrepancies.")
    for discrepancy in discrepancies:
        print(discrepancy)
    if invalid or sorted(paths) != list(range(1, 11)):
        raise ValueError("Dataset audit failed. See artifacts/audit.json for details.")
    return data


if __name__ == "__main__":
    stage_raw()
    load_and_audit()
