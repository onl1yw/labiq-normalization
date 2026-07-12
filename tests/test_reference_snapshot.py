import csv
import hashlib
import io
import zipfile
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
ARCHIVE = ROOT / "external/fsli/fsli_3.64_csv.zip"
CSV_NAME = "1.2.643.5.1.13.13.11.1080_3.64.csv"


def test_bundled_fsli_364_snapshot_is_complete_and_versioned() -> None:
    assert hashlib.sha256(ARCHIVE.read_bytes()).hexdigest() == (
        "fb803d558272adebafbe5a2a48e9840964d09b45529832eae75b320999d48303"
    )

    with zipfile.ZipFile(ARCHIVE) as bundle:
        assert bundle.namelist() == [CSV_NAME]
        payload = bundle.read(CSV_NAME)

    assert hashlib.sha256(payload).hexdigest() == (
        "5bcfbb8652f06e2e9aa434e25cc068df08c0c12e6c9fd5ef24e19f511972f027"
    )
    rows = list(csv.DictReader(io.StringIO(payload.decode("utf-8-sig")), delimiter=";"))
    assert len(rows) == 20_727
    assert sum(row["TESTSTATUS"].strip() == "Актуальный" for row in rows) == 20_586
