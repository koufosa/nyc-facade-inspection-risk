# Course      : CS 513 - Data Mining & Machine Learning
# Project contact: Sneh Nada (student ID not supplied)
# Purpose     : Download the three raw files from NYC Open Data into data/raw/.
#               Usage:  python -m src.download_data            (all three)
#                       python -m src.download_data facades    (just one)
#

import csv
import io
import os
import sys
import time
import urllib.error
import urllib.parse
import urllib.request

import config


def _page_url(dataset_id, columns, offset):
    params = {"$limit": config.PAGE_SIZE, "$offset": offset, "$order": ":id"}
    if columns:
        params["$select"] = ",".join(columns)
    return f"{config.SOCRATA_BASE}/{dataset_id}.csv?{urllib.parse.urlencode(params)}"


def _fetch(url, tries=4):
    """Return the response body as text, retrying on temporary failures."""
    for attempt in range(1, tries + 1):
        try:
            with urllib.request.urlopen(url, timeout=120) as resp:
                return resp.read().decode("utf-8")
        except urllib.error.HTTPError as err:
            if err.code == 400:
                raise  # bad column name: the caller handles it
            if attempt == tries:
                raise
        except urllib.error.URLError:
            if attempt == tries:
                raise
        time.sleep(5 * attempt)


def download(name):
    spec = config.DATASETS[name]
    out_path = config.RAW_DIR / f"{name}.csv"
    config.RAW_DIR.mkdir(parents=True, exist_ok=True)

    columns = (spec["select"] or []) + spec["optional"] if spec["select"] else None
    offset, rows = 0, 0
    temp_path = out_path.with_suffix(".csv.partial")
    with open(temp_path, "w", encoding="utf-8", newline="") as out:
        writer = csv.writer(out)
        expected_header = None
        while True:
            try:
                text = _fetch(_page_url(spec["id"], columns, offset))
            except urllib.error.HTTPError as err:
                if err.code == 400 and offset == 0 and columns:
                    detail = err.read().decode("utf-8", "replace")[:400]
                    print(f"  The server rejected a column name for '{name}':\n  {detail}")
                    if spec["optional"] and columns != spec["select"]:
                        print("  Retrying without the optional columns.")
                        columns = spec["select"]
                        continue
                    print("  Fix DATASETS in config.py, or set its 'select' to None "
                          "to download every column.")
                raise
            records = csv.reader(io.StringIO(text, newline=""))
            header = next(records, None)
            if header is None:
                raise ValueError(f"Empty response for {name} at offset {offset}")
            if expected_header is None:
                expected_header = header
                writer.writerow(header)
            elif header != expected_header:
                raise ValueError(f"Column names changed during {name} download")
            page = list(records)
            if not page:
                break
            writer.writerows(page)
            got = len(page)
            rows += got
            print(f"  {name}: about {rows:,} rows so far")
            # Count parsed CSV records, not physical lines (quoted fields can
            # contain newlines). Stop only when the API returns no rows.
            offset += config.PAGE_SIZE
    os.replace(temp_path, out_path)
    print(f"Saved {out_path}")


def main(argv):
    names = argv or list(config.DATASETS)
    for name in names:
        if name not in config.DATASETS:
            sys.exit(f"Unknown dataset '{name}'. Choose from: {', '.join(config.DATASETS)}")
        print(f"Downloading {name} ...")
        download(name)


if __name__ == "__main__":
    main(sys.argv[1:])

