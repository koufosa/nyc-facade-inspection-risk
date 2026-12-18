"""Regression check for multiline CSV records in paginated downloads."""

import csv
from unittest.mock import patch

import config
from src import download_data


def test_paginated_csv_preserves_quoted_newlines(tmp_path):
    pages = iter([
        'bin,note\n101,"first\nline"\n102,second\n',
        'bin,note\n103,third\n',
        'bin,note\n',
    ])
    with patch.object(config, "RAW_DIR", tmp_path), \
         patch.object(config, "PAGE_SIZE", 2), \
         patch.dict(config.DATASETS, {"fixture": {"id": "fixture", "select": None, "optional": []}}), \
         patch.object(download_data, "_fetch", side_effect=lambda url: next(pages)) as fetch:
        download_data.download("fixture")

    with (tmp_path / "fixture.csv").open(newline="", encoding="utf-8") as f:
        assert list(csv.DictReader(f)) == [
            {"bin": "101", "note": "first\nline"},
            {"bin": "102", "note": "second"},
            {"bin": "103", "note": "third"},
        ]
    assert fetch.call_count == 3
