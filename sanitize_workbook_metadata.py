"""Sanitize English metadata in an aggregate XLSX workbook.

This helper is intended only for aggregate, publication-safe workbooks. It does
not remove protected health information from cell contents. Do not use it as a
substitute for data de-identification.
"""
from __future__ import annotations

import argparse
import re
from pathlib import Path

import openpyxl

CJK_RE = re.compile(r"[\u3400-\u4dbf\u4e00-\u9fff]")


def sanitize_workbook_metadata(input_path: Path, output_path: Path) -> None:
    wb = openpyxl.load_workbook(input_path)
    wb.properties.title = "RouteA Validation Results"
    wb.properties.subject = "Respiratory EHR Phenotyping Validation"
    wb.properties.creator = "RouteA Study Team"
    wb.properties.last_modified_by = "RouteA Study Team"
    wb.properties.keywords = "EHR, phenotyping, asthma, COPD, validation"
    wb.properties.description = (
        "Aggregate validation results without individual identifiers or source-note excerpts"
    )
    wb.properties.category = "Research data"
    wb.properties.language = "en-US"

    used_titles: set[str] = set()
    for index, sheet in enumerate(wb.worksheets, start=1):
        title = sheet.title
        if any(ord(char) > 127 for char in title):
            title = f"Sheet_{index}"
        base = title[:31] or f"Sheet_{index}"
        title = base
        suffix = 1
        while title in used_titles:
            suffix += 1
            title = f"{base[:28]}_{suffix}"
        sheet.title = title
        used_titles.add(title)

        for row in sheet.iter_rows():
            for cell in row:
                if cell.comment and CJK_RE.search(cell.comment.text or ""):
                    cell.comment = None

    output_path.parent.mkdir(parents=True, exist_ok=True)
    wb.save(output_path)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("input", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    sanitize_workbook_metadata(args.input, args.output)
    print(f"Cleaned workbook saved to {args.output}")


if __name__ == "__main__":
    main()
