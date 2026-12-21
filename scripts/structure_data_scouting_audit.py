#!/usr/bin/env python3
"""Read-only metadata audit for the bounded structure/data scouting pass.

Fetches only Zenodo public API record metadata for the listed records. It does
not download or extract any archive, fit a model, or write raw data into the
repository.

    python scripts/structure_data_scouting_audit.py \
        --out results/structure-data-scouting/audit.json
"""
from __future__ import annotations

import argparse
import hashlib
import html
import json
import pathlib
import platform
import re
import sys
import time
import urllib.request

ZENODO_IDS = [18005906, 23678937, 24839510, 22020127, 23894833, 20986896]
API = "https://zenodo.org/api/records/{id}"


def fetch(url: str) -> tuple[bytes, int]:
    req = urllib.request.Request(url, headers={"User-Agent": "tabpfn-reserving-scouting-audit/1.0"})
    with urllib.request.urlopen(req, timeout=60) as resp:
        return resp.read(), int(resp.status)


def plain_text(value: str) -> str:
    text = re.sub(r"<[^>]+>", " ", value or "")
    text = html.unescape(text)
    return re.sub(r"\s+", " ", text).strip()


def record_metadata(record_id: int) -> dict:
    url = API.format(id=record_id)
    raw, status = fetch(url)
    data = json.loads(raw.decode("utf-8"))
    md = data.get("metadata", {})
    files = []
    for f in data.get("files", []):
        files.append({
            "key": f.get("key"),
            "size": f.get("size"),
            "checksum": f.get("checksum"),
            "mimetype": f.get("mimetype"),
            "download_link": (f.get("links") or {}).get("self"),
        })
    license_value = md.get("license")
    if isinstance(license_value, dict):
        license_value = license_value.get("id") or license_value
    desc = plain_text(md.get("description") or "")
    return {
        "record_id": int(record_id),
        "zenodo_url": f"https://zenodo.org/records/{record_id}",
        "api_url": url,
        "http_status": status,
        "api_response_sha256": hashlib.sha256(raw).hexdigest(),
        "doi": data.get("doi"),
        "title": md.get("title"),
        "publication_date": md.get("publication_date"),
        "license": license_value,
        "access_right": md.get("access_right"),
        "resource_type": md.get("resource_type"),
        "creators": [c.get("name") for c in md.get("creators", [])],
        "keywords": md.get("keywords"),
        "description_text_excerpt": desc[:1600],
        "description_length_chars": len(desc),
        "files": files,
        "file_count": len(files),
        "archive_contents_inspected": False,
        "metadata_only": True,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=pathlib.Path, required=True)
    args = ap.parse_args()
    started = time.time()
    records = [record_metadata(i) for i in ZENODO_IDS]
    out = {
        "study": "structure/data scouting metadata audit (Zenodo public API only)",
        "status": "read-only metadata audit; no archive downloaded or extracted; no model fit; no raw data committed",
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "environment": {
            "python": platform.python_version(),
            "script": "scripts/structure_data_scouting_audit.py",
        },
        "method": "Zenodo /api/records/{id} metadata endpoints only. File names, sizes, checksums, licences and "
                  "description excerpts are recorded. Archive contents and schemas were not inspected.",
        "record_ids": ZENODO_IDS,
        "records": records,
        "elapsed_s": time.time() - started,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(out, indent=2) + "\n")
    print(f"wrote {args.out} ({len(records)} records) in {out['elapsed_s']:.1f}s")
    for r in records:
        print(r["record_id"], "|", r["publication_date"], "|", r["license"], "|", r["title"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
