#!/usr/bin/env python3
"""Read-only audit for docs/discovery-gi-domain-map.md.

Checks references.bib key/DOI/arXiv uniqueness, required new keys declared in the
document's section 7.1 table, and every relative Markdown link in the document.
No network, no model fit, no raw data.
"""
from __future__ import annotations

import argparse
import json
import re
from collections import Counter
from pathlib import Path

REQUIRED_NEW_KEYS = [
    "blierwong2020mlreview",
    "sriram2020dirichlet",
    "avanzi2020evolutionary",
    "fung2020severity",
    "riegel2026calendarprior",
    "defelice2023inflation",
    "creedon2026inflation",
    "pittarello2025apc",
    "nomura2024dynfactor",
    "hamel2026unified",
    "abdelrahman2025markedcox",
    "abdelrahman2025bayesglm",
    "bucher2022microcounts",
    "gabrielli2021individual",
    "okine2022joint",
    "maciak2021infinite",
    "michaelides2023activation",
    "turcotte2026multicoverage",
    "schneider2024hybrid",
    "hage2026hybridbenchmark",
    "kuo2020bmdn",
    "calcetero2025population",
    "buchardt2023multistate",
    "shoun2025tail",
    "griffith2020impliedtail",
    "richman2026gencapecod",
    "ludkovski2022gp",
    "avanzi2023outliers",
    "taylor2025agg",
    "arslan2026freqsev",
    "liu2026integrated",
    "cai2025penalizedcopula",
    "ansari2024chronos",
    "das2024timesfm",
    "woo2024moirai",
    "janousek2026baggingreserve",
    "selukar2025statespace",
]

DATA_INSPECTION_SNAPSHOT = {
    "note": "Read-only temp inspection during discovery; raw data not committed.",
    "packages_and_files": {
        "chainladder-0.10.1-py3-none-any.whl": {"sha256": "ca1181d80ef9df0668d0dec5d3d9442c03c07cba142d76a286cc3a9700922175", "size": 2253761},
        "clrd.csv": {"sha256": "5785a95d5d24943f601a9c46b83cb313ba5109a374331a71e28a86eb702d9eef", "size": 3235366, "rows": 42845, "cols": 14},
        "clrd2025.csv": {"sha256": "045f10559ec9ed2bb0b4e5f74f9d611e20723ce51c7192a30b0dabcb75111456", "size": 5868245, "rows": 71650, "cols": 14},
        "prism.csv": {"sha256": "b39c032f249fbb97f0ba64aa145ae19d400868a65eed76dd585e641799c55598", "size": 4306791, "rows": 34244, "cols": 19},
        "SynthETIC_1.1.2.tar.gz": {"sha256": "8f8aa952bbc02b2ec7d7521d55e9a459f4575ca61093c255c8bbfac1ea273806", "size": 4462098},
        "test_claim_dataset.rda": {"sha256": "566b86258e60480680b5d185a40bd4f2b433d633556bea0806bafc5fd2d3ce32", "rows": 3624, "cols": 7},
        "test_transaction_dataset.rda": {"sha256": "db2e9093da5aab6bf8fa0c0994f65e33411cae74f5a1042daeb08e2ddd26a5bb", "rows": 18983, "cols": 12},
        "SPLICE_1.1.2.tar.gz": {"sha256": "95effc1e66e81d0c35a240ed9f63c90f511babfc851acb163bcb7cb1de62eaef", "size": 2645567},
        "test_incurred_dataset_noInf.rda": {"sha256": "fa0245e9349ec450089ac1e8c86f09e4dd1a698a1a498f83a1c24561f28b6670", "rows": 31250, "cols": 9},
        "cascsim_0.4.tar.gz": {"sha256": "4bf6d2058a58dda9e23aaeb0947c03af0a252b75fdd3f443bff206bf96cdce58", "size": 171730},
        "claimdata.RData": {"sha256": "e88dca5c4e31a1b1dd5316597c4f8be66bdf40c8c582b082cc3259aae70b4e45", "rows": 10030, "cols": 15},
        "baggingReserve_0.2.0 data": {"synthetic_claims_full": [73705, 15], "synthetic_payments_full": [100614, 6], "synthetic_claims": [71117, 14], "synthetic_payments": [85506, 6]},
    },
}


def parse_bib(text: str):
    entries = {}
    duplicates = []
    for block in re.split(r"\n(?=@)", text):
        m = re.match(r"@\w+\{([^,]+),", block.strip())
        if not m:
            continue
        key = m.group(1).strip()
        if key in entries:
            duplicates.append(key)
            continue
        doi = re.search(r"\bdoi\s*=\s*\{([^}]+)\}", block)
        eprint = re.search(r"\beprint\s*=\s*\{([^}]+)\}", block)
        entries[key] = {
            "has_doi_or_eprint": bool(doi or eprint),
            "doi": doi.group(1).strip().lower() if doi else None,
            "eprint": re.sub(r"v\d+$", "", eprint.group(1).strip()) if eprint else None,
        }
    doi_counts = Counter(e["doi"] for e in entries.values() if e["doi"])
    arxiv_counts = Counter(e["eprint"] for e in entries.values() if e["eprint"])
    return {
        "entries": entries,
        "duplicate_keys": sorted(set(duplicates)),
        "duplicate_dois": sorted(k for k, v in doi_counts.items() if v > 1),
        "duplicate_arxiv_ids": sorted(k for k, v in arxiv_counts.items() if v > 1),
        "entries_without_identifier": sorted(k for k, v in entries.items() if not v["has_doi_or_eprint"]),
    }


def check_links(doc_path: Path, text: str):
    links = []
    missing = []
    for m in re.finditer(r"!?\[[^\]]*\]\(([^)]+)\)", text):
        target = m.group(1).strip()
        if target.startswith(("http://", "https://", "mailto:", "#")):
            continue
        target_path = target.split("#", 1)[0]
        if not target_path:
            continue
        resolved = (doc_path.parent / target_path).resolve()
        exists = resolved.exists()
        links.append({"target": target_path, "exists": exists})
        if not exists:
            missing.append(target_path)
    return {"checked": len(links), "missing": sorted(set(missing))}


def extract_section_7_1_keys(doc_text: str):
    m = re.search(r"### 7\.1[^\n]*\n(.*?)\n### 7\.2", doc_text, re.S)
    if not m:
        return []
    return re.findall(r"^\|\s*`([^`]+)`\s*\|", m.group(1), re.M)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--doc", default="docs/discovery-gi-domain-map.md")
    ap.add_argument("--bib", default="references.bib")
    ap.add_argument("--out", default="results/discovery/gi_domain_map_audit.json")
    args = ap.parse_args()

    root = Path(__file__).resolve().parents[1]
    doc_path = (root / args.doc).resolve()
    bib_path = (root / args.bib).resolve()
    doc_text = doc_path.read_text(encoding="utf-8")
    bib_text = bib_path.read_text(encoding="utf-8")

    bib = parse_bib(bib_text)
    doc_keys = extract_section_7_1_keys(doc_text)
    missing_from_bib = [k for k in sorted(set(doc_keys) | set(REQUIRED_NEW_KEYS)) if k not in bib["entries"]]
    not_listed_in_doc = [k for k in REQUIRED_NEW_KEYS if k not in set(doc_keys)]
    bib_report = {
        "total_entries": len(bib["entries"]),
        "duplicate_keys": bib["duplicate_keys"],
        "duplicate_dois": bib["duplicate_dois"],
        "duplicate_arxiv_ids": bib["duplicate_arxiv_ids"],
        "entries_without_identifier": bib["entries_without_identifier"],
        "required_new_keys": len(REQUIRED_NEW_KEYS),
        "section_7_1_keys": len(doc_keys),
        "missing_from_bib": missing_from_bib,
        "required_keys_not_listed_in_7_1": not_listed_in_doc,
    }
    links_report = check_links(doc_path, doc_text)
    ok = (
        not bib_report["duplicate_keys"]
        and not bib_report["duplicate_dois"]
        and not bib_report["duplicate_arxiv_ids"]
        and not bib_report["entries_without_identifier"]
        and not bib_report["missing_from_bib"]
        and not bib_report["required_keys_not_listed_in_7_1"]
        and not links_report["missing"]
    )
    out = {
        "as_of": "2026-12-21",
        "doc": args.doc,
        "references_bib": args.bib,
        "ok": ok,
        "references": bib_report,
        "links": links_report,
        "data_inspection_snapshot": DATA_INSPECTION_SNAPSHOT,
    }
    out_path = (root / args.out).resolve()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(out, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps({"ok": ok, "out": str(out_path), "references": bib_report, "links": links_report}, indent=2, sort_keys=True))
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
