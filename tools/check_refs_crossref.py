"""Check every bibliography entry that carries a DOI against its Crossref record.

For each entry the script compares title, year, volume, issue and first page
with Crossref and prints the mismatches; entries without a DOI are listed so
they can be checked by hand. Responses are cached so reruns do not re-query.

Usage: python3 tools/check_refs_crossref.py paper/references.bib [more.bib ...]
"""
from __future__ import annotations

import html
import json
import re
import sys
import time
import unicodedata
import urllib.parse
import urllib.request
from pathlib import Path

CACHE = Path(__file__).resolve().parent.parent / "results" / "staging" / "crossref_cache.json"
USER_AGENT = "caval-refcheck/1.0"
ENTRY = re.compile(r"@(\w+)\s*\{\s*([^,\s]+)\s*,(.*?)\n\}", re.S)
FIELD = re.compile(r"(\w+)\s*=\s*(\{(?:[^{}]|\{(?:[^{}]|\{[^{}]*\})*\})*\}|\"[^\"]*\"|\d+)", re.S)


def parse_bib(text: str) -> dict[str, dict[str, str]]:
    entries = {}
    for kind, key, body in ENTRY.findall(text):
        fields = {"_type": kind.lower()}
        for name, value in FIELD.findall(body):
            fields[name.lower()] = value.strip("{}\"").strip()
        entries[key] = fields
    return entries


def norm(text: str) -> str:
    """Lower-case ASCII letters and digits only, for loose title comparison.

    Strips LaTeX commands and braces from bib titles, and HTML tags and
    entities from Crossref titles, so only real wording differences remain.
    """
    text = html.unescape(re.sub(r"<[^>]+>", "", text)).replace("\\&", "&")
    text = re.sub(r"\\[a-zA-Z]+|[{}\\'`\"^~$]", "", text)
    text = unicodedata.normalize("NFKD", text).encode("ascii", "ignore").decode()
    return re.sub(r"[^a-z0-9]", "", text.lower())


def fetch(doi: str, cache: dict) -> dict | None:
    if doi in cache:
        return cache[doi]
    url = "https://api.crossref.org/works/" + urllib.parse.quote(doi)
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    try:
        with urllib.request.urlopen(req, timeout=30) as resp:
            msg = json.load(resp)["message"]
    except Exception as exc:  # network errors and 404s are reported, not fatal
        print(f"  ! {doi}: {exc}")
        return None
    time.sleep(0.5)
    cache[doi] = msg
    return msg


def year_of(msg: dict) -> set[str]:
    years = set()
    for key in ("published-print", "published-online", "issued"):
        parts = (msg.get(key) or {}).get("date-parts") or [[None]]
        if parts[0] and parts[0][0]:
            years.add(str(parts[0][0]))
    return years


def compare(key: str, entry: dict, msg: dict) -> list[str]:
    issues = []
    titles = [norm(t) for t in msg.get("title", [])]
    if titles and norm(entry.get("title", "")) not in titles:
        issues.append(f"title: bib '{entry.get('title', '')[:70]}' vs crossref '{msg['title'][0][:70]}'")
    years = year_of(msg)
    if entry.get("year") and years and entry["year"] not in years:
        issues.append(f"year: bib {entry['year']} vs crossref {sorted(years)}")
    for field, cr_key in (("volume", "volume"), ("number", "issue")):
        if entry.get(field) and msg.get(cr_key) and entry[field].replace("--", "-") != str(msg[cr_key]):
            issues.append(f"{field}: bib {entry[field]} vs crossref {msg[cr_key]}")
    page = msg.get("page") or msg.get("article-number")
    if entry.get("pages") and page:
        first_bib = re.split(r"-+", entry["pages"])[0]
        if first_bib != str(page).split("-")[0]:
            issues.append(f"pages: bib {entry['pages']} vs crossref {page}")
    return issues


def main(paths: list[str]) -> int:
    cache = json.loads(CACHE.read_text()) if CACHE.exists() else {}
    n_bad = 0
    try:
        for path in paths:
            entries = parse_bib(Path(path).read_text())
            print(f"{path}: {len(entries)} entries")
            for key, entry in entries.items():
                doi = entry.get("doi", "").removeprefix("https://doi.org/")
                if not doi:
                    print(f"  - {key}: no DOI ({entry['_type']}), check by hand")
                    continue
                if doi.startswith("10.48550/"):
                    continue  # arXiv DOIs carry no journal metadata
                msg = fetch(doi, cache)
                if msg is None:
                    n_bad += 1
                    continue
                issues = compare(key, entry, msg)
                if issues:
                    n_bad += 1
                    print(f"  x {key} ({doi})")
                    for issue in issues:
                        print(f"      {issue}")
    finally:
        CACHE.parent.mkdir(parents=True, exist_ok=True)
        CACHE.write_text(json.dumps(cache))
    print(f"{n_bad} entries with mismatches or lookup failures")
    return 1 if n_bad else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:] or ["paper/references.bib"]))
