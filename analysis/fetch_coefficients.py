"""Download and parse UEFA 5-year club rankings from kassiesa.net.

trank2024 → ranking used for 2024/25 season draws
trank2025 → ranking used for 2025/26 season draws
trank2026 → ranking used for 2026/27 season draws

The "lgray" column on each page is the effective club coefficient (max of
the raw 5-year sum and 20% of the country's 5-year total) that UEFA uses
for pot seeding.

Outputs: data/coefficients/coeff20{24,25,26}.json  (list of club records)
"""
from __future__ import annotations
import json, re, urllib.request
from pathlib import Path

OUT = Path(__file__).resolve().parent / "data" / "coefficients"
OUT.mkdir(parents=True, exist_ok=True)
UA = "Mozilla/5.0 (compatible; UEFA-draw-fairness/1.0)"


def fetch(url: str) -> str:
    req = urllib.request.Request(url, headers={"User-Agent": UA})
    with urllib.request.urlopen(req, timeout=30) as r:
        return r.read().decode("utf-8", errors="ignore")


def parse(html: str) -> list[dict]:
    entries = []
    for m in re.finditer(r'<tr class="clubline">(.*?)</tr>', html, re.DOTALL):
        block = m.group(1)
        name_m = re.search(r'<td class="aleft">(.*?)</td>\s*<td[^>]*>(.*?)</td>', block, re.DOTALL)
        if not name_m:
            continue
        club = re.sub(r"<[^>]+>", "", name_m.group(1)).strip()
        country = re.sub(r"<[^>]+>", "", name_m.group(2)).strip()
        coef_m = re.search(r'<t[dh] class="lgray"[^>]*>([\d.]+)</t[dh]>', block)
        if not coef_m:
            continue
        entries.append({
            "club": club,
            "country": country,
            "coef": float(coef_m.group(1)),
        })
    entries.sort(key=lambda e: -e["coef"])
    return entries


def main() -> None:
    for year in (2024, 2025, 2026):
        url = f"https://kassiesa.net/uefa/data/method5/trank{year}.html"
        print(f"fetching {url}...", flush=True)
        html = fetch(url)
        entries = parse(html)
        out_file = OUT / f"coeff{year}.json"
        out_file.write_text(json.dumps(entries, indent=2, ensure_ascii=False))
        print(f"  wrote {out_file} ({len(entries)} clubs; top={entries[0]['club']} {entries[0]['coef']})")


if __name__ == "__main__":
    main()
