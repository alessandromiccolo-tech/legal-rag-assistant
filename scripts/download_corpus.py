"""Download the English HTML of the EU acts used as corpus into data/raw/.

Source: https://eur-lex.europa.eu/ (c) European Union, reuse under Commission Decision 2011/833/EU.
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

import requests

from legal_rag.acts import ACTS

# EUR-Lex's own HTML endpoint answers automated clients with a WAF challenge (HTTP 202, empty
# body). The Publications Office's Cellar resolver serves the same official text through the
# supported machine-access route, so we use that. See DECISIONS.md D4.
URL = "http://publications.europa.eu/resource/celex/{celex}"
RAW_DIR = Path(__file__).resolve().parent.parent / "data" / "raw"
HEADERS = {
    "User-Agent": "legal-rag-assistant-portfolio/0.1 (research; public EU law)",
    "Accept": "text/html, application/xhtml+xml",
    "Accept-Language": "en",
}


def download(force: bool = False) -> None:
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    for name, act in ACTS.items():
        celex = act.celex
        out = RAW_DIR / f"{name}.html"
        if out.exists() and not force:
            print(f"cached  {name} ({out.stat().st_size // 1024} KB)")
            continue
        resp = requests.get(URL.format(celex=celex), headers=HEADERS, timeout=60)
        resp.raise_for_status()
        if not resp.content:
            raise RuntimeError(f"{name}: empty response (status {resp.status_code})")
        out.write_bytes(resp.content)
        print(f"fetched {name} ({len(resp.content) // 1024} KB)")
        time.sleep(2)  # be polite to the server


if __name__ == "__main__":
    download(force="--force" in sys.argv)
