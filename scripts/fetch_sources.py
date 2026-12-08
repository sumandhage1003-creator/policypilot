"""Get the public source texts into data/raw/.

- NIST AI Risk Management Framework 1.0 (NIST AI 100-1, a US government work) is downloaded automatically.
- EU AI Act (Regulation (EU) 2024/1689) and GDPR (Regulation (EU) 2016/679): EUR-Lex blocks
  automated downloads, so save the official PDFs yourself (links printed below) as
  data/raw/eu_ai_act.pdf and data/raw/gdpr.pdf. EU legal texts may be reused with attribution
  (Commission Decision 2011/833/EU).
"""

from pathlib import Path

import requests

OUT = Path(__file__).resolve().parent.parent / "data" / "raw"
AUTO = {"nist_ai_rmf.pdf": "https://nvlpubs.nist.gov/nistpubs/ai/NIST.AI.100-1.pdf"}
MANUAL = {
    "eu_ai_act.pdf": "https://eur-lex.europa.eu/legal-content/EN/TXT/PDF/?uri=OJ:L_202401689",
    "gdpr.pdf": "https://eur-lex.europa.eu/legal-content/EN/TXT/PDF/?uri=CELEX:32016R0679",
}


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    for name, url in AUTO.items():
        if (OUT / name).exists():
            print(f"✓ {name} already present")
            continue
        resp = requests.get(url, headers={"User-Agent": "policypilot-portfolio-demo/1.0"}, timeout=120)
        resp.raise_for_status()
        (OUT / name).write_bytes(resp.content)
        print(f"✓ saved {name} ({len(resp.content) // 1024} KB)")

    missing = {n: u for n, u in MANUAL.items() if not (OUT / n).exists()}
    for name in MANUAL.keys() - missing.keys():
        print(f"✓ {name} already present")
    if missing:
        print("\nDownload these in your browser and save them into", OUT)
        for name, url in missing.items():
            print(f"  {name:14} <- {url}")


if __name__ == "__main__":
    main()
