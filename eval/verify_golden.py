"""Check eval/golden.jsonl against the downloaded corpus and print what each answer rests on."""

import sys

from eval.golden import expected_text, load_golden, matches, verify
from legal_rag.chunking import build_corpus
from legal_rag.config import get_settings


def main(show: bool = False) -> int:
    s = get_settings()
    chunks = build_corpus(s.data_dir / "raw", s.data_dir / "private")
    items = load_golden()
    problems = verify(items, chunks)
    if show:
        for it in items:
            if it["type"] == "unanswerable":
                print(f"{it['id']} [unanswerable] {it['question']}")
                continue
            text = expected_text(it, chunks)
            ev = it["evidence"][0].lower()
            i = max(text.find(ev.lower()), 0)
            print(
                f"{it['id']} {[r.get('article') or r.get('memo') for r in it['expected']]} "
                f"({sum(matches(c, r) for c in chunks for r in it['expected'])} chunks)"
            )
            print(f"   Q: {it['question']}\n   ...{text[max(i - 90, 0) : i + 150]}...")
    for p in problems:
        print("PROBLEM:", p)
    print(f"{len(items)} questions, {len(problems)} problems")
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main("--show" in sys.argv))
