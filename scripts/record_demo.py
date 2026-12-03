"""Record docs/demo/demo.gif by driving the real Streamlit app with the installed Chrome.

Needs: `uv run --with playwright python scripts/record_demo.py` while the app runs on :8765.
(No browser download: it uses the Chrome already on the machine.)
"""

from __future__ import annotations

import io
import time
from pathlib import Path

from PIL import Image
from playwright.sync_api import sync_playwright

OUT = Path(__file__).resolve().parent.parent / "docs" / "demo" / "demo.gif"
URL = "http://localhost:8765"
frames: list[tuple[float, bytes]] = []


def snap(page) -> None:
    frames.append((time.time(), page.screenshot(type="jpeg", quality=70)))


def pause(page, ms: int) -> None:
    end = time.time() + ms / 1000
    while time.time() < end:
        snap(page)
        page.wait_for_timeout(120)


def until(page, text: str, timeout_s: int = 150) -> None:
    end = time.time() + timeout_s
    while time.time() < end:
        if page.get_by_text(text).count() and page.get_by_text(text).first.is_visible():
            return
        snap(page)
        page.wait_for_timeout(200)
    raise TimeoutError(text)


def pick_user(page, name: str) -> None:
    page.locator("[data-testid=stSelectbox]").first.click()
    page.get_by_role("option", name=name).click()
    pause(page, 600)


def ask(page, question: str | None) -> None:
    if question:
        box = page.locator("textarea").first
        box.click()
        box.press("Control+a")
        for i in range(0, len(question), 4):
            page.keyboard.type(question[i : i + 4], delay=15)
            snap(page)
        box.press("Control+Enter")
        pause(page, 500)
    page.get_by_role("button", name="Ask").click()


def main() -> None:
    with sync_playwright() as p:
        browser = p.chromium.launch(channel="chrome", headless=True)
        page = browser.new_page(viewport={"width": 1000, "height": 660})
        page.goto(URL)
        page.get_by_text("Question").first.wait_for(timeout=180_000)
        page.wait_for_timeout(1000)
        pause(page, 1200)

        pick_user(page, "public_user")
        ask(page, "Within how many hours must a controller notify a personal data breach?")
        until(page, "Citations")
        pause(page, 1500)
        page.get_by_role("button", name="[1]").first.click()
        pause(page, 3000)
        page.keyboard.press("Escape")

        pick_user(page, "assoc_acme")
        ask(page, "What budget did Acme's CFO request for the AI Act compliance programme?")
        until(page, "Citations")
        pause(page, 2500)

        pick_user(page, "assoc_nordbank")
        ask(page, None)
        until(page, "Not found in the documents you can access.")
        pause(page, 3000)
        browser.close()

    # Drop the long waits for the LLM: keep every frame, but cap how long a still stays.
    ims, durs = [], []
    for i, (ts, raw) in enumerate(frames):
        nxt = frames[i + 1][0] if i + 1 < len(frames) else ts + 1
        im = Image.open(io.BytesIO(raw)).convert("RGB")
        im = im.resize((800, int(800 * im.height / im.width)))
        ims.append(im.quantize(colors=96, method=Image.MEDIANCUT))
        durs.append(int(min(max(nxt - ts, 0.1), 0.6) * 1000))
    # Merge identical neighbours to keep the file small.
    out_i, out_d = [ims[0]], [durs[0]]
    for im, d in zip(ims[1:], durs[1:], strict=True):
        if list(im.getdata()) == list(out_i[-1].getdata()):
            out_d[-1] = min(out_d[-1] + d, 900)
        else:
            out_i.append(im)
            out_d.append(d)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    out_i[0].save(
        OUT, save_all=True, append_images=out_i[1:], duration=out_d, loop=0, optimize=True
    )
    print(len(frames), "frames ->", len(out_i), "kept;", OUT.stat().st_size // 1024, "KB")


if __name__ == "__main__":
    main()
