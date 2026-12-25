"""Download figshare files with headless Chromium.

Figshare answers scripted clients such as curl and wget with an HTTP 202 bot
challenge. A real browser passes it. Install Playwright outside the project
environment, then run:

    pipx install playwright
    ~/.local/share/pipx/venvs/playwright/bin/playwright install chromium
    ~/.local/share/pipx/venvs/playwright/bin/python figshare_download.py <file id> <output> ...
"""

import sys
import time
from pathlib import Path

from playwright.sync_api import Error, sync_playwright


def main(argv: list[str]) -> int:
    """Download each `<file id> <output>` pair that is not already present."""
    if len(argv) % 2 or not argv:
        raise SystemExit(__doc__)
    pairs = [(argv[i], Path(argv[i + 1])) for i in range(0, len(argv), 2)]
    with sync_playwright() as playwright:
        browser = playwright.chromium.launch(headless=True)
        context = browser.new_context(accept_downloads=True)
        for file_id, out in pairs:
            if out.exists() and out.stat().st_size > 0:
                print(f"{out} exists")
                continue
            out.parent.mkdir(parents=True, exist_ok=True)
            page = context.new_page()
            start = time.monotonic()
            with page.expect_download(timeout=120_000) as info:
                try:
                    page.goto(f"https://ndownloader.figshare.com/files/{file_id}")
                except Error as error:
                    # Navigation ends in a download, which Playwright reports as an error.
                    if "Download is starting" not in str(error):
                        raise
            download = info.value
            failure = download.failure()  # waits until the download finishes
            if failure is not None:
                raise SystemExit(f"figshare file {file_id}: {failure}")
            download.save_as(out)
            print(f"{out}: {out.stat().st_size} bytes in {time.monotonic() - start:.0f} s")
            page.close()
        browser.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
