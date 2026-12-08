"""Record real Shan-shui slider interactions from the running local studio."""

from argparse import ArgumentParser
from pathlib import Path
from subprocess import run
from tempfile import TemporaryDirectory

import requests
from playwright.sync_api import sync_playwright


def main() -> None:
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--url", default="http://127.0.0.1:7865")
    parser.add_argument("--preset", default="huangshan6.jpg")
    parser.add_argument("--output", type=Path, default=Path("icme2027/supplementary/demo_shanshui.mp4"))
    args = parser.parse_args()

    requests.get(f"{args.url}/api/status", timeout=10).raise_for_status()
    args.output.parent.mkdir(parents=True, exist_ok=True)

    with TemporaryDirectory() as video_dir, sync_playwright() as playwright:
        browser = playwright.chromium.launch(channel="chrome", headless=True)
        context = browser.new_context(
            viewport={"width": 1500, "height": 1000},
            device_scale_factor=1,
            record_video_dir=video_dir,
            record_video_size={"width": 1500, "height": 1000},
        )
        page = context.new_page()

        def wait_for_new_image(previous: str) -> str:
            page.wait_for_function(
                """previous => {
                  const image = document.querySelector('#outPreview');
                  const status = document.querySelector('#statusText').textContent;
                  return status.startsWith('完成') && image.src !== previous;
                }""",
                arg=previous,
                timeout=30000,
            )
            return page.locator("#outPreview").get_attribute("src")

        page.goto(args.url, wait_until="domcontentloaded")
        image = page.locator("#outPreview").get_attribute("src") or ""
        page.locator(f'.preset-item[data-id="{args.preset}"]').click()
        image = wait_for_new_image(image)
        page.wait_for_timeout(2200)

        slider = page.locator("#strengthSlider")
        box = slider.bounding_box()
        left = box["x"] + 5
        width = box["width"] - 10
        y = box["y"] + box["height"] / 2
        for start, end in ((0.70, 0.30), (0.30, 0.55), (0.55, 0.82)):
            page.mouse.move(left + width * start, y)
            page.mouse.down()
            page.mouse.move(left + width * end, y, steps=14)
            image = wait_for_new_image(image)
            page.mouse.up()
            page.wait_for_timeout(2200)
            print(f"strength {end:.2f}: {page.locator('#statusText').inner_text()}")

        for style in (1, 2):
            page.locator(f'.style-lbl[data-idx="{style}"]').click()
            image = wait_for_new_image(image)
            page.wait_for_timeout(2200)
            print(f"style {style}: {page.locator('#statusText').inner_text()}")

        page.wait_for_timeout(1300)
        video = page.video
        context.close()
        browser.close()
        run(
            ["ffmpeg", "-y", "-loglevel", "error", "-i", video.path(), "-c:v", "libx264", "-crf", "23", "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(args.output)],
            check=True,
        )
    print(f"Recorded {args.output}")


if __name__ == "__main__":
    main()
