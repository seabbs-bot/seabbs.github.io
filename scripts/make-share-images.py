#!/usr/bin/env -S uv run --script
# /// script
# requires-python = ">=3.11"
# dependencies = ["playwright", "pillow"]
# ///
"""Make the share card and animated GIF from the home page animation.

Usage:
    ./scripts/make-share-images.py

Writes images/share-card.png (1200 by 630, used when the site is shared),
images/outbreak.gif and images/outbreak-dark.gif (the animation on its own
in light and dark colours, to post elsewhere), and double resolution
animated WebP versions, images/outbreak.webp and images/outbreak-dark.webp,
for the profile README.
All use the same script as the home page, _includes/nowcast.html.
The first run may need `uv run --with playwright playwright install chromium`.
"""

import io
import re
from pathlib import Path

from PIL import Image
from playwright.sync_api import sync_playwright

ROOT = Path(__file__).resolve().parent.parent
SCRIPT = (ROOT / "_includes" / "nowcast.html").read_text()
PHOTO = (ROOT / "images" / "party-hat.jpg").as_uri()
LEDE = (
    "Working to improve the practice of infectious disease modelling, "
    "from the methods we use to how we develop and evaluate "
    "models and connect them to real-world impact."
)

# The home page animation steps one day every STEP ms and loops over
# DAYS days (start to end in _includes/nowcast.html).
STEP = 220
DAYS = 61

STYLE = """
@import url("https://fonts.googleapis.com/css2?family=Alata&family=Cardo&display=swap");
body { margin: 0; color: #1d2733; }
.card { width: 1200px; height: 630px; box-sizing: border-box;
  padding: 56px 60px; display: grid; gap: 48px;
  grid-template-columns: 430px 1fr; align-items: center; }
.who { display: flex; align-items: center; gap: 22px; margin-bottom: 28px; }
.who img { width: 110px; height: 110px; border-radius: 50%; object-fit: cover; }
h1 { font-family: Alata, sans-serif; font-weight: 400; font-size: 46px;
  margin: 0; line-height: 1.05; }
.site { font-family: Alata, sans-serif; color: #1f6f8b; font-size: 22px;
  margin-top: 6px; }
p { font-family: Cardo, serif; font-size: 27px; line-height: 1.35; margin: 0; }
.bar { width: 64px; height: 4px; background: #1f6f8b; margin: 0 0 24px; }
canvas { display: block; width: 100%; }
.solo { width: 960px; padding: 16px; box-sizing: border-box; }
"""


# Reads lines of the form `$name: #hex`, so the colours used here must be
# set as literal hex values in the theme files.
def theme_colours(name):
    text = (ROOT / name).read_text()
    found = re.findall(r"^\$([\w-]+):\s*(#[0-9a-fA-F]+)", text, re.MULTILINE)
    return dict(found)


LIGHT = theme_colours("theme.scss")
DARK = {**LIGHT, **theme_colours("theme-dark.scss")}
ANIMATION = ("teal", "brick", "ink", "line")
if missing := [k for k in ("paper", *ANIMATION) if k not in LIGHT]:
    raise SystemExit(f"theme.scss has no hex value for: {', '.join(missing)}")


def page(body, colours=LIGHT):
    nc = " ".join(f"--nc-{k}: {colours[k]};" for k in ANIMATION)
    return f"""<!DOCTYPE html><html><head><meta charset="utf-8">
<style>{STYLE}
body {{ background: {colours["paper"]}; }}
:root {{ {nc} }}
</style></head><body>{body}{SCRIPT}</body></html>"""


CARD = page(f"""
<div class="card">
  <div>
    <div class="who">
      <img src="{PHOTO}" alt="">
      <div><h1>Sam Abbott</h1><div class="site">samabbott.co.uk</div></div>
    </div>
    <div class="bar"></div>
    <p>{LEDE}</p>
  </div>
  <canvas id="nowcast-anim"></canvas>
</div>""")

SOLO = '<div class="solo"><canvas id="nowcast-anim"></canvas></div>'
PAGES = {"card": CARD, "solo": page(SOLO), "dark": page(SOLO, DARK)}


def frames_of(browser, url, scale=1):
    """One frame per simulated day, using a fake clock so no day repeats."""
    solo = browser.new_page(
        viewport={"width": 960, "height": 700}, device_scale_factor=scale
    )
    solo.clock.install(time=0)
    solo.clock.pause_at(1000)
    solo.goto(url, wait_until="networkidle")
    # Redraw once the canvas font has loaded.
    solo.evaluate("document.fonts.load('12px Alata')")
    solo.evaluate("window.dispatchEvent(new Event('resize'))")
    canvas = solo.locator("canvas")
    frames = []
    for _ in range(DAYS):
        frames.append(Image.open(io.BytesIO(canvas.screenshot())).convert("RGB"))
        solo.clock.run_for(STEP)
    solo.close()
    return frames


def save_gif(frames, name):
    palette = frames[len(frames) // 2].quantize(colors=64)
    gif = [f.quantize(palette=palette, dither=Image.Dither.NONE) for f in frames]
    gif[0].save(
        ROOT / "images" / name,
        save_all=True,
        append_images=gif[1:],
        duration=STEP,
        loop=0,
        optimize=True,
    )
    print(f"wrote images/{name}")


def save_webp(frames, name):
    """Animated WebP, sharper and much smaller than a GIF at this size."""
    frames[0].save(
        ROOT / "images" / name,
        save_all=True,
        append_images=frames[1:],
        duration=STEP,
        loop=0,
        quality=80,
        method=6,
    )
    print(f"wrote images/{name}")


def main():
    tmp = ROOT / ".quarto" / "share"
    tmp.mkdir(parents=True, exist_ok=True)
    for name, html in PAGES.items():
        (tmp / f"{name}.html").write_text(html)
    with sync_playwright() as p:
        browser = p.chromium.launch()

        # Share card from the still frame shown when motion is reduced.
        card = browser.new_page(
            viewport={"width": 1200, "height": 630}, reduced_motion="reduce"
        )
        card.goto((tmp / "card.html").as_uri(), wait_until="networkidle")
        card.wait_for_timeout(800)
        card.evaluate("window.dispatchEvent(new Event('resize'))")
        card.wait_for_timeout(300)
        card.screenshot(path=str(ROOT / "images" / "share-card.png"))
        print("wrote images/share-card.png")

        light = frames_of(browser, (tmp / "solo.html").as_uri())
        dark = frames_of(browser, (tmp / "dark.html").as_uri())
        # Double resolution for the profile README.
        light_hi = frames_of(browser, (tmp / "solo.html").as_uri(), scale=2)
        dark_hi = frames_of(browser, (tmp / "dark.html").as_uri(), scale=2)
        browser.close()

    save_gif(light, "outbreak.gif")
    save_gif(dark, "outbreak-dark.gif")
    save_webp(light_hi, "outbreak.webp")
    save_webp(dark_hi, "outbreak-dark.webp")


if __name__ == "__main__":
    main()
