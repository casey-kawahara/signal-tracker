"""Company logos for the page.

Logos are fetched once per ticker on the daily run and saved under docs/logos/, so the page
never depends on a third-party site at view time. docs/logos/index.json records, per ticker,
the saved file and whether the logo is mostly light (so the page can put it on a dark tile),
or that none was found (retried after RETRY_DAYS). The page falls back to a letter tile.
"""
import io
import json
import logging
from datetime import date, timedelta

import numpy as np
import requests

from . import config

log = logging.getLogger(__name__)

DIR = config.DOCS_DIR / "logos"
INDEX = DIR / "index.json"
SIZE = 128
RETRY_DAYS = 14
SOURCES = [
    "https://raw.githubusercontent.com/nvstly/icons/main/ticker_icons/{t}.png",
    "https://financialmodelingprep.com/image-stock/{t}.png",
]


def load():
    try:
        return json.loads(INDEX.read_text())
    except (OSError, ValueError):
        return {}


def _clean(raw):
    """Return (png bytes, is_light) or None if the image is unusable (blank, tiny, not an image)."""
    from PIL import Image
    try:
        im = Image.open(io.BytesIO(raw)).convert("RGBA")
    except Exception:
        return None
    if min(im.size) < 24:
        return None
    bbox = im.getchannel("A").point(lambda a: 255 if a > 16 else 0).getbbox()
    if not bbox:
        return None
    opaque = bbox == (0, 0, *im.size) and im.getchannel("A").getextrema()[0] > 128
    im = im.crop(bbox)
    im.thumbnail((SIZE, SIZE), Image.LANCZOS)
    a = np.asarray(im)
    px = a[a[..., 3] > 128][:, :3]
    if len(px) < 30:
        return None
    whiteish = float((px.min(axis=1) > 215).mean())
    if opaque and whiteish > 0.97 and len(np.unique(px, axis=0)) < 4:  # a plain white square
        return None
    out = io.BytesIO()
    im.save(out, "PNG", optimize=True)
    return out.getvalue(), whiteish > 0.95  # would vanish on a white tile


def _fetch(t):
    for url in SOURCES:
        try:
            r = requests.get(url.format(t=t), timeout=10, headers={"User-Agent": "signal-tracker"})
        except requests.RequestException:
            continue
        if r.ok and r.headers.get("content-type", "").startswith("image/"):
            got = _clean(r.content)
            if got:
                return got
    return None


def ensure(tickers, today=None):
    """Fetch logos not yet saved. Never raises: a missing logo just shows a letter tile."""
    today = today or date.today()
    idx = load()
    changed = False
    for t in sorted(set(tickers)):
        safe = "".join(c for c in t.upper() if c.isalnum() or c in ".-")
        cur = idx.get(safe)
        if cur and (cur.get("file") or
                    date.fromisoformat(cur["checked"]) > today - timedelta(days=RETRY_DAYS)):
            continue
        got = _fetch(safe)
        if got:
            DIR.mkdir(parents=True, exist_ok=True)
            (DIR / f"{safe}.png").write_bytes(got[0])
            idx[safe] = {"file": f"{safe}.png", "light": got[1], "checked": today.isoformat()}
        else:
            idx[safe] = {"file": None, "checked": today.isoformat()}
        changed = True
    if changed:
        DIR.mkdir(parents=True, exist_ok=True)
        INDEX.write_text(json.dumps(idx, indent=1, sort_keys=True))
    return idx


def for_page(tickers):
    """{ticker: {"file", "light"}} for tickers that have a saved logo."""
    idx = load()
    return {t: {"file": v["file"], "light": v.get("light", False)}
            for t in set(tickers) if (v := idx.get(t)) and v.get("file") and (DIR / v["file"]).exists()}
