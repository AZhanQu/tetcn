"""Screenshots of a page fragment for review (Nov 22). Needs playwright with chromium-headless-shell, e.g.
  python3 -m venv /tmp/pw && /tmp/pw/bin/pip install playwright pillow && PLAYWRIGHT_BROWSERS_PATH=/tmp/pw_browsers /tmp/pw/bin/python -m playwright install chromium-headless-shell
  PLAYWRIGHT_BROWSERS_PATH=/tmp/pw_browsers /tmp/pw/bin/python slurm/bench/page_shot.py results/final_overview.html /tmp/shot --full --key final-overview --state '{"dataset":"tls_year22","arm":"causal","context":"15","view":"tuning"}'
Tuning page: --key final-lr-tabs --state '{"dataset":"quic22","context":"30"}'"""
"""Render a published-page fragment to PNG screenshots (desktop/phone, light/dark) with headless Chromium, and report
layout problems: horizontal overflow, console errors, elements wider than the viewport, text clipped by its box.
  python shot.py <fragment.html> <out-prefix> [--state '{"dataset":"tls_year22","context":"15"}'] [--key final-lr-tabs]
  [--click '#id' ...] [--widths 1280,400] [--themes light,dark] [--full]"""
import argparse, json, sys
from pathlib import Path
from playwright.sync_api import sync_playwright

p = argparse.ArgumentParser()
p.add_argument("fragment"); p.add_argument("prefix")
p.add_argument("--state", default=None); p.add_argument("--key", default=None)
p.add_argument("--click", action="append", default=[])
p.add_argument("--widths", default="1280,400"); p.add_argument("--themes", default="light,dark")
p.add_argument("--full", action="store_true"); p.add_argument("--height", type=int, default=900)
p.add_argument("--clip", default=None, help="CSS selector to screenshot instead of the viewport")
a = p.parse_args()
body = Path(a.fragment).read_text()
# The same skeleton the Artifact viewer wraps a page in (charset, viewport, small reset).
doc = ('<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1, viewport-fit=cover">'
       '<style>:root{color-scheme:light}body{margin:0;font:14px system-ui,sans-serif}img{max-width:100%}[hidden]{display:none!important}</style></head><body>'
       + body + "</body></html>")
page_file = Path(a.prefix + ".page.html"); page_file.write_text(doc)
PROBE = """() => {
  const vw = document.documentElement.clientWidth, out = {scrollWidth: document.documentElement.scrollWidth, vw, wide: [], clipped: []};
  for (const el of document.querySelectorAll('body *')) {
    if (el.closest('[hidden]') || el.closest('svg') && el.tagName !== 'svg') continue;
    const r = el.getBoundingClientRect();
    if (!r.width || !r.height) continue;
    let scroller = false;
    for (let q = el.parentElement; q; q = q.parentElement) { const o = getComputedStyle(q).overflowX; if (o === 'auto' || o === 'scroll') { scroller = true; break; } }
    if (!scroller && (r.right > vw + 1 || r.left < -1) && out.wide.length < 12) out.wide.push(el.tagName + '.' + el.className + ' ' + Math.round(r.left) + '..' + Math.round(r.right));
    const cs = getComputedStyle(el);
    if ((cs.overflowX === 'hidden' || cs.overflow === 'hidden') && el.scrollWidth > el.clientWidth + 1 && out.clipped.length < 12) out.clipped.push(el.tagName + '.' + el.className + ' ' + el.scrollWidth + '>' + el.clientWidth);
  }
  return out; }"""
with sync_playwright() as pw:
    browser = pw.chromium.launch()
    for width in map(int, a.widths.split(",")):
        for theme in a.themes.split(","):
            ctx = browser.new_context(viewport={"width": width, "height": a.height}, color_scheme=theme, device_scale_factor=2 if width < 600 else 1)
            page = ctx.new_page()
            errors = []
            page.on("console", lambda m: errors.append(m.text) if m.type == "error" else None)
            page.on("pageerror", lambda e: errors.append(str(e)))
            if a.state and a.key:
                page.add_init_script(f"try {{ localStorage.setItem({json.dumps(a.key)}, {json.dumps(a.state)}); }} catch (e) {{}}")
            page.goto(page_file.as_uri()); page.wait_for_timeout(700)
            for selector in a.click:
                page.click(selector); page.wait_for_timeout(150)
            probe = page.evaluate(PROBE)
            fonts = page.evaluate("() => [...document.fonts].filter(f => f.status === 'loaded').map(f => f.family).filter((v, i, s) => s.indexOf(v) === i)")
            out = f"{a.prefix}.{width}.{theme}.png"
            if a.clip:
                page.locator(a.clip).first.screenshot(path=out)
            else:
                page.screenshot(path=out, full_page=a.full)
            print(f"{out}: scrollWidth {probe['scrollWidth']} vs viewport {probe['vw']}; wide {probe['wide']}; clipped {probe['clipped']}; fonts {fonts}; errors {errors[:3]}")
            ctx.close()
    browser.close()
