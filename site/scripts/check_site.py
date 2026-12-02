#!/usr/bin/env python3
"""Check the built site: every local href/src resolves inside dist/, no root-absolute links, every #anchor exists."""
import re
import sys
from pathlib import Path

dist = Path(sys.argv[1]).resolve()
if not (dist / "index.html").exists():
    sys.exit(f"no index.html in {dist}")
bad = []
for html in dist.rglob("*.html"):
    text = html.read_text(encoding="utf-8")
    ids = set(re.findall(r'\sid="([^"]+)"', text))
    for url in re.findall(r'\s(?:href|src)="([^"]+)"', text):
        if url.startswith(("http://", "https://", "mailto:", "data:")):
            continue
        if url in ("#", ""):
            bad.append(f"{html.name}: empty link (not set by the script)")
            continue
        if url.startswith("#"):
            if url[1:] not in ids:
                bad.append(f"{html.name}: missing anchor {url}")
            continue
        if url.startswith("/"):
            bad.append(f"{html.name}: root-absolute {url} would break under a project page")
            continue
        target = (html.parent / url.split("#")[0].split("?")[0]).resolve()
        if not target.exists():
            bad.append(f"{html.name}: missing {url}")
for js in dist.rglob("*.js"):
    for url in re.findall(r'src="([^"]+)"', js.read_text(encoding="utf-8")):
        bad.append(f"{js.name}: unexpected src {url}")
if bad:
    print("\n".join(bad))
    sys.exit(1)
print(f"site ok: {dist}")
