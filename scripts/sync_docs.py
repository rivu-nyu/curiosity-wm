#!/usr/bin/env python
"""Rebuild the project page (docs/index.md, served by GitHub Pages from /docs) from README.md.

Run after every README change:   python scripts/sync_docs.py

* image / GIF / figure paths are made relative to docs/ (``docs/images/x.png`` -> ``images/x.png``)
* links to code and other repository files point to GitHub (they do not exist on the site)
* the README's "Project Page" link becomes a link back to the code
"""
import os
import re

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
REPO = "https://github.com/rivu-nyu/curiosity-wm"
HEADER = "<style>\nheader {\n  display: none;\n}\n</style>\n\n"


def repo_url(path: str) -> str:
    kind = "tree" if os.path.isdir(os.path.join(ROOT, path.rstrip("/"))) else "blob"
    return f"{REPO}/{kind}/main/{path.rstrip('/')}"


def convert(md: str) -> str:
    # docs/ assets -> relative to the site root
    md = re.sub(r'(src="|\]\()docs/', r"\1", md)

    # remaining relative links (code, configs, results, ...) -> GitHub
    def fix(m):
        target = m.group(2)
        if target.startswith(("http", "#", "mailto:", "images/", "gifs/", "figures/", "videos/")):
            return m.group(0)
        path, _, anchor = target.partition("#")
        return f"{m.group(1)}({repo_url(path)}{'#' + anchor if anchor else ''})"

    md = re.sub(r"(\[[^\]]*\])\(([^)\s]+)\)", fix, md)
    md = md.replace('<a href="https://rivu-nyu.github.io/curiosity-wm/">Project Page</a>', f'<a href="{REPO}">Code</a>')
    return HEADER + md


def main():
    with open(os.path.join(ROOT, "README.md")) as f:
        page = convert(f.read())
    with open(os.path.join(ROOT, "docs", "index.md"), "w") as f:
        f.write(page)
    print("wrote docs/index.md")


if __name__ == "__main__":
    main()
