"""Replay the final research checks in dependency order on CPU and build the local report packet."""
from collections import Counter
import re
from urllib.parse import unquote

from threadpoolctl import threadpool_limits

from . import audit, bundle, cases, ceiling, figures, onsets, opposite, pooling
from .support import DEST, ROOT, require


def slug(title):
    return re.sub(r"[^\w -]", "", title.lower()).replace(" ", "-")


def links():
    checked = Counter()
    documents = sorted(DEST.glob("*.md"))+[ROOT/"docs/RESULTS.md"]
    for document in documents:
        for url in re.findall(r"\]\(([^)]+)\)", document.read_text(encoding="utf-8")):
            if url.startswith(("https://", "http://")):
                continue
            path, _, section = unquote(url).partition("#")
            target = (document.parent/path).resolve() if path else document.resolve()
            require(target.is_relative_to(ROOT) and target.is_file(), f"Broken link in {document.name}: {url}")
            if section:
                headers = re.findall(r"^#+\s+(.+)$", target.read_text(encoding="utf-8"), flags=re.MULTILINE)
                require(section in [slug(title) for title in headers], f"Missing anchor {url}")
            checked[document.name] += 1
    print("Verified", sum(checked.values()), "local references in", len(checked), "documents.")


@threadpool_limits.wrap(limits=1)
def main():
    links()
    stages = (opposite, ceiling, pooling, cases, figures, onsets, audit, bundle)
    for module in stages:
        module.main("smoke")
    for module in stages[:-1]:
        module.main("check")
    bundle.main("build")
    bundle.main("check")
    print("Final CPU replay passed.")


if __name__ == "__main__":
    main()
