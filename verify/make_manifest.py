#!/usr/bin/env python3
"""Write MANIFEST.sha256 at the repository root: the SHA-256 of every file under outputs/ and fixes/ and of the
checksum files directly in data/ (a download of the evaluation archive under data/ is left out).

    python verify/make_manifest.py

verify/verify_paper.py compares the files with this list (group "Decisions files, fixes and file integrity").
Run it again whenever a released output is regenerated. Standard library only.
"""
import hashlib, os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def main():
    lines = []
    for top in ("data", "fixes", "outputs"):
        for dp, dirs, files in os.walk(os.path.join(ROOT, top)):
            dirs.sort()
            if top == "data":
                dirs[:] = []     # checksum files only; the evaluation archive may have been downloaded under data/
            for f in sorted(files):
                if f.startswith("."):
                    continue
                p = os.path.join(dp, f)
                h = hashlib.sha256()
                with open(p, "rb") as fh:
                    for b in iter(lambda: fh.read(1 << 20), b""):
                        h.update(b)
                lines.append("%s  %s" % (h.hexdigest(), os.path.relpath(p, ROOT).replace(os.sep, "/")))
    with open(os.path.join(ROOT, "MANIFEST.sha256"), "w", encoding="utf-8") as fh:
        fh.write("# SHA-256 of every file under data/, fixes/ and outputs/ (verify/make_manifest.py)\n" + "\n".join(lines) + "\n")
    print("wrote MANIFEST.sha256 (%d files)" % len(lines))


if __name__ == "__main__":
    main()
