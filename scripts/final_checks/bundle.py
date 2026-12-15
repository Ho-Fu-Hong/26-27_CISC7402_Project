"""Build an offline figure packet. Include only the named outputs and no review material."""
import argparse
import hashlib
import io
import re
from zipfile import ZipFile, ZipInfo, ZIP_DEFLATED

from matplotlib.backends.backend_pdf import PdfPages
import numpy as np
from PIL import Image

from scripts.audit import figures as earlier
from . import figures as later
from .support import DEST, ROOT, read, require, sha

NAME = "report_evidence"
PREVIEW = "eight_figures.pdf"
NOTE = """CISC 7402    |    Report figures and statistical checks

Open eight_figures.pdf for the eight plots in numeric order. The individual PDFs
contain vector text. The PNG alternatives are rendered at 300 dpi.

To use selected figures, place figures/ beside the manuscript, load graphicx,
and copy the relevant blocks from figures/captions.tex (01-05) and
figures/supplement.tex (06-08). The optional appendix_note.tex requires
amsmath and amssymb. It explains the two statistical endpoints in Figure 07.
The TeX files are inserts. Check them in the actual report template.

Consider 01 Gaussian paths, 02 warning time and 03 equal-cost retention for
the main text. Use 07 for the theory discussion and 06 and 08 to explain
judge dependence and confounding by the requested digit. The exploratory
color comparisons in 04-05 use one masked AI reader. Human review is pending.

claims.csv lists the checked quantities. The primary reduction of 3.05
percentage points compares lower RMS to exact expected uniform retention.
The net of 106 errors compares lower RMS to Hal on the same 7,500 returns.
Keep the comparisons separate. The appendix bounds reuse one fitted model.

Private repository sources
  results/report_checks/    Original figures, methods and caption blocks
  results/final_checks/     Final diagnostics, provenance and replay commands
  docs/RESULTS.md           Narrative results and limitations

For internal report preparation. Verify the authorship, contributions, AI
disclosure, references, compiled page count and submission separately.
"""


def verify_pdf(data, count):
    require(data.startswith(b"%PDF-") and data.rstrip().endswith(b"%%EOF") and
            len(re.findall(rb"/Type\s*/Page\b", data)) == count, "PDF structure.")


def text_bytes(path):
    """Canonical LF makes the packet identical after a Windows checkout or git archive."""
    return path.read_text(encoding="utf-8").encode("utf-8")


def package():
    files = {"README.txt": NOTE.encode("utf-8"), "claims.csv": text_bytes(DEST/"claims.csv"),
             "appendix_note.tex": text_bytes(DEST/"appendix_note.tex"),
             "figures/captions.tex": text_bytes(earlier.FIG/"captions.tex"),
             "figures/supplement.tex": text_bytes(later.FOLDER/"supplement.tex")}
    audit = read(DEST/"audit.json")
    for rel, digest in audit["reviewed_files"].items():
        text = text_bytes(ROOT/rel)
        require(hashlib.sha256(text).hexdigest() == digest, "Reviewed file changed. Check the audit first.")
    registry = {**read(earlier.OUT/"figures.json")["plot_sha256"], **read(DEST/"figures.json")["figures"]}
    pdf = io.BytesIO()
    plots = [*earlier.PLOTS, *later.PLOTS]
    with earlier.plt.rc_context(earlier.STYLE), PdfPages(pdf, metadata=earlier.PDF_META) as book:
        for index, plot in enumerate(plots, 1):
            stem = f"{index:02d}_{plot.__name__}"
            source = (earlier.FIG if index <= 5 else later.FOLDER)/(stem+".png")
            require(sha(source) == registry[stem], "Changed figure.")
            fig = plot()
            pic, vector = io.BytesIO(), io.BytesIO()
            fig.savefig(pic, format="png", dpi=300)
            pic.seek(0)
            with Image.open(pic) as now, Image.open(source) as original:
                np.testing.assert_array_equal(np.asarray(now), np.asarray(original))
            book.savefig(fig)
            fig.savefig(vector, format="pdf", metadata=earlier.PDF_META)
            earlier.plt.close(fig)
            verify_pdf(vector.getvalue(), 1)
            files["figures/"+stem+".png"] = source.read_bytes()
            files["figures/"+stem+".pdf"] = vector.getvalue()
    verify_pdf(pdf.getvalue(), 8)
    files[PREVIEW] = pdf.getvalue()
    require(len(files) == 22, "Unexpected archive entries.")
    files["SHA256SUMS.txt"] = "".join(hashlib.sha256(value).hexdigest()+"  "+name+"\n"
                                      for name, value in sorted(files.items())).encode("ascii")
    return files


def verify(path):
    with ZipFile(path) as archive:
        require(archive.testzip() is None and len(set(archive.namelist())) == len(archive.namelist()) == 23,
                "Unexpected ZIP contents.")
        covered = set()
        for line in archive.read("SHA256SUMS.txt").decode("ascii").splitlines():
            digest, name = line.split("  ")
            require(hashlib.sha256(archive.read(name)).hexdigest() == digest, "File integrity.")
            if name.endswith((".tex", ".txt", ".csv")):
                require(b"\r" not in archive.read(name), "Noncanonical text in packet.")
            covered.add(name)
        require(covered == set(archive.namelist())-{"SHA256SUMS.txt"}, "Incomplete digest list.")
        for tex in ("captions.tex", "supplement.tex"):
            text = archive.read("figures/"+tex).decode("utf-8")
            for filename in re.findall(r"\\includegraphics\[[^]]+\]\{([^}]+)\}", text):
                verify_pdf(archive.read(filename), 1)
        verify_pdf(archive.read(PREVIEW), 8)
        require(archive.read(PREVIEW) == path.with_name(PREVIEW).read_bytes(), "Different preview.")


def main(action):
    later.LOCAL.mkdir(exist_ok=True)
    path = later.LOCAL/(NAME+".zip")
    if action == "smoke":
        require(len(earlier.PLOTS)+len(later.PLOTS) == 8, "Missing figures.")
        print("Figure inventory verified.")
        return
    if action == "build":
        files = package()
        buf = io.BytesIO()
        with ZipFile(buf, "w") as archive:
            for key, contents in sorted(files.items()):
                archive.writestr(ZipInfo(key, date_time=(2026, 12, 14, 0, 0, 0)), contents, compress_type=ZIP_DEFLATED)
        path.write_bytes(buf.getvalue())
        path.with_name(PREVIEW).write_bytes(files[PREVIEW])
    verify(path)
    print("Verified eight plots, two caption files, 22 content hashes and one digest list.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("smoke", "build", "check"))
    main(parser.parse_args().action)
