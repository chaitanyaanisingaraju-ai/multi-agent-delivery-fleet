"""Bundle the report for Overleaf and collect every submission file in one folder.

    py -3.12 scripts\\package_documents.py      -> submission/
"""

from __future__ import annotations

from pathlib import Path
import shutil
import zipfile

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "submission"
NAME = "23RAI402RL_TeamNoX_MultiAgentAutonomousDeliveryFleet"


def main() -> int:
    OUT.mkdir(exist_ok=True)
    report = ROOT / "report"
    with zipfile.ZipFile(OUT / f"{NAME}_Report_Overleaf.zip", "w", zipfile.ZIP_DEFLATED) as z:
        for path in [report / "main.tex", report / "numbers.tex"]:
            z.write(path, path.relative_to(report))
        for folder in ("chapters", "figures"):
            for path in sorted((report / folder).glob("*")):
                if path.suffix in (".tex", ".png"):
                    z.write(path, path.relative_to(report))
    copies = {report / "main.pdf": f"{NAME}_Report.pdf",
              ROOT / "task2" / "task2.pdf": f"{NAME}_Task2.pdf",
              ROOT / "presentation" / f"{NAME}.pptx": f"{NAME}_Slides.pptx",
              ROOT / "presentation" / f"{NAME}.pdf": f"{NAME}_Slides.pdf"}
    for src, dst in copies.items():
        if src.exists():
            shutil.copy2(src, OUT / dst)
    for path in sorted(OUT.iterdir()):
        print(f"{path.stat().st_size / 1024:8.0f} kB  {path.name}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
