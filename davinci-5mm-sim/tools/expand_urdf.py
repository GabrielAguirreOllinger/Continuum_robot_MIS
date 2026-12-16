"""Maintainers only: regenerate psm5mm/assets/psm1_400141.urdf.

Needs `pip install xacrodoc==2.0.2` and the dvrk_model checkout that
tools/fetch_meshes.py makes. The result is committed, so users never run this.
"""
import re
from pathlib import Path
import xml.etree.ElementTree as ET
from xacrodoc import XacroDoc, packages

ROOT = Path(__file__).resolve().parents[1]
REPO = ROOT / "third_party" / "dvrk_model"
OUT = ROOT / "psm5mm" / "assets" / "psm1_400141.urdf"

packages.update_package_cache({"dvrk_model": str(REPO)})
doc = XacroDoc.from_file(str(REPO / "urdf/Classic/PSM1.urdf.xacro"),
                         subargs={"instrument": "400141"})
root = ET.fromstring(doc.to_urdf_string())
for mesh in root.iter("mesh"):      # absolute path -> path inside dvrk_model
    mesh.set("filename", re.sub(r"^.*?/(?=meshes/)", "", mesh.get("filename")))
OUT.write_text(ET.tostring(root, encoding="unicode") + "\n", encoding="utf-8")
print("wrote", OUT)
