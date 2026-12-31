"""Export the original editable study-design illustration, not a statistical plot."""
import shutil
import subprocess
from common import OUT, Path

source = Path(__file__).with_name("Fig1.svg")
folder = OUT/"Main"
folder.mkdir(parents=True, exist_ok=True)
shutil.copyfile(source, folder/source.name)
inkscape = shutil.which("inkscape") or Path("C:/Program Files/Inkscape/bin/inkscape.com")
if Path(inkscape).exists():
    subprocess.run([str(inkscape),str(source),"--export-dpi=400",
                    "--export-background=white","--export-background-opacity=1",
                    "--export-filename="+str(folder/"Fig1.png")],check=True)
else:
    print("Figure 1 SVG saved. Install Inkscape for its optional PNG export.")
