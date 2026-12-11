"""Turn an executed notebook into a standalone HTML page (no kernel or data needed).
Plotly outputs are kept interactive by swapping them for an HTML div that loads plotly.js from a CDN."""
import sys, json, nbformat, plotly.io as pio
from nbconvert import HTMLExporter

src, dst = sys.argv[1], sys.argv[2]
nb = nbformat.read(src, as_version=4)
for cell in nb.cells:
    for out in cell.get("outputs", []):
        data = out.get("data", {})
        if "application/vnd.plotly.v1+json" in data:
            fig = pio.from_json(json.dumps(data["application/vnd.plotly.v1+json"]))
            html = pio.to_html(fig, include_plotlyjs="cdn", full_html=False)
            out["data"] = {"text/html": html}
exp = HTMLExporter(template_name="lab")
body, _ = exp.from_notebook_node(nb)
open(dst, "w", encoding="utf-8").write(body)
print(f"wrote {dst} ({len(body)/1e6:.1f} MB)")
