"""Generate PDF from manuscript.md with embedded figures."""
import markdown
import os
from weasyprint import HTML

PROJECT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MANUSCRIPT = os.path.join(PROJECT_DIR, "manuscript.md")
OUTPUT_DIR = os.path.join(PROJECT_DIR, "output")
OUTPUT_PDF = os.path.join(OUTPUT_DIR, "manuscript.pdf")

# Read manuscript
with open(MANUSCRIPT, "r") as f:
    md_text = f.read()

# Convert figure references in Figure Legends to embedded images
figure_map = {
    "**Figure 1.**": f'<img src="file://{OUTPUT_DIR}/figure1_progressive_improvement.png" style="width:100%;max-width:700px;display:block;margin:10px auto;"><br>\n**Figure 1.**',
    "**Figure 2.**": f'<img src="file://{OUTPUT_DIR}/figure2_sc3_improvement.png" style="width:100%;max-width:600px;display:block;margin:10px auto;"><br>\n**Figure 2.**',
    "**Figure 3.**": f'<img src="file://{OUTPUT_DIR}/figure3_quantization_impact.png" style="width:100%;max-width:600px;display:block;margin:10px auto;"><br>\n**Figure 3.**',
}

for key, val in figure_map.items():
    md_text = md_text.replace(key, val)

# Convert markdown to HTML
html_body = markdown.markdown(
    md_text,
    extensions=["tables", "fenced_code"],
)

# Wrap in full HTML with styling
html_full = f"""<!DOCTYPE html>
<html>
<head>
<meta charset="utf-8">
<style>
@page {{
    size: A4;
    margin: 2.5cm 2cm;
    @bottom-center {{
        content: counter(page);
        font-size: 10px;
    }}
}}
body {{
    font-family: "Times New Roman", "Hiragino Mincho ProN", serif;
    font-size: 11pt;
    line-height: 1.6;
    color: #111;
}}
h1 {{
    font-size: 16pt;
    text-align: center;
    margin-bottom: 0.5em;
    line-height: 1.3;
}}
h2 {{
    font-size: 13pt;
    border-bottom: 1px solid #999;
    padding-bottom: 3px;
    margin-top: 1.5em;
}}
h3 {{
    font-size: 11.5pt;
    margin-top: 1em;
}}
table {{
    border-collapse: collapse;
    width: 100%;
    font-size: 9pt;
    margin: 1em 0;
}}
th, td {{
    border: 1px solid #999;
    padding: 4px 6px;
    text-align: center;
}}
th {{
    background-color: #f0f0f0;
    font-weight: bold;
}}
hr {{
    border: none;
    border-top: 1px solid #ccc;
    margin: 2em 0;
}}
img {{
    max-width: 100%;
}}
code {{
    font-size: 9pt;
    background: #f5f5f5;
    padding: 1px 3px;
    border-radius: 2px;
}}
blockquote {{
    border-left: 3px solid #ccc;
    padding-left: 1em;
    color: #555;
}}
</style>
</head>
<body>
{html_body}
</body>
</html>"""

# Generate PDF
HTML(string=html_full).write_pdf(OUTPUT_PDF)
print(f"PDF generated: {OUTPUT_PDF}")
