import pathlib
import textwrap

OUT = pathlib.Path("A:/ML_WORK/ML_WORK/AirRag-v2/docs/ARCHITECTURE.md")
parts = []

def section(text):
    parts.append(textwrap.dedent(text).strip())
    parts.append("")

# Will be populated by append commands
print("gen script skeleton ready")