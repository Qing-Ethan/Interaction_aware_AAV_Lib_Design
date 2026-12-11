
import os
import psutil

print("=" * 50)
print("CPU INFORMATION")
print("=" * 50)

print("Logical CPU cores:", os.cpu_count())
print("Physical CPU cores:", psutil.cpu_count(logical=False))
print("Available memory (GB):",
      round(psutil.virtual_memory().available / 1024**3, 2))
print("Total memory (GB):",
      round(psutil.virtual_memory().total / 1024**3, 2))

from pathlib import Path

p = Path(
    r"G:\software\Postdoc_GIBH\primer and gene and sequencing"
    r"\HTseq\AAVpeplib\AAV_peplib_analysis\P0\P0_peptide_counts.csv"
)

if p.exists():
    print("File exists:", p)
    print("File size (GB):", round(p.stat().st_size / 1024**3, 3))
else:
    print("File not found:", p)