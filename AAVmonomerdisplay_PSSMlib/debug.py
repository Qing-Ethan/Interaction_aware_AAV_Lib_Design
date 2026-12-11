
import sys
import os
import time
import importlib.metadata

import plotly
import plotly.graph_objects as go

print("========== NEW KALEIDO TEST ==========")
print("[Python]", sys.executable)
print("[Plotly]", plotly.__version__)

try:
    print("[Kaleido]", importlib.metadata.version("kaleido"))
except Exception as e:
    print("[ERROR] Cannot detect Kaleido version:", repr(e))
    raise

output = r"C:\Temp\kaleido_test.svg"
os.makedirs(os.path.dirname(output), exist_ok=True)

fig = go.Figure(
    go.Scatter(
        x=[1, 2, 3],
        y=[1, 4, 2],
        mode="markers"
    )
)

print("[TEST] Starting SVG export...", flush=True)

t0 = time.time()

fig.write_image(
    output,
    format="svg",
    width=400,
    height=300
)

print("[SUCCESS] SVG:", output)
print("[TIME] %.2f seconds" % (time.time() - t0))
print("========== TEST FINISHED ==========")
