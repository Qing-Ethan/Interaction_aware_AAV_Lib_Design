
import sys
import traceback
import plotly.io as pio
import plotly.graph_objects as go

def main():
    mode = sys.argv[1]
    if mode == "probe":
        output_path = sys.argv[2]
        fig = go.Figure(go.Scatter(x=[1, 2, 3], y=[1, 4, 2], mode="markers"))
        fig.write_image(output_path, format="svg", width=400, height=300)
        print("KALEIDO_PROBE_OK", flush=True)
        return

    json_path, output_path, fmt, width, height, scale = sys.argv[2:]
    with open(json_path, "r", encoding="utf-8") as f:
        fig_json = f.read()
    fig = pio.from_json(fig_json)
    fig.write_image(
        output_path, format=fmt, width=int(width),
        height=int(height), scale=float(scale)
    )
    print("STATIC_EXPORT_OK", flush=True)

if __name__ == "__main__":
    try:
        main()
    except Exception:
        traceback.print_exc()
        sys.exit(2)
