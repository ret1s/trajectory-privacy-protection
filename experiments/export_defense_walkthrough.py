"""Rebuild the defense maps from the retained trip in thesis Table 3.1.

Run with Python 3.10+, numpy, matplotlib, pyproj and sumolib. No trip, query
or location is resampled. Only the map inside the defense deck is replaced.
"""
import gzip
import json
from pathlib import Path
import re
import tempfile

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.collections import LineCollection
from matplotlib.patches import Rectangle
import matplotlib.patheffects as effects
import numpy as np
import sumolib

ROOT = Path(__file__).resolve().parents[1]
ART = ROOT / "artifacts"
DEST = ART / "defense/2026-12/beamer/figure_walkthrough.pdf"
BLUE, AMBER, TEAL = "#006BBC", "#BB5100", "#00766B"
# LocalProjection latitude for the same frozen 40 m SUMO catalogue.
LAT0 = 39.98688477056019
SCALE = np.pi / 180 * 6371000 * np.array([np.cos(np.radians(LAT0)), 1])


def load_trip():
    def first(run):
        with gzip.open(ART / f"benchmarks/{run}/families/cache-029.json.gz") as stream:
            return json.load(stream)["trips"][0]

    trip = first("paper_comparison_20261028_v1")
    src = first("main_depth_20261014_v1")
    assert trip["native_session_id"] == src["native_session_id"] == "cache-029_day7"
    assert trip["truth"] == src["truth"]
    gps = np.array([point["xy"] for point in trip["truth"][:10]])
    anchors = np.array(src["GeoI_anchors"][:10])
    events = trip["events"]["geoi_bq"][:10]
    queries = np.array([event["coordinates"] for event in events])
    assert queries.shape == (10, 5, 2)
    table = (ROOT / "thesis/generated/sample_trace.tex").read_text()
    for i, event in enumerate(events):
        assert trip["truth"][i]["t"] == event["timestamp_s"] == 20 * i
        assert event["coordinates"] == src["events"]["cache_target_g1"][i]["coordinates"]
        assert src["Q_certificates"]["cache_target_g1"][i]["block"] == 1 + i // 3
    for i in (0, 1, 2, 3, 6, 9):
        entry = src["GeoI_ledger"][i]
        action = {"fresh": "Tạo Z", "reuse": "Giữ Z", "public_clock_skip": "Không đọc"}[entry["branch"]]
        size = int(trip["masks"]["geoi_bq"][i]["session"], 16).bit_count()
        line = re.search(rf"^{20*i} & .*", table, re.M).group().replace("{,}", ".")
        delta = "(%.0f; %.0f)" % tuple(gps[i] - gps[0])
        z = "(%.4f; %.4f)" % tuple(anchors[i])
        q = "(%.4f; %.4f)" % tuple(queries[i, 0])
        assert f"{delta} & {action} / {entry['spent_units']} & {z} & {q} & {size} " in line
    assert np.array_equal(anchors[6], anchors[9])
    return gps, anchors[:, ::-1] * SCALE, queries[:, :, ::-1] * SCALE


def streets(origin):
    network = ART / "datasets/future_controlled_20261005_v1/public_native.net.xml.gz"
    with tempfile.TemporaryDirectory() as temp:
        xml = Path(temp) / "network.net.xml"
        xml.write_bytes(gzip.decompress(network.read_bytes()))
        net = sumolib.net.readNet(str(xml), withInternal=False)
        for edge in net.getEdges():
            lane = next((l for l in edge.getLanes() if l.allows("passenger")), None)
            if lane is not None:
                xy = [net.convertXY2LonLat(*p) for p in lane.getShape()]
                yield np.array(xy) * SCALE - origin


def draw_step(pdf, roads, gps, z, q):
    """Draw only the released prefix, keeping both map extents fixed."""
    elapsed = 20 * (len(gps) - 1)
    fig = plt.figure(figsize=(9.4, 2.1))
    wide, detail = fig.add_axes([0, .01, .25, .88]), fig.add_axes([.275, .01, .724, .88])
    box = (-210, 820, -118, 162)
    for ax, bounds, width in [(wide, (-4100, 4120, -440, 6300), .38), (detail, box, 1.25)]:
        ax.set(xlim=bounds[:2], ylim=bounds[2:], aspect="equal", xticks=[], yticks=[],
               facecolor="#F5F7F8")
        ax.add_collection(LineCollection(roads, colors="#CBD3DA", linewidths=width))
        for spine in ax.spines.values():
            spine.set_color("#B2BFCA")
    wide.set_title(f"Q đã gửi đến giây {elapsed}", color=TEAL, weight="bold", pad=4, fontsize=10)
    detail.set_title("Trên thiết bị", loc="left", weight="bold", pad=4, fontsize=10)
    detail.set_title("●  GPS thật", loc="center", color=BLUE, pad=4, fontsize=10)
    detail.set_title("◆  Mốc Z", loc="right", color=AMBER, pad=4, fontsize=10)
    wide.scatter(*q.reshape(-1, 2).T, s=13, c=TEAL, linewidths=.25, edgecolors="white", zorder=4)
    wide.add_patch(Rectangle((box[0], box[2]), box[1]-box[0], box[3]-box[2],
                             ec=BLUE, fill=False, lw=1.3, zorder=5))
    wide.annotate("Vùng phóng to", xy=(310, 162), xytext=(-2800, 1320), color=BLUE,
                  fontsize=9, arrowprops=dict(arrowstyle="-", color=BLUE), zorder=6)
    detail.plot(*gps.T, color=BLUE, lw=1.7, marker="o", ms=5, mec="white", mew=.65, zorder=5)
    detail.scatter(*z[:7:3].T, s=46, marker="D", c=AMBER, edgecolors="white", lw=.7, zorder=6)
    for pts, color, labels in [
        (gps, BLUE, [(0, "0 s", -25, -77), (3, "60 s", 365, -68),
                     (6, "120 s", 728, -62), (9, "180 s", 507, 115)]),
        (z, AMBER, [(0, "Z đầu", -120, 109), (3, "Z ở 60 s", 325, 120),
                    (6, "Z ở 120 và 180 s" if elapsed == 180 else "Z ở 120 s", 124, 110)])]:
        for i, label, x, y in labels:
            if i >= len(pts):
                continue
            ann = detail.annotate(label, xy=pts[i], xytext=(x,y), ha="center", va="center",
                                  color=color, weight="bold", zorder=7,
                                  arrowprops=dict(arrowstyle="-", color=color, lw=.85, shrinkB=5))
            ann.set_path_effects([effects.withStroke(linewidth=3, foreground="white")])
    detail.plot([55,155], [-78,-78], color="#374755", lw=1.5)
    detail.text(105,-68,"100 m", fontsize=8, ha="center")
    pdf.savefig(fig)
    plt.close(fig)


def render():
    gps, z, q = load_trip()
    roads = list(streets(gps[0]))
    gps, z, q = (arr - gps[0] for arr in (gps, z, q))
    plt.rcParams.update({"pdf.fonttype": 42, "font.size": 10})
    metadata = {"CreationDate": None, "Title": "GeoI-BQ | SUMO, OpenStreetMap | Table 3.1"}
    with PdfPages(DEST, metadata=metadata) as pdf:
        # Slide 14 reveals the start, two sends, two updates, then reuse.
        for end in (0, 40, 120, 180):
            n = 1 + end // 20
            draw_step(pdf, roads, gps[:n], z[:n], q[:n])


if __name__ == "__main__":
    render()
