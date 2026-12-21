"""Runs the lane-finding pipeline from the notebook on the bundled test data.

The function cells of the notebook (grayscale, canny, region_of_interest,
draw_lines, hough_lines, weighted_img, process_image) are loaded as they are;
the cells that read files from the original Windows paths are not run.
Each test image is processed and saved, and every frame of the two test
videos is checked for whether a left and a right lane line were drawn.
"""
import json
import os
import sys
import types

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.image as mpimg
import matplotlib.pyplot as plt
import numpy as np

NB = "Finding Lane Lines- CARND-Term-1- Submission.ipynb"
cells = ["".join(c["source"]) for c in json.load(open(NB))["cells"] if c["cell_type"] == "code"]
funcs = [c for c in cells if c.lstrip().startswith("def ")]

# Count the lane lines draw_lines puts down, by wrapping cv2.line.
drawn = []
proxy = types.SimpleNamespace(**{k: getattr(cv2, k) for k in dir(cv2) if not k.startswith("__")})
def counting_line(img, p1, p2, color, thickness):
    drawn.append((p1, p2))
    return cv2.line(img, p1, p2, color, thickness)
proxy.line = counting_line

ns = {"np": np, "cv2": proxy}
for src in funcs:
    exec(src, ns)

def set_roi(shape):
    h, w = shape[:2]
    ns["vertices_coordinates"] = np.array([[(0, h), (w * .48, h * .58), (w * .52, h * .58), (w, h)]], dtype=np.int32)

os.makedirs("results", exist_ok=True)
names = sorted(os.listdir("test_images"))
fig, axes = plt.subplots(2, 3, figsize=(15, 6.2), dpi=110)
fig.patch.set_facecolor("#0d1117")
image_rows = []
for ax, name in zip(axes.flat, names):
    img = mpimg.imread(os.path.join("test_images", name))
    set_roi(img.shape)
    drawn.clear()
    out = ns["process_image"](img)
    image_rows.append((name, len(drawn)))
    ax.imshow(out); ax.set_title(name, color="#c9d1d9", fontsize=9); ax.axis("off")
fig.tight_layout(); fig.savefig("results/test_images.png", facecolor=fig.get_facecolor())

video_rows = []
for vid in ["solidWhiteRight.mp4", "solidYellowLeft.mp4"]:
    cap = cv2.VideoCapture(os.path.join("test_videos", vid))
    total = both = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        set_roi(rgb.shape)
        drawn.clear()
        ns["process_image"](rgb)
        total += 1
        both += len(drawn) >= 2
    video_rows.append((vid, total, both))

with open("results/summary.md", "w") as f:
    f.write("| Test image | Lane lines drawn |\n|---|---|\n")
    for n, k in image_rows:
        f.write(f"| `{n}` | {k} |\n")
    f.write("\n| Test video | Frames | Frames with both lines |\n|---|---|---|\n")
    for v, t, b in video_rows:
        f.write(f"| `{v}` | {t} | {b} ({100 * b / max(t, 1):.0f}%) |\n")
print(open("results/summary.md").read())
ok = all(k >= 2 for _, k in image_rows) and all(t > 0 and b / t > 0.95 for _, t, b in video_rows)
sys.exit(0 if ok else 1)
