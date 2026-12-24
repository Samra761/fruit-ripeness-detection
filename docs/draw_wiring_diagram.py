import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Rectangle, Circle, Polygon

fig, ax = plt.subplots(figsize=(13.2, 9.05))
ax.set_xlim(0, 13.2); ax.set_ylim(-1.25, 7.8); ax.axis("off")
FONT = "DejaVu Sans"

def wire(pts, color, lw=3.2, z=3):
    xs, ys = zip(*pts)
    ax.plot(xs, ys, color="#333333", lw=lw + 1.6, solid_capstyle="round", solid_joinstyle="round", zorder=z)
    ax.plot(xs, ys, color=color, lw=lw, solid_capstyle="round", solid_joinstyle="round", zorder=z + 0.1)

def dot(x, y):
    ax.add_patch(Circle((x, y), 0.06, color="#222", zorder=8))

# ---------------- title ----------------
ax.text(0.2, 7.5, "Fruit sorter wiring: Arduino Uno + SG90 servo + class LEDs", fontsize=17, weight="bold", va="center")
ax.text(0.2, 7.12, "Matches servo_sorter.ino: servo signal on pin 9, LEDs on pins 4, 5, 6", fontsize=11.5, color="#555", va="center")

# ---------------- laptop ----------------
ax.add_patch(FancyBboxPatch((0.15, 3.35), 1.45, 1.25, boxstyle="round,pad=0.02,rounding_size=0.12", fc="#e9edf2", ec="#5b6773", lw=1.5, zorder=2))
ax.add_patch(Rectangle((0.28, 3.62), 1.19, 0.85, fc="#2f3b48", ec="none", zorder=3))
ax.text(0.875, 4.15, "Laptop", color="white", fontsize=12, weight="bold", ha="center", va="center", zorder=4)
ax.text(0.875, 3.84, "predict_live.py", color="#cfe3ff", fontsize=7.2, ha="center", va="center", zorder=4, family="monospace")
ax.text(0.875, 3.15, "webcam + Python", fontsize=9.5, color="#555", ha="center")
# USB cable
wire([(1.6, 4.0), (2.55, 4.0)], "#7d8791", lw=6)
ax.text(2.07, 4.2, "USB", fontsize=9.5, ha="center", color="#333", weight="bold")
ax.text(2.07, 3.85, "power +\nserial", fontsize=7.5, ha="center", va="top", color="#555")

# ---------------- Arduino Uno ----------------
bx0, by0, bx1, by1 = 2.7, 1.6, 6.75, 5.0
ax.add_patch(FancyBboxPatch((bx0, by0), bx1 - bx0, by1 - by0, boxstyle="round,pad=0.02,rounding_size=0.15", fc="#00878f", ec="#005a60", lw=2, zorder=2))
ax.add_patch(Rectangle((2.5, 3.72), 0.5, 0.56, fc="#c0c4c8", ec="#666", lw=1.2, zorder=3))   # USB-B socket
ax.add_patch(Rectangle((2.55, 2.0), 0.45, 0.45, fc="#222", ec="#111", zorder=3))            # power jack
ax.add_patch(Rectangle((4.6, 2.25), 1.5, 0.6, fc="#1e1e1e", ec="#000", zorder=3))            # chip
ax.text(4.72, 4.05, "ARDUINO", color="white", fontsize=15, weight="bold", ha="center", zorder=4)
ax.text(4.72, 3.68, "UNO", color="white", fontsize=12, weight="bold", ha="center", zorder=4)
ax.text(5.35, 2.55, "ATmega328P", color="#bbb", fontsize=7.5, ha="center", va="center", zorder=4)

# top header (digital), real order: GND 13 12 11 10 9 8 | 7 6 5 4 3 2 1 0
top = ["GND", "13", "12", "11", "10", "9", "8", None, "7", "6", "5", "4", "3", "2", "1", "0"]
px = {}
x = 3.2
for name in top:
    if name is None:
        x += 0.12; continue
    used = name in ("9", "6", "5", "4")
    ax.add_patch(Rectangle((x - 0.07, by1 - 0.2), 0.14, 0.14, fc="#111", ec="#888", lw=0.6, zorder=4))
    ax.text(x, by1 - 0.32, name, color="white", fontsize=7.5 if not used else 8.5, weight="bold" if used else "normal",
            rotation=90, ha="center", va="top", zorder=4)
    px[name] = (x, by1 - 0.13)
    x += 0.21

# bottom header (power): IOREF RESET 3V3 5V GND GND VIN
bot = ["IOREF", "RESET", "3V3", "5V", "GND", "GND", "VIN"]
x = 3.25
for name in bot:
    used = name in ("5V",) or (name == "GND" and "GNDb" not in px)
    ax.add_patch(Rectangle((x - 0.07, by0 + 0.06), 0.14, 0.14, fc="#111", ec="#888", lw=0.6, zorder=4))
    ax.text(x, by0 + 0.3, name, color="white", fontsize=7 if not used else 8.5, weight="bold" if used else "normal",
            rotation=90, ha="center", va="bottom", zorder=4)
    if name == "5V": px["5V"] = (x, by0 + 0.13)
    if name == "GND" and "GNDb" not in px: px["GNDb"] = (x, by0 + 0.13)
    x += 0.21

# ---------------- breadboard ----------------
bb0, bb1, bby0, bby1 = 7.05, 12.95, 0.7, 5.15
ax.add_patch(FancyBboxPatch((bb0, bby0), bb1 - bb0, bby1 - bby0, boxstyle="round,pad=0.02,rounding_size=0.1", fc="#f4f1ea", ec="#bdb6a6", lw=1.5, zorder=1))
for gx in [7.3 + 0.25 * i for i in range(23)]:
    for gy in [1.75 + 0.25 * j for j in range(13)]:
        ax.add_patch(Rectangle((gx - 0.03, gy - 0.03), 0.06, 0.06, fc="#cfc8b8", ec="none", zorder=1.5))
ax.text(7.2, bby1 - 0.12, "breadboard", fontsize=8.5, color="#9a917f", ha="left", va="top", zorder=1.6)
# rails
GND_Y, V5_Y = 1.32, 0.97
ax.plot([7.15, 12.45], [GND_Y, GND_Y], color="#1f5fbf", lw=2.2, zorder=2)
ax.plot([7.3, 12.75], [V5_Y, V5_Y], color="#d62728", lw=2.2, zorder=2)
ax.text(7.45, GND_Y + 0.05, "GND rail (−)", fontsize=8, color="#1f5fbf", weight="bold", zorder=2)
ax.text(7.45, V5_Y + 0.05, "+5V rail (+)", fontsize=8, color="#d62728", weight="bold", zorder=2)

# power wires Arduino -> rails
x5, y5 = px["5V"]; xg, yg = px["GNDb"]
wire([(x5, y5), (x5, 0.32), (7.3, 0.32), (7.3, V5_Y)], "#d62728"); dot(7.3, V5_Y)
wire([(xg, yg), (xg, 0.62), (7.15, 0.62), (7.15, GND_Y)], "#222222"); dot(7.15, GND_Y)
ax.text(5.2, 0.38, "5V  (red)", fontsize=9, color="#d62728", weight="bold")
ax.text(5.2, 0.68, "GND (black)", fontsize=9, color="#222", weight="bold")

# ---------------- LEDs ----------------
def resistor(cx, cy):
    ax.add_patch(Rectangle((cx - 0.12, cy - 0.32), 0.24, 0.64, fc="#e3c48d", ec="#8a6d3b", lw=1.2, zorder=6))
    for k, c in enumerate(["#d62728", "#d62728", "#8b4513", "#c9a227"]):
        ax.add_patch(Rectangle((cx - 0.12, cy + 0.2 - k * 0.13), 0.24, 0.06, fc=c, ec="none", zorder=7))

def led(cx, cy, color):
    ax.add_patch(Circle((cx, cy), 0.24, fc=color, ec="#333", lw=1.4, zorder=6))
    ax.add_patch(Circle((cx - 0.07, cy + 0.07), 0.07, fc="white", ec="none", alpha=0.7, zorder=7))

leds = [  # pin, height of run, column x, wire colour, led colour, label
    ("4", 5.42, 8.6, "#2ca02c", "#3fbf3f", "Unripe\npin 4"),
    ("5", 5.68, 9.85, "#c9a227", "#ffd23f", "Semi-ripe\npin 5"),
    ("6", 5.94, 11.1, "#8e44ad", "#ff4b4b", "Ripe\npin 6"),
]
for pin, h, cx, wc, lc, lab in leds:
    x0, y0 = px[pin]
    wire([(x0, y0), (x0, h), (cx, h), (cx, 4.25)], wc)
    resistor(cx, 3.9)
    wire([(cx, 3.55), (cx, 3.05)], "#9e9e9e", lw=2)
    led(cx, 2.8, lc)
    wire([(cx, 2.56), (cx, GND_Y)], "#222222", lw=2.4); dot(cx, GND_Y)
    ax.text(cx + 0.3, 3.9, "220 Ω", fontsize=8.5, va="center", color="#555", zorder=7)
    ax.text(cx + 0.28, 2.8, lab, fontsize=8, va="center", color="#333", weight="bold", zorder=7)

# ---------------- servo ----------------
sx0, sy0, sx1, sy1 = 11.0, 6.05, 12.85, 6.95
ax.add_patch(FancyBboxPatch((sx0, sy0), sx1 - sx0, sy1 - sy0, boxstyle="round,pad=0.02,rounding_size=0.08", fc="#2b6cb0", ec="#1a4672", lw=1.8, zorder=5))
ax.add_patch(Circle((11.45, 6.5), 0.22, fc="white", ec="#555", lw=1.2, zorder=6))
ax.add_patch(Polygon([(11.45, 6.62), (11.45, 6.38), (10.6, 6.46), (10.6, 6.54)], closed=True, fc="white", ec="#555", lw=1.2, zorder=6))
ax.text(12.2, 6.62, "SG90", color="white", fontsize=12, weight="bold", ha="center", zorder=6)
ax.text(12.2, 6.3, "micro servo", color="#dbe8f7", fontsize=8.5, ha="center", zorder=6)
ax.text(10.55, 6.75, "arm → bin\n30° / 90° / 150°", fontsize=8.5, ha="right", color="#333")
# servo wires
x9, y9 = px["9"]
wire([(x9, y9), (x9, 6.55), (9.2, 6.55), (9.2, 6.25), (11.0, 6.25)], "#ff8c1a")   # signal
wire([(12.25, sy0), (12.25, GND_Y)], "#7b4a2a"); dot(12.25, GND_Y)              # brown GND
wire([(12.75, sy0), (12.75, V5_Y)], "#d62728"); dot(12.75, V5_Y)                # red 5V
ax.text(6.0, 6.7, "pin 9 → servo signal (orange)", fontsize=9.5, color="#d9730d", weight="bold")
ax.text(12.18, 5.55, "brown\nGND", fontsize=8.5, color="#7b4a2a", ha="right", weight="bold")
ax.text(12.82, 5.55, "red\n+5V", fontsize=8.5, color="#d62728", ha="left", weight="bold")

# ---------------- notes ----------------
notes = ("Notes:   Servo: orange → pin 9, red → +5V, brown → GND.     "
         "LEDs (optional): pin → 220 Ω resistor → LED long leg (+); LED short leg (−) → GND.\n"
         "            Arduino 5V and GND feed the breadboard rails.     "
         "Larger servo (MG996R)? Power it from a separate 5V 2A supply and join its GND to Arduino GND.")
ax.text(0.2, -0.45, notes, fontsize=9, va="center", color="#333", linespacing=1.6,
        bbox=dict(boxstyle="round,pad=0.5", fc="#fafafa", ec="#cccccc"))

for ext in ("png", "svg", "pdf"):
    fig.savefig(os.path.join(os.path.dirname(os.path.abspath(__file__)), f"wiring_diagram.{ext}"), dpi=170, bbox_inches="tight", facecolor="white")
print("ok")
