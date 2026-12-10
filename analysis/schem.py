"""Vector drawing helpers for the schematic figures (2026-12-08): a full-figure axes in inches, rounded boxes, arrows,
Lucide line icons (ISC licence, analysis/icons_lucide), top-down cars, a snowflake for frozen modules and a small
two-layer network glyph. Everything is drawn as vector paths; text is Arial (figstyle)."""
import os, re
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, PathPatch, Circle, Rectangle, Polygon
from matplotlib.path import Path
from matplotlib.transforms import Affine2D
from svgpath2mpl import parse_path
import figstyle as st

ICONS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "icons_lucide")
FROZEN, FROZEN_EDGE, PANEL, PANEL_EDGE = "#E9ECF1", "#B8C0CC", "#F5F7FA", "#DCE1E8"
NAVY_T = "#E8ECF5"                                             # navy tint (ours)


def canvas(W, H):
    """Figure with one axes spanning it; data units are inches (origin bottom-left)."""
    fig = plt.figure(figsize=(W, H))
    ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, W); ax.set_ylim(0, H); ax.axis("off")
    return fig, ax


def box(ax, x, y, w, h, fc=PANEL, ec=PANEL_EDGE, lw=0.6, r=0.05, ls="-", z=1, alpha=1.0):
    p = FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad=0,rounding_size={r}", fc=fc, ec=ec, lw=lw, ls=ls, zorder=z,
                       alpha=alpha)
    ax.add_patch(p)
    return p


def text(ax, x, y, s, size=6.5, color=None, ha="center", va="center", weight="normal", z=6, **kw):
    return ax.text(x, y, s, fontsize=size, color=color or st.DARK, ha=ha, va=va, fontweight=weight, zorder=z, **kw)


def arrow(ax, p0, p1, color=None, lw=0.9, rad=0.0, head=5.5, style="-|>", z=5, ls="-", shrink=0.0):
    a = FancyArrowPatch(p0, p1, arrowstyle=style, mutation_scale=head, color=color or st.DARK, lw=lw, zorder=z,
                        connectionstyle=f"arc3,rad={rad}", linestyle=ls, shrinkA=shrink * 72, shrinkB=shrink * 72,
                        joinstyle="miter", capstyle="butt")
    ax.add_patch(a)
    return a


def pill(ax, x, y, s, fc, color="white", size=6.0, ha="left", weight="bold", pad=0.18, z=7):
    return ax.text(x, y, s, fontsize=size, color=color, ha=ha, va="center", fontweight=weight, zorder=z,
                   bbox=dict(boxstyle=f"round,pad={pad},rounding_size=0.3", fc=fc, ec="none"))


# ------------------------------------------------------------------ Lucide icons as vector paths
def _num(v):
    return float(re.sub("[^0-9.eE+-]", "", v))


def _elems(name):
    svg = open(os.path.join(ICONS, name + ".svg")).read()
    out = []
    for tag, attrs in re.findall(r"<(path|rect|circle|line|polyline|ellipse)\b([^>]*)/?>", svg):
        a = dict(re.findall(r'([\w-]+)="([^"]*)"', attrs))
        if tag == "path":
            out.append(parse_path(a["d"]))
        elif tag == "rect":
            x, y, w, h = (_num(a.get(k, "0")) for k in ("x", "y", "width", "height"))
            r = _num(a.get("rx", a.get("ry", "0")))
            if r > 0:
                d = (f"M{x + r},{y} H{x + w - r} A{r},{r} 0 0 1 {x + w},{y + r} V{y + h - r} A{r},{r} 0 0 1 {x + w - r},{y + h} "
                     f"H{x + r} A{r},{r} 0 0 1 {x},{y + h - r} V{y + r} A{r},{r} 0 0 1 {x + r},{y} Z")
            else:
                d = f"M{x},{y} H{x + w} V{y + h} H{x} Z"
            out.append(parse_path(d))
        elif tag in ("circle", "ellipse"):
            cx, cy = _num(a["cx"]), _num(a["cy"])
            rx = _num(a.get("r", a.get("rx", "1"))); ry = _num(a.get("r", a.get("ry", "1")))
            t = np.linspace(0, 2 * np.pi, 49)
            out.append(Path(np.c_[cx + rx * np.cos(t), cy + ry * np.sin(t)]))
        elif tag == "line":
            out.append(Path([(_num(a["x1"]), _num(a["y1"])), (_num(a["x2"]), _num(a["y2"]))]))
        elif tag == "polyline":
            pts = np.array([float(v) for v in re.split(r"[ ,]+", a["points"].strip())]).reshape(-1, 2)
            out.append(Path(pts))
    return out


def icon(ax, name, x, y, size, color=None, lw=None, z=7):
    """Lucide icon centred at (x, y), size in inches; stroke width scales with size (2/24 of the icon)."""
    fig = ax.figure
    s = size / 24.0
    tr = Affine2D().translate(-12, -12).scale(s, -s).translate(x, y)
    lw = lw if lw is not None else 2.0 / 24 * size * 72
    for p in _elems(name):
        ax.add_patch(PathPatch(tr.transform_path(p), fill=False, ec=color or st.DARK, lw=lw, capstyle="round",
                               joinstyle="round", zorder=z))


def snowflake(ax, x, y, r=0.045, color="#8C96A6", lw=0.6, z=7):
    for k in range(3):
        a = np.pi / 3 * k
        ax.plot([x - r * np.cos(a), x + r * np.cos(a)], [y - r * np.sin(a), y + r * np.sin(a)], color=color, lw=lw,
                solid_capstyle="round", zorder=z)
        for sgn in (1, -1):
            ex, ey = x + sgn * r * np.cos(a), y + sgn * r * np.sin(a)
            for b in (a + 0.6, a - 0.6):
                ax.plot([ex, ex - sgn * 0.35 * r * np.cos(b)], [ey, ey - sgn * 0.35 * r * np.sin(b)], color=color, lw=lw * 0.9,
                        solid_capstyle="round", zorder=z)


def car(ax, x, y, L=0.30, Wd=0.14, color=st.BLUE, yaw=0.0, alpha=1.0, z=6, brake=False):
    """Top-down car centred at (x, y), heading yaw (rad, 0 = +x)."""
    tr = Affine2D().rotate(yaw).translate(x, y) + ax.transData
    ax.add_patch(FancyBboxPatch((-L / 2, -Wd / 2), L, Wd, boxstyle=f"round,pad=0,rounding_size={Wd * 0.32}", fc=color,
                                ec="none", alpha=alpha, zorder=z, transform=tr))
    ax.add_patch(Polygon([[L * 0.12, -Wd * 0.36], [L * 0.30, -Wd * 0.30], [L * 0.30, Wd * 0.30], [L * 0.12, Wd * 0.36]],
                         closed=True, fc="white", ec="none", alpha=0.55 * alpha, zorder=z + 0.1, transform=tr))
    ax.add_patch(Polygon([[-L * 0.34, -Wd * 0.30], [-L * 0.24, -Wd * 0.33], [-L * 0.24, Wd * 0.33], [-L * 0.34, Wd * 0.30]],
                         closed=True, fc="white", ec="none", alpha=0.4 * alpha, zorder=z + 0.1, transform=tr))
    if brake:
        for sy in (-1, 1):
            ax.add_patch(Rectangle((-L / 2 - 0.004, sy * Wd * 0.30 - 0.012), 0.022, 0.024, fc=st.RED, ec="none", zorder=z + 0.2,
                                   transform=tr))


def road(ax, x0, x1, y_mid, lane=0.22, n=2, fc="#E4E7EC", line="#FFFFFF", edge="#B9C0CA", z=1):
    """Straight road with n lanes, centre at y_mid; returns lane-centre y values (bottom to top)."""
    h = lane * n; y0 = y_mid - h / 2
    ax.add_patch(Rectangle((x0, y0), x1 - x0, h, fc=fc, ec="none", zorder=z))
    for yy in (y0, y0 + h):
        ax.plot([x0, x1], [yy, yy], color=edge, lw=0.8, zorder=z + 0.1, solid_capstyle="butt")
    for k in range(1, n):
        ax.plot([x0, x1], [y0 + k * lane] * 2, color=line, lw=0.9, ls=(0, (4, 3)), zorder=z + 0.1)
    return [y0 + lane * (k + 0.5) for k in range(n)]


def thumb(ax, img, x, y, w, h=None, crop=None, ec=None, lw=0.8, z=3):
    """Raster image placed at (x, y) bottom-left with width w (inches); returns its height."""
    from PIL import Image
    im = Image.open(img).convert("RGB")
    if crop:
        im = im.crop(crop)
    h = h if h is not None else w * im.height / im.width
    ax.imshow(np.asarray(im), extent=(x, x + w, y, y + h), zorder=z, interpolation="lanczos", aspect="auto")
    if ec:
        ax.add_patch(Rectangle((x, y), w, h, fill=False, ec=ec, lw=lw, zorder=z + 0.1))
    return h


def save(fig, out_pdf, prev_png=None, dpi=300, pdf_dpi=None):
    """Save via a local temp folder, then copy into the project with retries (helps on synced folders)."""
    import shutil, tempfile, time
    tmp = tempfile.mkdtemp(dir=os.environ.get("FIG_TMP") or None)
    jobs = [(out_pdf, {"dpi": pdf_dpi} if pdf_dpi else {})] + ([(prev_png, {"dpi": dpi})] if prev_png else [])
    for dst, kw in jobs:
        src = os.path.join(tmp, os.path.basename(dst))
        fig.savefig(src, **kw)
        os.makedirs(os.path.dirname(dst) or ".", exist_ok=True)
        for k in range(5):
            try:
                shutil.copyfile(src, dst)
                break
            except (TimeoutError, OSError):
                time.sleep(2 + 2 * k)
        else:
            raise RuntimeError(f"could not write {dst}")
        assert os.path.getsize(dst) == os.path.getsize(src), dst


def grad_text(ax, x, y, word, size, c0=st.BLUE, c1=st.GREEN, weight="bold", va="center", z=8):
    """Word with a left-to-right colour gradient (the method's short name), left-aligned at (x, y); returns its right end."""
    from matplotlib.colors import LinearSegmentedColormap
    cm = LinearSegmentedColormap.from_list("g", [c0, c1])
    r = ax.figure.canvas.get_renderer(); inv = ax.transData.inverted(); xx = x
    for k, ch in enumerate(word):
        t = ax.text(xx, y, ch, fontsize=size, fontweight=weight, color=cm(k / max(1, len(word) - 1)), va=va, ha="left",
                    zorder=z)
        xx = t.get_window_extent(renderer=r).transformed(inv).x1
    return xx


def text_w(ax, s, size, weight="normal"):
    """Width of a string in data units (inches on a canvas())."""
    r = ax.figure.canvas.get_renderer()
    t = ax.text(0, 0, s, fontsize=size, fontweight=weight); w = t.get_window_extent(renderer=r).transformed(ax.transData.inverted()).width
    t.remove()
    return w


def logo(ax, x, y, h, path=None, z=8):
    """The method's logo (the raster inside analysis/logo.pdf, with its alpha mask), left edge at x, vertically
    centred at y, height h (inches); returns its right end."""
    import fitz
    path = path or os.path.join(os.path.dirname(os.path.abspath(__file__)), "logo.pdf")
    d = fitz.open(path)
    xref, smask = d[0].get_images(full=True)[0][:2]
    from io import BytesIO
    from PIL import Image
    pix = fitz.Pixmap(d, xref)
    if smask:
        pix = fitz.Pixmap(pix, fitz.Pixmap(d, smask))
    # via PNG: MuPDF samples are premultiplied, the PNG has straight alpha; white under transparent pixels avoids dark fringes
    a = np.asarray(Image.open(BytesIO(pix.tobytes("png"))).convert("RGBA")).copy()
    a[a[..., 3] == 0, :3] = 255
    w = h * a.shape[1] / a.shape[0]
    # 'none': the PDF embeds the full-resolution logo unsampled (crisp at any zoom)
    ax.imshow(a, extent=(x, x + w, y - h / 2, y + h / 2), zorder=z, interpolation="none", aspect="auto")
    return x + w
