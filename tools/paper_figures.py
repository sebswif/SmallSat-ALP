"""Rebuild the paper's vector figures from DarkNESS-LE (tested at fe96808).

    python tools/paper_figures.py path/to/DarkNESS-LE
    python tools/paper_figures.py path/to/DarkNESS-LE --geometry-only

Use that repository's Python dependencies. Its trade_results.json must contain
the one-year study. The 30 s example orbit is computed separately as in fig_trade.
"""

import argparse
import json
from pathlib import Path
import sys

import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
FIGURES = ROOT / "figures"
NAMES = ("Bare CCD", "30 cm 6U", "40 cm 8U", "60 cm linear 6U")
COLORS = ("#202329", "#b44413", "#007965", "#164d9b")
STYLES = ("-", (0, (4, 1.7)), (0, (3, 1.4, 1, 1.4)), (0, (1.2, 1.25)))
MARKERS = ("o", "^", "s", "D")
WIDTH = 3.125  # 6.5 inch text block, two columns with a 0.25 inch gutter


def study_data(repo):
    sys.path.insert(0, str(repo.resolve()))
    from output import fig_trade

    data = json.loads((repo / "output/trade_results.json").read_text())
    settings, results = data["settings"], data["results"]
    expected = dict(g=1e-10, h=500, inc=51.6, epochs=4, years=1, step=60,
                    thickness=50, emin=1, emax=10, ne=32, goes=0, live=1)
    if any(settings[key] != val for key, val in expected.items()):
        raise ValueError("trade_results.json settings differ from the paper")
    energy = np.geomspace(settings["emin"], settings["emax"], settings["ne"])
    configs = fig_trade.payloads(energy, settings["thickness"])
    if configs.keys() != results.keys() or len(configs) != len(NAMES):
        raise ValueError("Inconsistent payloads")
    limits = np.array([results[key]["g_limit"] for key in configs])
    np.testing.assert_array_equal(np.round(limits / 1e-10, 2), [2.72, 2.21, 2.05, 1.86])
    areas = [fig_trade.signal_area(p, energy) for p in configs.values()]
    flux = fig_trade.axion_flux(energy, settings["g"])

    # Reuse the exact orbit, observing mask and rates behind the original plot.
    # Extract data coordinates before rendering, without resampling the curves.
    fig = fig_trade.fig_orbit(energy, configs, save=False)
    geometry, background, signal = fig.axes
    minutes, altitude = geometry.lines[0].get_data()
    rates = []
    for panel in (background, signal):
        if tuple(line.get_label() for line in panel.lines) != fig_trade.PANEL_LABELS:
            raise ValueError("Unexpected order of orbit series")
        for line in panel.lines:
            np.testing.assert_array_equal(line.get_xdata(), minutes)
        rates.append([line.get_ydata() for line in panel.lines])
    plt.close(fig)
    return dict(energy=energy, flux=flux, areas=np.array(areas), minutes=minutes,
                altitude=altitude, rates=np.array(rates), limits=limits,
                cast=fig_trade.CAST_2024)


def save(fig, name):
    fig.savefig(FIGURES / f"fig_{name}.pdf", metadata={"CreationDate": None})
    plt.close(fig)


def curves(ax, x, series):
    for name, color, style, y in zip(NAMES, COLORS, STYLES, series, strict=True):
        ax.plot(x, y, label=name, color=color, ls=style, lw=1.05)


def key(fig, ax):
    # Read across the two rows in the order used in Table 1.
    handles, labels = ax.get_legend_handles_labels()
    order = [0, 2, 1, 3]
    fig.legend([handles[i] for i in order], [labels[i] for i in order],
               loc="upper center", ncol=2, borderaxespad=0, frameon=False,
               handlelength=2.5, columnspacing=1.6, labelspacing=.25, handletextpad=.5)


def optic():
    """Two projections of a square pore and schematic detector intercepts."""
    fig = plt.figure(figsize=(WIDTH, 1.98))
    ax = fig.add_axes([0, 0, 1, 1], xlim=(0, 225), ylim=(0, 143))
    ax.axis("off")
    for y, title in [(102, r"$x$–$z$"), (72, r"$y$–$z$"), (36, "Focal" + "\nplane")]:
        ax.text(15, y, title, ha="center", va="center")
    for i, label in enumerate(("Unfocused", "Cross arm", "Central spot")):
        x = 62 + 64*i
        # Match the original optic illustration in the manuscript.
        color = ("#414850", "#007cba", "#b51d28")[i]
        ax.text(x, 135, ("0 reflections", "1 reflection", "2 reflections")[i],
                ha="center", va="center", weight="bold")
        for j, y in enumerate((102, 72)):
            for wall in (y-9, y+9):
                ax.plot([x-22, x+22], [wall, wall], color="#65717b", lw=1.3)
            # Reflections in orthogonal planes occur at distinct axial positions.
            if i > j:
                hit = x - 5 + 12*j
                path = [(x-27, y+9-.38*(hit-x+27)), (hit, y+9),
                        (x+27, y+9-.38*(x+27-hit))]
                ax.plot(hit, y+9, "o", ms=3, color=color)
            else:
                path = [(x-27, y-5), (x+27, y+5)]
            ax.plot(*zip(*path), color=color, lw=1)
            ax.annotate("", path[-1], path[-2], arrowprops=dict(
                arrowstyle="-|>", color=color, lw=1, shrinkB=0, mutation_scale=6))
        ax.add_patch(plt.Rectangle((x-16, 20), 32, 32, ec="#7c8791", fc="none", lw=.55))
        ax.plot([x-14, x+14], [36, 36], color="#c5cdd2", lw=2.3)
        ax.plot([x, x], [22, 50], color="#c5cdd2", lw=2.3)
        ax.plot(x + (10, 0, 0)[i], 36 + (9, 10, 0)[i],
                marker=MARKERS[i], color=color, ms=4.3)
        ax.text(x, 9, label, ha="center", va="center")
    save(fig, "lobster_eye")


def geometry_data(repo):
    """Use the study's Sun–dipole plane, 4-degree sampling and IGRF ray integral."""
    sys.path.insert(0, str(repo.resolve()))
    from output import fig_geometry as geo

    t = geo.Time(geo.TIME)
    sun = geo.sun_direction(t)
    g, h = geo.load_igrf(t.decimalyear)
    up = -np.array([g[1, 1], h[1, 1], g[1, 0]])
    up /= np.linalg.norm(up)
    side = sun - (sun @ up) * up
    basis = np.column_stack((side / np.linalg.norm(side), up))
    rays = []
    for angle in np.deg2rad(np.arange(0, 360, geo.STEP_DEG)):
        r = geo.R_ORBIT * (np.cos(angle) * basis[:, 0] + np.sin(angle) * up)
        if r @ sun >= 0 or np.linalg.norm(np.cross(r, sun)) >= geo.R_SHELL:
            continue
        ray = geo.los(r, sun, t, n=201, report=False)
        start, end = ray["path_ecef_km"][[0, -1]] @ basis
        field = ray["B_ecef_T"][0]
        rays.append((*start, *end, *(field @ basis / np.linalg.norm(field)),
                     ray["distance_km"][-1], ray["amplitude_Tm"]))
    return dict(rays=np.array(rays), sun=sun @ basis, earth=geo.R_EARTH_KM,
                orbit=geo.R_ORBIT, shell=geo.R_SHELL)


def geometry(rays, sun, earth, orbit, shell):
    """Set the map and its annotation column in points at final print size."""
    fig = plt.figure(figsize=(WIDTH, 221/72))
    ax = fig.add_axes([0, 0, 1, 1], xlim=(0, 225), ylim=(0, 221), aspect="equal")
    ax.set_axis_off()
    center = np.array([197., 126.])
    scale = .0119
    start = center + scale * rays[:, :2]
    end = center + scale * rays[:, 2:4]
    length, integral = rays[:, -2:].T
    upper = rays[:, 1] > 0
    high = np.argmax(np.where(upper, length, -np.inf))
    low = np.argmax(np.where(~upper, length, -np.inf))
    labels = [
        (high, "Upper grazing ray", 209),
        (np.argmin(np.where(upper, integral, np.inf)), "Upper blind spot", 179),
        (np.argmin(length), "Near-nadir ray", 145),
        (np.argmin(np.where(~upper, integral, np.inf)), "Lower blind spot", 105),
        (low, "Lower grazing ray", 58),
    ]
    norm = mpl.colors.LogNorm(integral.min(), integral.max())
    cmap = mpl.colormaps["viridis"]
    ink = "#182632"

    # Sparse ideal dipole guides. The colored rays use the full IGRF.
    lat = np.linspace(-np.pi/2, np.pi/2, 800)
    for radius in (1.09, 1.25, 1.5, 1.85, 2.4, 3.3, 5, 9, 18, 50):
        r = radius * earth * np.cos(lat)**2
        keep = (r > earth) & (r*np.cos(lat) < 9550) & (center[1]+scale*r*np.sin(lat) > 44)
        r = np.where(keep, r, np.nan)
        ax.plot(center[0]-scale*r*np.cos(lat), center[1]+scale*r*np.sin(lat),
                color="#bfd1de", lw=.42, zorder=0)
    for radius, fill, edge, style in [(earth, "#e5ebef", "none", "-"),
                                      (shell, "none", "#546773", ":"),
                                      (orbit, "none", "#546773", "-")]:
        ax.add_patch(plt.Circle(center, scale*radius, fc=fill, ec=edge, ls=style, lw=.55))
    for sign in (-1, 1):
        tangent = center + sign * scale * shell * np.array([-sun[1], sun[0]])
        ax.plot(*np.vstack((tangent, tangent - 93*sun)).T, ls=(0, (3, 2)),
                color="#5e6972", lw=.6)
    ax.plot([center[0]]*2, [44, 214], color="#587891", ls="-.", lw=.65)
    ax.text(192, 125, "Dipole axis", rotation=90, ha="center", va="center",
            fontsize=8, color="#405e75")
    ax.text(158, 138, "Earth", fontsize=11, ha="center", color=ink)
    tail = np.array([145, 122])
    ax.annotate("", tail+31*sun, tail, arrowprops=dict(
        arrowstyle="-|>", color="#ad5900", lw=1.4, shrinkA=0, shrinkB=0))
    ax.text(159, 104, "To Sun", fontsize=8.5, ha="center", color="#874500")

    selected = {i for i, _, _ in labels}
    for i, (a, b) in enumerate(zip(start, end)):
        ax.plot(*np.vstack((a, b)).T, color=cmap(norm(integral[i])),
                lw=2.15 if i in selected else 1.35, solid_capstyle="butt", zorder=3)
        # Leave room around the leaders and avoid covering colored ray starts.
        if i in (5, 8, 13, 15, 19, 22, 26, 29, 31):
            loc = a + (a-center) * .052
            half = 3.7*rays[i, 4:6]
            ax.annotate("", loc+half, loc-half, arrowprops=dict(
                arrowstyle="-|>", color="#b72524", lw=.76, mutation_scale=5,
                shrinkA=0, shrinkB=0), zorder=4)
    for i, label, y in labels:
        a = start[i]
        ax.text(1, y+2.5, label, fontsize=8.5, weight="bold", color=ink)
        value = f"{integral[i]:.2f}" if integral[i] < 10 else f"{integral[i]:.3g}"
        if i in (high, low):
            value = f"{integral[i]:.0f}"
        ax.text(1, y-7.7, f"({length[i]:.0f} km, {value} T m)", fontsize=8, color=ink)
        ax.plot([73, a[0]-20, a[0]], [y, y, a[1]], lw=.6, color="#394956", zorder=5)
        ax.plot(*a, marker="o", ms=3.7, mec=ink, mew=.65,
                mfc=cmap(norm(integral[i])), zorder=6)
    ax.plot([1, 1+2000*scale], [34, 34], marker="|", ms=4, lw=.9, color=ink)
    ax.text(29, 34, "2000 km", va="center", fontsize=7.5)
    ax.plot([75, 88], [34, 34], color="#a4bdcf", lw=.8)
    ax.text(91, 34, "Dipole field lines", va="center", fontsize=7.5)
    ax.annotate("", (174, 34), (158, 34), arrowprops=dict(
        arrowstyle="-|>", color="#b72524", lw=.85, mutation_scale=6))
    ax.text(176, 34, "Local field", va="center", fontsize=7.5)
    cax = fig.add_axes([82/225, 16/221, 140/225, 6/221])
    bar = fig.colorbar(mpl.cm.ScalarMappable(norm=norm, cmap=cmap),
                       cax=cax, orientation="horizontal")
    ticks = [1, 2, 5, 10, 20, 50]
    bar.set_ticks(ticks, labels=ticks)
    bar.ax.tick_params(direction="out", length=2)
    bar.minorticks_off()
    ax.text(1, 18, "Field integral (T m)", va="center", fontsize=8.5, color=ink)
    save(fig, "geometry")


def area(d):
    fig, (top, bottom) = plt.subplots(2, 1, sharex=True, figsize=(WIDTH, 2.75),
                                     height_ratios=(1, 1.6))
    fig.subplots_adjust(left=.185, right=.961, top=.855, bottom=.133, hspace=.11)
    e = d["energy"]
    top.plot(e, d["flux"]/1e10, color="#202329", lw=1.15)
    top.set(ylim=(0, 10.5), yticks=[0, 4, 8], ylabel=r"$\mathrm{d}\Phi_a/\mathrm{d}E$")
    top.text(.98, .96, r"$[10^{10}\ \mathrm{cm}^{-2}\,\mathrm{s}^{-1}\,\mathrm{keV}^{-1}]$",
             ha="right", va="top", transform=top.transAxes, fontsize=7.5)
    curves(bottom, e, d["areas"])
    bottom.set(xscale="log", yscale="log", xlim=(1, 10),
               ylabel=r"$A_{\rm eff}$ (cm$^2$)", xlabel=r"Energy $E$ (keV)")
    ticks = [1, 2, 3, 4, 5, 6, 8, 10]
    bottom.set_xticks(ticks, labels=ticks)
    bottom.yaxis.set_minor_locator(mpl.ticker.LogLocator(subs=(2, 5)))
    bottom.xaxis.set_minor_formatter(mpl.ticker.NullFormatter())
    for ax in (top, bottom):
        ax.axvline(3, color="#a1a7ab", lw=.55, ls=":", zorder=0)
    fig.align_ylabels()
    key(fig, bottom)
    save(fig, "area")


def orbit(d):
    t, rates = d["minutes"], d["rates"]
    idx = np.flatnonzero(np.isfinite(rates[0, 0]))
    if not idx.size or not np.all(np.diff(idx) == 1) or not np.all(rates[:, :, idx] > 0):
        raise ValueError("Expected one continuous observing window with positive rates")
    np.testing.assert_allclose(np.diff(t[idx]), .5)
    lo, hi = t[idx[0]] - .25, t[idx[-1]] + .25
    fig = plt.figure(figsize=(WIDTH, 3.55))
    grid = fig.add_gridspec(4, 1, height_ratios=[1, .08, 1.16, 1.25],
                            left=.23, right=.96, top=.855, bottom=.098, hspace=.18)
    axes = [fig.add_subplot(grid[row]) for row in (0, 2, 3)]
    top, mid, bottom = axes
    top.axvspan(lo, hi, color="#d8e3ea", lw=0)
    top.plot(t, d["altitude"], color=COLORS[0], lw=1)
    top.axhline(120, color="#444b51", lw=.65, ls="--")
    top.text(.975, .67, "120 km", fontsize=7, ha="right", transform=top.transAxes)
    top.set(xlim=(0, t[-1]), ylim=(-3400, 850), xticks=np.arange(0, 91, 15),
            yticks=[-3000, -1500, 0], ylabel="Tangent\naltitude (km)")
    top.xaxis.tick_top()
    top.text(-.065, 1.045, r"$t$ (min)", ha="right", va="bottom",
             transform=top.transAxes, fontsize=7.5)
    for edge, side in ((lo, 0), (hi, 1)):
        fig.add_artist(mpl.patches.ConnectionPatch(
            xyA=(edge, 0), coordsA=top.get_xaxis_transform(),
            xyB=(side, 1), coordsB=mid.transAxes, color="#8495a0", lw=.6))
    for ax, values, label in zip((mid, bottom), rates, ("Background", "ALP signal")):
        curves(ax, t, values)
        ax.set(yscale="log", xlim=(lo, hi), ylabel=label + "\n" + r"(counts s$^{-1}$)")
        ax.xaxis.set_major_locator(mpl.ticker.MultipleLocator(5))
        ax.yaxis.set_major_locator(mpl.ticker.LogLocator(numticks=10))
        ax.yaxis.set_minor_locator(mpl.ticker.NullLocator())
    mid.tick_params(labelbottom=False)
    bottom.set_xlabel("Time since epoch (min)")
    fig.align_ylabels()
    key(fig, mid)
    save(fig, "orbit")


def limits(d):
    fig, ax = plt.subplots(figsize=(WIDTH, 1.52))
    fig.subplots_adjust(left=.31, right=.955, top=.753, bottom=.24)
    cast = d["cast"] / 1e-10
    ax.set(xlim=(0, 3.16), ylim=(3.5, -.5), yticks=range(4), yticklabels=NAMES,
           xlabel=r"$g_{95}$ ($10^{-10}$ GeV$^{-1}$)")
    ax.tick_params(axis="y", length=0)
    ax.xaxis.set_major_locator(mpl.ticker.MultipleLocator(.5))
    ax.grid(False, axis="y")
    ax.grid(True, axis="x")
    # Use a light fill so the CAST reference stays visible across every bar.
    fills = [.56 + .44 * np.array(mpl.colors.to_rgb(c)) for c in COLORS]
    bars = ax.barh(range(4), d["limits"] / 1e-10, height=.54,
                   color=fills, edgecolor=COLORS, linewidth=.65)
    ax.bar_label(bars, fmt="%.2f", padding=2, fontsize=7.5,
                 bbox=dict(facecolor="white", edgecolor="none", pad=.4))
    ax.axvline(cast, color="#15191d", lw=.95, ls=(0, (3, 1.8)))
    ratio = ax.secondary_xaxis("top", functions=(lambda x: x/cast, lambda y: y*cast))
    ratio.set_xticks(range(1, 6))
    ratio.set_xlabel(r"$g_{95}$ / CAST 2024 limit")
    save(fig, "limits")


def paper_style():
    # Isolate the manuscript settings from the study's screen-plot defaults.
    mpl.rcdefaults()
    mpl.rcParams.update({
        "font.family": "STIXGeneral", "mathtext.fontset": "stix",
        "pdf.fonttype": 42, "font.size": 8.5, "axes.labelsize": 8.5,
        "legend.fontsize": 8, "xtick.labelsize": 7.5, "ytick.labelsize": 7.5,
        "axes.linewidth": .6, "axes.labelpad": 2, "axes.edgecolor": "#373d42",
        "xtick.direction": "in", "ytick.direction": "in",
        "xtick.major.width": .6, "ytick.major.width": .6,
        "xtick.major.size": 3, "ytick.major.size": 3,
        "xtick.major.pad": 2.5, "ytick.major.pad": 2.5,
        "axes.grid": True, "axes.grid.axis": "y", "axes.axisbelow": True,
        "grid.color": "#d4d9dc", "grid.linewidth": .4,
    })


def render(d):
    paper_style()
    optic()
    area(d)
    orbit(d)
    limits(d)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("repo", type=Path, help="DarkNESS-LE repository root")
    parser.add_argument("--geometry-only", action="store_true", help="Only rebuild Figure 3")
    args = parser.parse_args()
    if not args.geometry_only:
        render(study_data(args.repo))
    paper_style()
    geometry(**geometry_data(args.repo))
