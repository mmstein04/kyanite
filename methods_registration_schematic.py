"""
methods_registration_schematic.py

Methods-section schematic for one example grain: how raw CL + XRF data become
the co-registered, grain-masked per-pixel pairs that the ML models train on.

Three columns, left to right:
  1. Inputs     — (a) raw CL image, (b) raw XRF reference map (the one
                  control points were picked on), with the saved cpselect
                  control points drawn as dots on both
  2. Registration — (c) CL warped onto the XRF pixel grid, (d) grain mask
  3. Training pairs — (e) masked CL, (f) masked XRF map

Reads only files CL_EPMA_registration.m already wrote — nothing is re-fit:
  inputs/cl/<grain>_CL_color.<ext>, inputs/maps/<grain>/<grain>_<REF>.tif,
  figs/data/<grain>_controlpoints.mat, figs/<grain>_CL_registered[_color].tif,
  figs/data/<grain>_mask.tif

Panel b (raw XRF) uses the 0–97th percentile whole-map stretch the reference
map was shown with in cpselect (CL_EPMA_registration.m's display_pct). The masked
XRF color range (panel f) comes from xrf_display.py's
display_range() — saturation filter + log-space MAD (MAD_K_HI = 4), the same
thresholds kyanite_figures.py/kyanite_pca.py use to exclude outliers. In a map
those pixels are clamped to the end colors rather than removed (the colorbar
grows an extend arrow when that happens).

Output: figs/methods/<grain>_registration_schematic.png (+ .pdf)
"""

from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
import tifffile
from PIL import Image
from scipy.io import loadmat
from matplotlib.lines import Line2D
import matplotlib.patheffects as pe
from mpl_toolkits.axes_grid1.inset_locator import inset_axes

from kyanite_palette import ORANG, SEQUENTIAL_CMAP
from xrf_display import (display_range, read_units_from_sidecar, read_pixel_um_from_sidecar,
                         MAD_K_LO, MAD_K_HI)

# =============================================================================
# PARAMETERS
# =============================================================================
_REPO_ROOT = Path(__file__).resolve().parent

GRAIN_ID    = 'NA-CM-G12B7-02'   # lowest registration RMSE of the project (1.8 px)
REF_MAP     = 'Cr_Ka'            # the fixed reference control points were picked on
                                 # (see figs/diagnostics/<grain>_analysis_log.txt)
FINAL_MAP   = 'Cr_Ka'            # element shown in the final masked pair (panel f)

CL_DIR      = _REPO_ROOT / 'inputs' / 'cl'
MAPS_DIR    = _REPO_ROOT / 'inputs' / 'maps'
FIGS_DIR    = _REPO_ROOT / 'figs'
DATA_DIR    = _REPO_ROOT / 'figs' / 'data'
OUTPUT_DIR  = _REPO_ROOT / 'figs' / 'methods'

CL_CMAP        = 'viridis'       # masked CL (panel e) — the grayscale CL the models use
XRF_CMAP       = 'gray'          # raw XRF map (panel b)
FINAL_XRF_CMAP = SEQUENTIAL_CMAP # masked XRF map (panel f) — project default ('inferno')
REF_DISPLAY_PCT = (0, 97)        # panel b stretch — must match CL_EPMA_registration.m's display_pct
                                 # (logged as "Display stretch" in <grain>_analysis_log.txt)
MASK_COLOR     = 'black'         # grain-mask fill in panel d
CP_COLOR       = ORANG
CP_SIZE        = 30
SCALEBAR_UM    = 200
PANEL_H_IN     = 3.0             # height of each image panel
GAP_W_IN       = 0.15            # spacing between columns
CBAR_W_IN      = 0.85            # room for a colorbar + its tick labels and label
FONT_SIZE      = 9
SAVE_PDF       = True
FIG_DPI        = 300

# =============================================================================


def find_cl_raw(grain_id):
    hits = sorted(CL_DIR.glob(f'{grain_id}_CL_color.*'))
    if not hits:
        raise FileNotFoundError(f'No raw CL image for {grain_id} in {CL_DIR}')
    return hits[0]


def el_label(tag):
    el, line = tag.split('_')
    return f'{el} K{"α" if line == "Ka" else line[1:]}'


def add_scalebar(ax, px_um, nrows, ncols, color='black', outline=None):
    """outline: contrasting edge color, for a bar drawn over image data."""
    sb_px = SCALEBAR_UM / px_um
    mx, my = 0.05 * ncols, 0.05 * nrows
    bar_h = max(3, round(nrows * 0.012))
    x1, y1 = ncols - mx - sb_px, nrows - my - bar_h
    ax.add_patch(plt.Rectangle((x1, y1), sb_px, bar_h, facecolor=color,
                               edgecolor=outline or 'none', linewidth=0.8))
    txt = ax.text(x1 + sb_px / 2, y1 - bar_h, f'{SCALEBAR_UM:g} µm', color=color,
                  fontsize=FONT_SIZE - 1, ha='center', va='bottom')
    if outline:
        txt.set_path_effects([pe.withStroke(linewidth=2, foreground=outline)])


def draw_control_points(ax, pts):
    """pts: MATLAB cpselect (x, y), 1-based -> matplotlib 0-based pixel centres."""
    xy = pts - 1.0
    ax.scatter(xy[:, 0], xy[:, 1], s=CP_SIZE, facecolor=CP_COLOR, edgecolor='white',
               linewidth=0.8, zorder=3)


def add_colorbar(fig, ax, im, label, extend='neither'):
    cax = inset_axes(ax, width='4%', height='80%', loc='center left',
                     bbox_to_anchor=(1.03, 0, 1, 1), bbox_transform=ax.transAxes, borderpad=0)
    cb = fig.colorbar(im, cax=cax, extend=extend)
    cb.set_label(label, fontsize=FONT_SIZE - 1)
    cb.ax.tick_params(labelsize=FONT_SIZE - 2)
    return cb


def extend_flag(vals, vmin, vmax):
    lo, hi = bool((vals < vmin).any()), bool((vals > vmax).any())
    return {(False, False): 'neither', (True, False): 'min',
            (False, True): 'max', (True, True): 'both'}[(lo, hi)]


def panel_title(ax, letter, text):
    ax.set_title(f'({letter}) {text}', fontsize=FONT_SIZE + 1, loc='left')


def main():
    plt.rcParams['font.size'] = FONT_SIZE
    g = GRAIN_ID

    # --- load ---------------------------------------------------------------
    cl_raw_path = find_cl_raw(g)
    cl_raw = np.asarray(Image.open(cl_raw_path).convert('RGB'))
    ref_path = MAPS_DIR / g / f'{g}_{REF_MAP}.tif'
    final_path = MAPS_DIR / g / f'{g}_{FINAL_MAP}.tif'
    ref_raw = tifffile.imread(str(ref_path)).astype(np.float64)
    final_raw = tifffile.imread(str(final_path)).astype(np.float64)
    cp = loadmat(str(DATA_DIR / f'{g}_controlpoints.mat'))
    moving, fixed = cp['moving_pts'], cp['fixed_pts']
    cl_reg_color = tifffile.imread(str(FIGS_DIR / f'{g}_CL_registered_color.tif'))
    cl_reg = tifffile.imread(str(FIGS_DIR / f'{g}_CL_registered.tif')).astype(np.float64) / 65535.0
    mask = tifffile.imread(str(DATA_DIR / f'{g}_mask.tif')) > 128

    if cl_reg.shape != ref_raw.shape or mask.shape != ref_raw.shape:
        raise ValueError(f'Registered CL {cl_reg.shape} / mask {mask.shape} do not match the '
                         f'XRF grid {ref_raw.shape}')
    nrows, ncols = ref_raw.shape

    px_um = read_pixel_um_from_sidecar(ref_path)
    ref_units = read_units_from_sidecar(ref_path) or 'counts'
    final_units = read_units_from_sidecar(final_path) or 'counts'

    print(f'{g}: raw CL {cl_raw.shape[1]}×{cl_raw.shape[0]} px ({cl_raw_path.name}), '
          f'XRF grid {ncols}×{nrows} px at {px_um} µm/px, {len(moving)} control point pairs, '
          f'{int(mask.sum()):,} grain-mask px')

    # --- display ranges (xrf_display.py convention) -------------------------
    ref_vals = ref_raw[np.isfinite(ref_raw)]
    # raw map: the same whole-map percentile stretch CL_EPMA_registration.m's
    # pct_stretch(epma_ref, display_pct(1), display_pct(2)) showed in cpselect
    ref_vmin, ref_vmax = (float(v) for v in np.percentile(ref_vals, REF_DISPLAY_PCT))

    final_in = final_raw[mask & np.isfinite(final_raw)]
    fin_vmin, fin_vmax = display_range(final_in, f'{FINAL_MAP} (in mask)', MAD_K_LO, MAD_K_HI)
    n_clamped = int((final_in > fin_vmax).sum() + (final_in < fin_vmin).sum())
    print(f'{FINAL_MAP} masked display range {fin_vmin:.4g}–{fin_vmax:.4g} {final_units}; '
          f'{n_clamped:,} in-mask px ({n_clamped / final_in.size:.2%}) clamped')

    # --- layout: 2 rows x 3 columns ------------------------------------------
    # Each axes box is sized to its own image (so colorbars sit right against
    # the image), left-aligned in its column; a column is as wide as its widest
    # panel plus colorbar.
    xrf_w = PANEL_H_IN * ncols / nrows
    cl_w = PANEL_H_IN * cl_raw.shape[1] / cl_raw.shape[0]
    panel_w = {(0, 0): cl_w, (0, 1): xrf_w, (1, 0): xrf_w, (1, 1): xrf_w,
               (2, 0): xrf_w, (2, 1): xrf_w}
    has_cbar = {(0, 1), (2, 0), (2, 1)}
    col_w = [max(panel_w[(c, r)] + (CBAR_W_IN if (c, r) in has_cbar else 0) for r in (0, 1))
             for c in range(3)]
    col_left = [0.1 + sum(col_w[:c]) + c * GAP_W_IN for c in range(3)]
    fig_w = col_left[2] + col_w[2] + 0.1
    fig_h = 2 * PANEL_H_IN + 0.9
    fig = plt.figure(figsize=(fig_w, fig_h))

    def axes_at(col, row):
        bottom = 0.15 + (1 - row) * (PANEL_H_IN + 0.3)
        ax = fig.add_axes([col_left[col] / fig_w, bottom / fig_h,
                           panel_w[(col, row)] / fig_w, PANEL_H_IN / fig_h])
        ax.set_axis_off()
        return ax

    ax_a, ax_b = axes_at(0, 0), axes_at(0, 1)
    ax_c, ax_d = axes_at(1, 0), axes_at(1, 1)
    ax_e, ax_f = axes_at(2, 0), axes_at(2, 1)

    # (a) raw CL + control points
    ax_a.imshow(cl_raw)
    draw_control_points(ax_a, moving)
    panel_title(ax_a, 'a', 'CL (raw)')

    # (b) raw XRF reference + control points
    im_b = ax_b.imshow(ref_raw, cmap=XRF_CMAP, vmin=ref_vmin, vmax=ref_vmax)
    draw_control_points(ax_b, fixed)
    add_scalebar(ax_b, px_um, nrows, ncols, color='white', outline='black')
    add_colorbar(fig, ax_b, im_b, f'{el_label(REF_MAP)} ({ref_units})',
                 extend_flag(ref_vals, ref_vmin, ref_vmax))
    panel_title(ax_b, 'b', f'{el_label(REF_MAP)} (raw)')

    # (c) registered CL on the XRF grid
    ax_c.imshow(cl_reg_color)
    panel_title(ax_c, 'c', 'CL (registered)')

    # (d) grain mask
    mask_rgb = np.ones((nrows, ncols, 3))
    mask_rgb[mask] = plt.matplotlib.colors.to_rgb(MASK_COLOR)
    ax_d.imshow(mask_rgb)
    ax_d.add_patch(plt.Rectangle((-0.5, -0.5), ncols, nrows, fill=False,
                                 edgecolor='0.6', linewidth=0.8))
    add_scalebar(ax_d, px_um, nrows, ncols)
    panel_title(ax_d, 'd', 'Grain mask')

    # (e) masked CL
    cl_masked = np.where(mask, cl_reg, np.nan)
    cl_in = cl_reg[mask]
    # full in-mask range, unclamped
    im_e = ax_e.imshow(cl_masked, cmap=CL_CMAP, vmin=float(cl_in.min()), vmax=float(cl_in.max()))
    add_colorbar(fig, ax_e, im_e, 'CL intensity (normalized)')
    panel_title(ax_e, 'e', 'CL (masked)')

    # (f) masked XRF, outlier-aware display range
    fin_masked = np.where(mask, final_raw, np.nan)
    im_f = ax_f.imshow(fin_masked, cmap=FINAL_XRF_CMAP, vmin=fin_vmin, vmax=fin_vmax)
    add_scalebar(ax_f, px_um, nrows, ncols)
    add_colorbar(fig, ax_f, im_f, f'{el_label(FINAL_MAP)} ({final_units})',
                 extend_flag(final_in, fin_vmin, fin_vmax))
    panel_title(ax_f, 'f', f'{el_label(FINAL_MAP)} (masked)')

    # --- control-point legend (panel a, over the empty CL background) --------
    cp_handle = Line2D([], [], linestyle='none', marker='o', markersize=np.sqrt(CP_SIZE),
                       markerfacecolor=CP_COLOR, markeredgecolor='white', markeredgewidth=0.8)
    ax_a.legend([cp_handle], ['Control point'], loc='lower left', fontsize=FONT_SIZE - 1,
                frameon=True, facecolor='white', edgecolor='0.6', framealpha=1.0)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    out = OUTPUT_DIR / f'{g}_registration_schematic.png'
    fig.savefig(out, dpi=FIG_DPI)
    print(f'Saved: {out}')
    if SAVE_PDF:
        fig.savefig(out.with_suffix('.pdf'), dpi=FIG_DPI)
        print(f'Saved: {out.with_suffix(".pdf")}')
    plt.close(fig)


if __name__ == '__main__':
    main()
