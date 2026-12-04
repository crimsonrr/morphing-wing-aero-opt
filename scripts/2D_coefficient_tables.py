import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
from matplotlib.patches import Rectangle

# =========================================================================
# 1. LOAD DATASETS DIRECTLY FROM CSV
# =========================================================================
cl_xfoil_df = pd.read_csv('data/Cl_xfoil.csv')
cd_xfoil_df = pd.read_csv('data/Cd_xfoil.csv')
cl_rans_df  = pd.read_csv('data/Cl_2D_RANS_matrix.csv')
cd_rans_df  = pd.read_csv('data/Cd_2D_RANS_matrix.csv')

deltas = cl_xfoil_df['delta'].values                  # -0.10 to +0.10 (21 rows)
alphas = np.arange(0, 13, 1.0)                        # 0 to 12 deg (13 cols)
xfoil_cols = [f'alpha_{int(a)}deg' for a in alphas]
rans_cols  = [f'{a:.1f}' for a in alphas]

Z_cl_xfoil = cl_xfoil_df[xfoil_cols].values.astype(float)
Z_cd_xfoil = cd_xfoil_df[xfoil_cols].values.astype(float)
Z_cl_rans  = cl_rans_df[rans_cols].values.astype(float)
Z_cd_rans  = cd_rans_df[rans_cols].values.astype(float)

# =========================================================================
# 2. MUTED ACADEMIC COLORMAPS & SHARED SCALES
# =========================================================================
cmap_cl = mcolors.LinearSegmentedColormap.from_list(
    'academic_cl',
    ['#6baed6', '#bdd7e7', '#f7fbff', '#e5f5e0', '#a1d99b', '#41ab5d']
)
cmap_cl.set_bad(color='#e6e6e6')

cmap_cd = mcolors.LinearSegmentedColormap.from_list(
    'academic_cd',
    ['#74c476', '#c7e9c0', '#ffffcc', '#fed976', '#feb24c', '#fc8d59', '#ef6548']
)
cmap_cd.set_bad(color='#e6e6e6')

norm_cl = mcolors.TwoSlopeNorm(vmin=-1.0, vcenter=0.0, vmax=2.05)
norm_cd = mcolors.Normalize(vmin=0.006, vmax=0.090)

deltas_anchor = np.array([-0.02, 0.00, 0.02, 0.04])

# =========================================================================
# 3. ACADEMIC TABLE GENERATOR FUNCTION
# =========================================================================
def make_academic_table(
    data, deltas, alphas, filename, table_title, symbol_label,
    cmap, norm, fmt, cbar_label, highlight_anchors=False, footnote=None
):
    plt.rcParams['font.family'] = 'serif'
    fig, ax = plt.subplots(figsize=(13.8, 8.8), dpi=200)
    fig.patch.set_facecolor('white')
    ax.set_facecolor('white')

    n_rows, n_cols = data.shape
    im = ax.imshow(data, cmap=cmap, norm=norm, aspect='auto')

    # Populate cell values
    for i in range(n_rows):
        for j in range(n_cols):
            val = data[i, j]
            if np.isnan(val):
                ax.text(j, i, 'NaN', ha='center', va='center',
                        fontsize=8.2, fontweight='bold', color='#555555', style='italic')
            else:
                is_anchor = highlight_anchors and (j == 4) and (np.round(deltas[i], 2) in deltas_anchor)
                ax.text(j, i, format(val, fmt), ha='center', va='center',
                        fontsize=8.3,
                        fontweight='bold' if is_anchor else 'normal',
                        color='#111111')
                if is_anchor:
                    ax.add_patch(Rectangle(
                        (j - 0.48, i - 0.48), 0.96, 0.96,
                        fill=False, edgecolor='#0b3d91', linewidth=2.0, zorder=5
                    ))

    # Top column headers (Angle of Attack)
    ax.set_xticks(np.arange(n_cols))
    ax.set_xticklabels([f'{int(a)}°' for a in alphas], fontsize=9.2, fontweight='bold')
    ax.xaxis.tick_top()
    ax.xaxis.set_label_position('top')
    ax.set_xlabel(r'Angle of Attack, $\alpha$ [deg]', fontsize=10.8, fontweight='bold', labelpad=9)

    # Left row headers (Trailing-Edge Deflection)
    ax.set_yticks(np.arange(n_rows))
    ax.set_yticklabels(['0.00' if abs(d) < 1e-9 else f'{d:+.2f}' for d in deltas],
                       fontsize=9.0, fontweight='bold')
    ax.set_ylabel(r'Trailing-Edge Deflection, $\delta = z_{\mathrm{tip}}/c$ [–]',
                  fontsize=10.8, fontweight='bold', labelpad=9)

    # Crisp table gridlines and outer border
    ax.set_xticks(np.arange(-0.5, n_cols, 1), minor=True)
    ax.set_yticks(np.arange(-0.5, n_rows, 1), minor=True)
    ax.grid(which='minor', color='#333333', linestyle='-', linewidth=0.55)
    ax.tick_params(which='minor', bottom=False, left=False, top=False, right=False)
    ax.tick_params(which='major', length=0, pad=5)

    for spine in ax.spines.values():
        spine.set_edgecolor('#111111')
        spine.set_linewidth(1.3)

    # Colorbar
    cbar = fig.colorbar(im, ax=ax, fraction=0.024, pad=0.022, aspect=30)
    cbar.set_label(cbar_label, fontsize=9.8, fontweight='bold', labelpad=8)
    cbar.ax.tick_params(labelsize=8.5)
    cbar.outline.set_edgecolor('#222222')
    cbar.outline.set_linewidth(0.8)

    # Corner symbol, title, and footnote
    ax.text(-0.58, -1.18, symbol_label, ha='right', va='center',
            fontsize=10.5, fontweight='bold', color='#111111')
    fig.suptitle(table_title, fontsize=12.0, fontweight='bold', y=0.985, color='#111111')

    if footnote:
        fig.text(0.065, 0.015, footnote, fontsize=8.6, style='italic', color='#333333')

    plt.subplots_adjust(left=0.10, right=0.91, top=0.84, bottom=0.065)
    plt.savefig(filename, dpi=200, bbox_inches='tight', pad_inches=0.18)
    plt.close(fig)

# =========================================================================
# 4. GENERATE ALL FOUR TABLES
# =========================================================================
make_academic_table(
    Z_cl_xfoil, deltas, alphas,
    filename='Table_Cl_XFOIL.png',
    table_title=r'TABLE A.1. Section Lift Coefficient ($C_l$) Matrix from Viscous XFOIL (NACA 4412, $\mathrm{Re} = 6.87 \times 10^5$)',
    symbol_label=r'$C_l$', cmap=cmap_cl, norm=norm_cl, fmt='.3f',
    cbar_label=r'Section Lift Coefficient, $C_l$ [–]', highlight_anchors=False,
    footnote=r'Note: Generated with 401 panels, 1,000-iteration limit, and $N_{\mathrm{crit}} = 9$. "NC" denotes non-converged XFOIL states (8 of 273 points).'
)

make_academic_table(
    Z_cd_xfoil, deltas, alphas,
    filename='Table_Cd_XFOIL.png',
    table_title=r'TABLE A.2. Section Drag Coefficient ($C_d$) Matrix from Viscous XFOIL (NACA 4412, $\mathrm{Re} = 6.87 \times 10^5$)',
    symbol_label=r'$C_d$', cmap=cmap_cd, norm=norm_cd, fmt='.4f',
    cbar_label=r'Section Drag Coefficient, $C_d$ [–]', highlight_anchors=False,
    footnote=r'Note: Generated with 401 panels, 1,000-iteration limit, and $N_{\mathrm{crit}} = 9$. "NC" denotes non-converged XFOIL states (8 of 273 points).'
)

make_academic_table(
    Z_cl_rans, deltas, alphas,
    filename='Table_Cl_2D_RANS.png',
    table_title=r'TABLE A.3. Calibrated 2D RANS Section Lift Coefficient ($C_l$) Matrix (NACA 4412, $k$-$\omega$ SST, $\mathrm{Re} = 6.87 \times 10^5$)',
    symbol_label=r'$C_l$', cmap=cmap_cl, norm=norm_cl, fmt='.3f',
    cbar_label=r'Section Lift Coefficient, $C_l$ [–]', highlight_anchors=True,
    footnote=r'Note: Navy-outlined bold cells at $\alpha = 4^\circ$ ($\delta = -0.02, 0.00, +0.02, +0.04$) denote direct ANSYS Fluent 2D RANS anchor simulations ($0.4\,\mathrm{mm}$ blunt TE, $y^+ \leq 1$).'
)

make_academic_table(
    Z_cd_rans, deltas, alphas,
    filename='Table_Cd_2D_RANS.png',
    table_title=r'TABLE A.4. Calibrated 2D RANS Section Drag Coefficient ($C_d$) Matrix (NACA 4412, $k$-$\omega$ SST, $\mathrm{Re} = 6.87 \times 10^5$)',
    symbol_label=r'$C_d$', cmap=cmap_cd, norm=norm_cd, fmt='.4f',
    cbar_label=r'Section Drag Coefficient, $C_d$ [–]', highlight_anchors=True,
    footnote=r'Note: Navy-outlined bold cells at $\alpha = 4^\circ$ ($\delta = -0.02, 0.00, +0.02, +0.04$) denote direct ANSYS Fluent 2D RANS anchor simulations ($0.4\,\mathrm{mm}$ blunt TE, $y^+ \leq 1$).'
)