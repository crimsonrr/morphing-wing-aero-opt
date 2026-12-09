import numpy as np 
import pandas as pd 
import aerosandbox as asb
import scipy
from scipy import integrate, interpolate, optimize
import os
import matplotlib.pyplot as plt

vinf = 50.17 # freestream velocity
c = 0.2 # chord length 
b = 1.312 # span length 
S = c*b # total wing area
Cl = 0.50 # desired lift coefficient; varies depending on the flight regime (0.50 is a benchmark)

def generated_morphed_naca4412(n_points=101):
# establishes span stations with cosine distribution for N = 101 points
    k = np.linspace(0, n_points-1, n_points)

    theta_k = (k*np.pi)/(n_points - 1) # values from 0 to pi
    y_stations = -b/2*np.cos(theta_k) # normalize so that the span stations are in the range [-b/2, b/2], not [-1, 1]

    return theta_k, y_stations

# this function takes the desired 3D Cl, and calculates the 2D section Cl which will then be interpolated for the deflection value 
def calculate_circulation(Cl_target, y_stations, p, vinf, b, S, c): 
    base = np.maximum(0, 1 - (2 * y_stations / b)**2) # naje sure it says in the positive range 
    f_y_stations = base**(1 / p) # shape of the ellipse circulation without the scale factor gamma_0

    # if p = 2, use closed form: 
    if p == 2: 
        gamma_0 = (2*vinf*S*Cl_target) / (np.pi*b)
    else: 
        I = scipy.integrate.simpson(f_y_stations, y_stations) # integral of f(y)dy
        gamma_0 = (0.5*vinf*S*Cl_target) / I # gamma(y) = gamma_0 * f(y) = gamma_0 * I 

# calculate the final 2D circulation distribution and lift coefficient
    gamma_y = gamma_0 * f_y_stations 
    Cl_2d = (2 * gamma_y / (vinf * c))
    
    return gamma_y, Cl_2d
    

def verify_branches(Cl_target, I):
    if np.isclose((0.5*vinf*S*Cl_target) / I, (0.5*vinf*S*Cl_target) / (np.pi * b / 4), rtol=1e-4): 
            print("p = 2 Branches agree")
    else: 
        print("p = 2 Branches DO NOT agree!")

def load_aero_tables(): 
    Cl_matrix = pd.read_csv("data/Cl_2D_RANS_matrix.csv", index_col=0)
    Cd_matrix = pd.read_csv("data/Cd_2D_RANS_matrix.csv", index_col=0)

    Cl_values = Cl_matrix.to_numpy(dtype=float)
    Cd_values = Cd_matrix.to_numpy(dtype=float)

    deltas = Cl_matrix.index.to_numpy(dtype=float) # rows -0.1 to 0.1
    alphas = Cl_matrix.columns.to_numpy(dtype=float) # column headers 0 - 12

# queries the 2D RANS lookup table for the local lift/drag coefficient at a particular (drag, alpha) point
    Cl_interp = interpolate.RegularGridInterpolator((deltas, alphas), Cl_values, method='cubic', bounds_error=False, fill_value=None)
    Cd_interp = interpolate.RegularGridInterpolator((deltas, alphas), Cd_values, method='cubic', bounds_error=False, fill_value=None)

    return Cl_interp, Cd_interp

def compute_llt_from_gamma(gamma_y, theta_k, vinf, b, AR, n_modes=31): 
# project gamma_y into Glauert sine modes An (n = 1,2,...,M):

    An = np.zeros(n_modes)

# Fourier analyzer that reads how much each sine wave is inside gamma_y 
    for n in range(1, n_modes + 1): 
        integrand = (gamma_y / (2 * b * vinf)) * np.sin(n * theta_k)
        An[n - 1] = (2 / np.pi) * np.trapezoid(integrand, x=theta_k)

    n_arr = np.arange(1, n_modes + 1)
    CL = np.pi * AR * An[0] # lift only depends on A1
    CDi = np.pi * AR * np.sum(n_arr * An**2)

# Oswald span efficiency 
    if CDi > 0:
        e = CL**2 / (np.pi * AR * CDi) # Oswald span efficiency
    else: 
        e = 1.0

# compute the induced angle of attack at the span stations
    alpha_i_rad = np.zeros_like(theta_k)
    th = theta_k[1:-1] # skip the endpoints as the lift is zero there

# loop for each span station 
    for n in range(1, n_modes + 1): 
        alpha_i_rad[1:-1] += n * An[n - 1] * np.sin(n * th) / np.sin(th)

    alpha_i_deg = np.degrees(alpha_i_rad) # radians to degrees

    return CL, CDi, e, alpha_i_deg, An

def solve_forward_llt(alpha_geom, delta_y, theta_k, y_stations, Cl_interp, Cd_interp, vinf, b, c, S, AR, n_modes=31):
    n_arr = np.arange(1, n_modes + 1)
    th_col = np.linspace(0.0, np.pi, n_modes + 2)[1:-1]
    sin_n_col = np.sin(np.outer(th_col, n_arr))
    sin_col = np.sin(th_col)
    delta_col = np.interp(th_col, theta_k, delta_y)

    # allows Cl to approach zero at the wingtips 
    def eval_cl(delta_arr, alpha_arr):
        alpha_clamped = np.clip(alpha_arr, 0.0, 12.0)
        cl_val = Cl_interp(np.column_stack([delta_arr, alpha_clamped]))
        neg_mask = alpha_arr < 0.0
        if np.any(neg_mask):
            d_neg = delta_arr[neg_mask]
            cl_0 = Cl_interp(np.column_stack([d_neg, np.zeros_like(d_neg)]))
            cl_1 = Cl_interp(np.column_stack([d_neg, np.ones_like(d_neg)]))
            cl_val[neg_mask] = cl_0 + (cl_1 - cl_0) * alpha_arr[neg_mask]
        return cl_val

    # Glauert collocation residual in Fourier mode space - vortex circulation must equal 2D airfoil 2D circulation (LLT)
    def residual(An_vec):
        gamma_col = 2.0 * b * vinf * (sin_n_col @ An_vec)
        ai_rad_col = (sin_n_col @ (n_arr * An_vec)) / sin_col
        alpha_eff_col = alpha_geom - np.degrees(ai_rad_col)
        cl_col = eval_cl(delta_col, alpha_eff_col)
        return gamma_col - 0.5 * vinf * c * cl_col

    sol = optimize.root(residual, np.zeros(n_modes))
    An = sol.x

    CL = np.pi * AR * An[0]
    CDi = np.pi * AR * np.sum(n_arr * An**2)
    e = CL**2 / (np.pi * AR * CDi) if CDi > 0 else 1.0

    # reconstruct spanwise distributions on the 101-point theta_k grid
    sin_n_full = np.sin(np.outer(theta_k, n_arr))
    gamma_y = 2.0 * b * vinf * (sin_n_full @ An)

    alpha_i_rad = np.zeros_like(theta_k)
    alpha_i_rad[1:-1] = (sin_n_full[1:-1] @ (n_arr * An)) / np.sin(theta_k[1:-1])
    alpha_i_deg = np.degrees(alpha_i_rad)

    alpha_eff = alpha_geom - alpha_i_deg[1:-1]
    Cl_int = eval_cl(delta_y[1:-1], alpha_eff)
    Cd_int = Cd_interp(np.column_stack([delta_y[1:-1], np.clip(alpha_eff, 0.0, 12.0)]))

    Cd_local = np.zeros_like(theta_k)
    Cd_local[1:-1] = Cd_int
    Cd_local[0] = Cd_local[1]
    Cd_local[-1] = Cd_local[-2]

    CDp = np.trapezoid(Cd_local * c, x=y_stations) / S
    CD_total = CDi + CDp
    L_over_D = CL / CD_total if CD_total > 0 else 0.0
    Cl_local = (2.0 * gamma_y) / (vinf * c)

    return CL, CDi, e, alpha_i_deg, An, CDp, Cl_local, L_over_D, CD_total, alpha_geom, delta_y, Cl_int, Cd_int

def solve_rigid_baseline(Cl_target, theta_k, y_stations, Cl_interp, Cd_interp, vinf, b, c, S, AR):
        delta_zero = np.zeros_like(theta_k)

        def cl_residual(alpha_deg):
            CL = solve_forward_llt(alpha_deg, delta_zero, theta_k, y_stations, Cl_interp, Cd_interp, vinf, b, c, S, AR, n_modes=31)[0]

            return CL - Cl_target

        alpha_trim = optimize.brentq(cl_residual, -2.0, 12.0, xtol=1e-5) # the exact angle of attack required to make Cl - Cl_target (residual) = 0

        CL, CDi, e, alpha_i_deg, An, CDp, Cl_local, L_over_D, CD_total, alpha_geom, delta_y, Cl_int, Cd_int = solve_forward_llt(alpha_trim, delta_zero, theta_k, y_stations, Cl_interp, Cd_interp, vinf, b, c, S, AR, n_modes=31)
        
        return CL, CDi, e, alpha_i_deg, An, CDp, Cl_local, L_over_D, CD_total, alpha_geom, delta_y, Cl_int, Cd_int

def deflection_from_modes(coeffs, theta_k): 
    # build the deflection distribtion from cosine curves for time efficiency and accuracy 
    delta_y = np.zeros_like(theta_k)

    for j, d_j in enumerate(coeffs): 
        delta_y += d_j * np.cos(2 * j * theta_k) 

    return delta_y

def optimize_morphing_wing(Cl_target, theta_k, y_stations, Cl_interp, Cd_interp, vinf, b, c, S, AR, delta_bounds=(-0.1, 0.1), n_shape_modes=5): 

    def unpack_vars(x): 
        alpha_geom = x[0] * 100.0 
        coeffs = x[1:]
        delta_y = deflection_from_modes(coeffs, theta_k) 

        return alpha_geom, delta_y
    
    cache = {"x": None, "res": None}

    def evaluate(x):
        if cache["x"] is not None and np.array_equal(x, cache["x"]):

            return cache["res"]

        alpha_geom, delta_y = unpack_vars(x)
        res = solve_forward_llt(alpha_geom, delta_y, theta_k, y_stations, Cl_interp, Cd_interp, vinf, b, c, S, AR)
        cache["x"] = x.copy()
        cache["res"] = res

        return res

    x0 = np.zeros(1 + n_shape_modes)
    x0[0] = 0.03 # start near 3 degrees AoA
    var_bounds = [(0.00, 0.12)] + [(-0.15, 0.15)] * n_shape_modes

    half_idx = len(theta_k) // 2 + 1 # checks that the first 51 stations cover the whole wing 

    d_min, d_max = delta_bounds

# constraints for SLSQP when its computing the min drag
    constraints = [
    {"type": "eq", "fun": lambda x: evaluate(x)[0] - Cl_target},
    {"type": "ineq", "fun": lambda x: unpack_vars(x)[1][:half_idx] - d_min},
    {"type": "ineq", "fun": lambda x: d_max - unpack_vars(x)[1][:half_idx]},
    ]

    opt = optimize.minimize(lambda x: evaluate(x)[8], x0, method="SLSQP", bounds=var_bounds, constraints=constraints, options={"ftol": 1e-7, "eps": 1e-5, "maxiter": 150})

    best = evaluate(opt.x)

    return best, opt.success, opt.message 

# compares rigid baseline, uniform morphing, and spanwise moprphing across target CL values and exports a summary CSV
def run_comparison_sweep(
    target_CLs, theta_k, y_stations, Cl_interp, Cd_interp,
    vinf, b, c, S, AR, delta_bounds=(-0.04, 0.04), out_dir="results"
):
    os.makedirs(out_dir, exist_ok=True)
    rows = []
    details = {}

    for cl_tgt in target_CLs:
        print(f"Solving CL = {cl_tgt:.2f}...", flush=True)

        base = solve_rigid_baseline(
            cl_tgt, theta_k, y_stations, Cl_interp, Cd_interp, vinf, b, c, S, AR
        )
        unif, unif_ok, _ = optimize_morphing_wing(
            cl_tgt, theta_k, y_stations, Cl_interp, Cd_interp,
            vinf, b, c, S, AR, delta_bounds=delta_bounds, n_shape_modes=1
        )
        span, span_ok, _ = optimize_morphing_wing(
            cl_tgt, theta_k, y_stations, Cl_interp, Cd_interp,
            vinf, b, c, S, AR, delta_bounds=delta_bounds, n_shape_modes=5
        )

        drag_saved_unif = 100.0 * (base[8] - unif[8]) / base[8]
        drag_saved_span = 100.0 * (base[8] - span[8]) / base[8]
        ld_gain_span = 100.0 * (span[7] - base[7]) / base[7]

        rows.append({
            "CL_target": cl_tgt,
            "Base_AoA_deg": base[9],
            "Base_CDi": base[1],
            "Base_CDp": base[5],
            "Base_CD_total": base[8],
            "Base_L/D": base[7],
            "Base_e": base[2],
            "Unif_CD_total": unif[8],
            "Unif_L/D": unif[7],
            "Unif_Drag_Saved_%": drag_saved_unif,
            "Span_AoA_deg": span[9],
            "Span_CDi": span[1],
            "Span_CDp": span[5],
            "Span_CD_total": span[8],
            "Span_L/D": span[7],
            "Span_e": span[2],
            "Span_Drag_Saved_%": drag_saved_span,
            "Span_L/D_Gain_%": ld_gain_span,
            "Span_Tip_mm": span[10][0] * c * 1000.0,
            "Span_Center_mm": span[10][len(theta_k) // 2] * c * 1000.0,
            "Unif_OK": unif_ok,
            "Span_OK": span_ok,
        })
        details[round(cl_tgt, 4)] = {"base": base, "unif": unif, "span": span}

    df = pd.DataFrame(rows)
    csv_path = os.path.join(out_dir, "llt_study_summary.csv")
    df.to_csv(csv_path, index=False)
    print(f"\nSaved summary table to {csv_path}")
    print(df.to_string(index=False))
    return df, details


def generate_isef_plots(
    df, details, theta_k, y_stations, vinf, b, S, c,
    highlight_CLs=(0.50, 0.80, 1.00), out_dir="results"
):
    """#2: Generates 4 publication-quality figures for ISEF."""
    os.makedirs(out_dir, exist_ok=True)
    eta = y_stations / (b / 2.0)

    # --- Figure 1: Spanwise Morphing Deflection Schedule ---
    fig1, ax1 = plt.subplots(figsize=(7.5, 4.8))
    for cl_val in highlight_CLs:
        key = round(cl_val, 4)
        if key in details:
            z_tip_mm = details[key]["span"][10] * c * 1000.0
            ax1.plot(eta, z_tip_mm, linewidth=2.2, label=f"$C_L = {cl_val:.2f}$")
    ax1.axhline(0.0, color="gray", linestyle=":", linewidth=1.0)
    ax1.set_title("Optimal Spanwise Trailing-Edge Displacement")
    ax1.set_xlabel("Normalized Span $2y/b$")
    ax1.set_ylabel("TE Tip Displacement $z_{\\mathrm{tip}}$ (mm)  [+ down, - up]")
    ax1.grid(True, alpha=0.3)
    ax1.legend()
    fig1.tight_layout()
    fig1.savefig(os.path.join(out_dir, "fig1_morphing_deflection_shape.png"), dpi=300)

    # spanwise lift distribution at CL = 0.80 (or middle highlight) ---
    ref_cl = highlight_CLs[1] if len(highlight_CLs) > 1 else highlight_CLs[0]
    key_ref = round(ref_cl, 4)
    if key_ref in details:
        _, cl_elliptic = calculate_circulation(ref_cl, y_stations, 2, vinf, b, S, c)
        fig2, ax2 = plt.subplots(figsize=(7.5, 4.8))
        ax2.plot(eta, details[key_ref]["base"][6], "--", linewidth=2.0, label="Rigid Baseline ($\\delta = 0$)")
        ax2.plot(eta, details[key_ref]["span"][6], linewidth=2.4, label="Optimal Spanwise Morphed ($C^1$)")
        ax2.plot(eta, cl_elliptic, ":", linewidth=2.0, label="Ideal Elliptical Target ($p = 2$)")
        ax2.set_title(f"Spanwise Section Lift Distribution at $C_L = {ref_cl:.2f}$")
        ax2.set_xlabel("Normalized Span $2y/b$")
        ax2.set_ylabel("Local Lift Coefficient $C_l(y)$")
        ax2.grid(True, alpha=0.3)
        ax2.legend()
        fig2.tight_layout()
        fig2.savefig(os.path.join(out_dir, "fig2_spanwise_lift_distribution.png"), dpi=300)

    # 3D drag polar & L/D efficiency
    fig3, (ax3a, ax3b) = plt.subplots(1, 2, figsize=(12.5, 4.8))
    ax3a.plot(df["Base_CD_total"], df["CL_target"], "o--", label="Rigid Baseline")
    ax3a.plot(df["Unif_CD_total"], df["CL_target"], "s-.", label="Uniform Morphing (1-DOF)")
    ax3a.plot(df["Span_CD_total"], df["CL_target"], "^-", linewidth=2.2, label="Spanwise Morphing (5-Mode)")
    ax3a.set_title("3D Wing Drag Polar")
    ax3a.set_xlabel("Total 3D Drag Coefficient $C_D$")
    ax3a.set_ylabel("3D Lift Coefficient $C_L$")
    ax3a.grid(True, alpha=0.3)
    ax3a.legend()

    ax3b.plot(df["CL_target"], df["Base_L/D"], "o--", label="Rigid Baseline")
    ax3b.plot(df["CL_target"], df["Unif_L/D"], "s-.", label="Uniform Morphing (1-DOF)")
    ax3b.plot(df["CL_target"], df["Span_L/D"], "^-", linewidth=2.2, label="Spanwise Morphing (5-Mode)")
    ax3b.set_title("3D Aerodynamic Efficiency ($L/D$)")
    ax3b.set_xlabel("3D Lift Coefficient $C_L$")
    ax3b.set_ylabel("3D $L/D$")
    ax3b.grid(True, alpha=0.3)
    ax3b.legend()
    fig3.tight_layout()
    fig3.savefig(os.path.join(out_dir, "fig3_drag_polar_and_efficiency.png"), dpi=300)

    # drag breakdown (CDi vs. CDp)
    sub = df[df["CL_target"].round(4).isin([round(x, 4) for x in highlight_CLs])]
    if not sub.empty:
        fig4, ax4 = plt.subplots(figsize=(8.0, 4.8))
        x_pos = np.arange(len(sub))
        w = 0.34
        ax4.bar(x_pos - w / 2, sub["Base_CDi"], w, label="Rigid $C_{D,i}$", color="#4C72B0")
        ax4.bar(x_pos - w / 2, sub["Base_CDp"], w, bottom=sub["Base_CDi"], label="Rigid $C_{D,p}$", color="#9BB6DF")
        ax4.bar(x_pos + w / 2, sub["Span_CDi"], w, label="Morphed $C_{D,i}$", color="#DD8452")
        ax4.bar(x_pos + w / 2, sub["Span_CDp"], w, bottom=sub["Span_CDi"], label="Morphed $C_{D,p}$", color="#F2B896")
        ax4.set_xticks(x_pos)
        ax4.set_xticklabels([f"$C_L = {v:.2f}$" for v in sub["CL_target"]])
        ax4.set_title("3D Drag Breakdown: Induced ($C_{D,i}$) + Profile ($C_{D,p}$)")
        ax4.set_ylabel("Drag Coefficient")
        ax4.grid(True, axis="y", alpha=0.3)
        ax4.legend(ncol=2)
        fig4.tight_layout()
        fig4.savefig(os.path.join(out_dir, "fig4_drag_breakdown.png"), dpi=300)

    plt.show()

# comparison study comparing the rigid NACA 4412 wing at alpha = 4 against AeroSandbox and LiftingLine 
def verify_with_aerosandbox(
    theta_k, y_stations, Cl_interp, Cd_interp, vinf, b, c, S, AR, alpha_deg=4.0
):
    ours = solve_forward_llt(
        alpha_deg, np.zeros_like(theta_k), theta_k, y_stations,
        Cl_interp, Cd_interp, vinf, b, c, S, AR
    )

    wing = asb.Wing(
        name="NACA4412_Rectangular",
        symmetric=True,
        xsecs=[
            asb.WingXSec(xyz_le=[0.0, 0.0, 0.0], chord=c, twist=0.0, airfoil=asb.Airfoil("naca4412")),
            asb.WingXSec(xyz_le=[0.0, b / 2.0, 0.0], chord=c, twist=0.0, airfoil=asb.Airfoil("naca4412")),
        ],
    )
    airplane = asb.Airplane(name="UAV_Wing", wings=[wing])
    op_point = asb.OperatingPoint(velocity=vinf, alpha=alpha_deg)

    vlm_res = asb.VortexLatticeMethod(airplane=airplane, op_point=op_point).run()
    ll_res = asb.LiftingLine(airplane=airplane, op_point=op_point).run()

    print(f"\n--- Independent Verification at Rigid AoA = {alpha_deg:.1f} deg ---")
    print(f" RANS-LLT   : CL = {ours[0]:.4f}, CDi = {ours[1]:.5f}, CD_total = {ours[8]:.5f}")
    print(f"AeroSandbox VLM : CL = {vlm_res['CL']:.4f}, CDi = {vlm_res['CD']:.5f} (inviscid 3D)")
    print(f"AeroSandbox LLT : CL = {ll_res['CL']:.4f}, CD_total = {ll_res['CD']:.5f} (NeuralFoil)")

if __name__ == "__main__": 
    Cl_target = 0.2
    p = 2 
    AR = b/c 
    alpha_geom = 4.0 # arbitrary AoA 

    theta_k, y_stations = generated_morphed_naca4412(n_points=101)
    delta_y = np.zeros_like(theta_k) # arbitrary flat wing 
    gamma_y, Cl_2d = calculate_circulation(Cl_target, y_stations, p, vinf, b, S, c)

    Cl_interp, Cd_interp = load_aero_tables()

    CL, CDi, e, alpha_i_deg, An = compute_llt_from_gamma(gamma_y, theta_k, vinf, b, AR, n_modes=31)

   # CL, CDi, e, alpha_i_deg, An, CDp, Cl_local, L_over_D, CD_total, alpha_geom, delta_y, Cl_int, Cd_int = solve_forward_llt(alpha_geom, delta_y, theta_k, y_stations, Cl_interp, Cd_interp, vinf, b, c, S, AR)

# solve rigid baseline can only converge for Cl values [0.13, 1.14]
    # CL, CDi, e, alpha_i_deg, An, CDp, Cl_local, L_over_D, CD_total, alpha_geom, delta_y, Cl_int, Cd_int = solve_rigid_baseline(Cl_target, theta_k, y_stations, Cl_interp, Cd_interp, vinf, b, c, S, AR)

    # optimize morphing wing can only conver for Cl values [-.0.62, 1.61] when d_bounds [-0.1, 0.1]
    best, success, msg = optimize_morphing_wing(Cl_target, theta_k, y_stations, Cl_interp, Cd_interp, vinf, b, c, S, AR)

    target_CLs = [0.20, 0.35, 0.50, 0.65, 0.80, 0.95, 1.00, 1.10]

    # AeroSandbox verification on rigid wing at alpha = 4.0 deg
    verify_with_aerosandbox(theta_k, y_stations, Cl_interp, Cd_interp, vinf, b, c, S, AR, alpha_deg=4.0)

    # 3-way comparison sweep (try (-0.04, 0.04) or (-0.02, 0.04)
    df_summary, sweep_details = run_comparison_sweep(
        target_CLs, theta_k, y_stations, Cl_interp, Cd_interp,
        vinf, b, c, S, AR, delta_bounds=(-0.04, 0.04)
    )
    # generate all figures
    generate_isef_plots(
        df_summary, sweep_details, theta_k, y_stations, vinf, b, S, c,
        highlight_CLs=(0.50, 0.80, 1.00)
    )

    print(np.trapezoid(Cl_2d * c, x=y_stations) / S) # integrates the 101 local 2d lift coefficients to get back to the original 3D target lift coefficient 
    print(y_stations[0], y_stations[50], y_stations[-1]) # verifies that the spanwise positions are correct
    print("min Cl_2d:", Cl_2d.min(), "center Cl_2d:", Cl_2d[50], "max Cl_2d:", Cl_2d.max())

    print(Cl_interp([[-0.05, 4.0]]))
    print(Cd_interp([[0.0, 4.0]]))

    print(CL)
    print(e)
    print(alpha_i_deg[1])
    print(alpha_i_deg[50])
    print(alpha_i_deg[-2])

    # print("Flat Baseline wing:", CL, CDi, CDp, CD_total, L_over_D, e)
    # print("Trimmed AoA: ", alpha_geom)

# morphing wing optimization
    print(success)
    print(best[0]) # CL
    print(best[1]) # Cdi 
    print(best[2]) # e 
    print(best[5]) # Cdp 
    print(best[8]) # CD_total 
    print(best[7]) # L/D
    print(best[9]) # alpha_geom

# trailing edge deflection distribution (washout)
    print("delta tip, mid, center:", best[10][0], best[10][25], best[10][50])