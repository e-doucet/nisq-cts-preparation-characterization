import matplotlib.pyplot as plt
import numpy as np
import pickle
import scipy.optimize

LABEL_FONTSIZE = 9
TICK_FONTSIZE  = 7

plt.rcParams.update({
    "axes.axisbelow": True,
    "text.usetex": True, 
    "font.family": "serif", 
    "text.latex.preamble": r"\usepackage{amsmath}\usepackage{amssymb}",

    "axes.titlesize": LABEL_FONTSIZE,
    "axes.labelsize": LABEL_FONTSIZE,
    "xtick.labelsize": TICK_FONTSIZE,
    "ytick.labelsize": TICK_FONTSIZE,
})

PANEL_LABELS = ["(a)", "(b)"]


###############################################################################
# Optimization data from Mathematica
#
# Analytically, the crossover temperature where we start to see some advantage
# for the CTS with some χ comes when βtanh(β)=1 --> β = 1.1996...
#
# For the simulated experiment, we will go from β=1.2 to β=2.4 in steps of 0.1
###############################################################################
mm_opt_βs = np.array([
        1.0, 1.1, 1.2, 1.3, 1.4, 1.5, 1.6, 1.7, 1.8, 1.9, 
        2.0, 2.1, 2.2, 2.3, 2.4, 2.5, 2.6, 2.7, 2.8, 2.9, 
        3.0
])
mm_opt_χs = np.array([
        0, 0, 0.0231435, 0.395433, 0.541545, 0.643858, 0.723038, 0.787395, 0.841308, 0.887426, 
        0.927496, 0.962737, 0.994039, 2.11952, 1.04735, 4.21188, 4.2328, 7.39356, 1.12801, 1.1443,
        1.1594
])
mm_opt_ΔI = np.array([ # mm_opt_ΔI[2] rounds to zero, it is only a tiny bit positive analytically
        0, 0, 0, 0.00246553, 0.00794389, 0.0145062, 0.0210467, 0.0269724, 0.0320061, 0.0360601, 
        0.0391564, 0.0413753, 0.0428244, 0.043619, 0.0438712, 0.0436844, 0.0431499, 0.0423466, 0.0413414, 0.0401898, 
        0.0389372
])

START_IDX =  2
STOP_IDX  = 14

###############################################################################
# Helper functions for extracting information
###############################################################################
def generate_keysets_for_count(nbits, mask, shift):
    keysets = {}
    for n in range(2**nbits):
        v = (n & mask) >> shift
        if v in keysets:
            keysets[v].append(f"0x{n:0x}")
        else:
            keysets[v] = [f"0x{n:0x}"]
    return keysets

# Bit 0 is measurement of Ancilla A (compute purity from this)
# Bit 1 is one bit of the Bell basis measurement of the overlap
# Bit 2 is measurement of Ancilla B (compute purity from this)
# Bit 3 is one bit of the Bell basis measurement of the overlap
keys_bell = generate_keysets_for_count(4, 0b1010, 1)
keys_purB = generate_keysets_for_count(4, 0b0100, 2)
keys_purA = generate_keysets_for_count(4, 0b0001, 0)

def compute_superfidelities(results_list, nshots):
    sfids = []
    for counts in results_list:
        
        counts_purA = np.zeros(2)
        for j, keys in keys_purA.items():
            counts_purA[j] = sum([counts.get(k, 0) for k in keys])
        counts_purB = np.zeros(2)
        for j, keys in keys_purB.items():
            counts_purB[j] = sum([counts.get(k, 0) for k in keys])
        counts_bell = np.zeros(4)
        counts_bell[0] = sum([counts.get(k, 0) for k in keys_bell[0]])
        counts_bell[1] = sum([counts.get(k, 0) for k in keys_bell[1]])
        counts_bell[2] = sum([counts.get(k, 0) for k in keys_bell[4]])
        counts_bell[3] = sum([counts.get(k, 0) for k in keys_bell[5]])

        probs_purA = counts_purA / nshots
        probs_purB = counts_purB / nshots
        probs_bell = counts_bell / nshots

        tr_Asq = sum(probs_purA ** 2)
        tr_Bsq = sum(probs_purB ** 2)
        tr_AB  = np.dot([1, 1, 1, -1], probs_bell)

        super_fidelity = tr_AB + np.sqrt(1 - tr_Asq)*np.sqrt(1 - tr_Bsq)
        sfids.append(super_fidelity)

    return np.array(sfids)

def estimate_qfi(sfids, βs, index, corrected=True):
    β0 = βs[index]
    G0 = sfids[index]

    δs = βs - β0
    Fs = []
    for i, δ in enumerate(δs):
        if i == index:
            Fs.append(np.nan)
            continue
        G = sfids[i]
        if corrected:
            Fs.append(8/(δ**2) * (np.sqrt(G0) - np.sqrt(G)))
        else:
            Fs.append(8/(δ**2) * (1           - np.sqrt(G)))
    return np.array(Fs)

def sfid_analytical(β, βp, χ):
    G = 0.5 * (
        1 +
        1/np.cosh(β * np.cos(χ)) * 1/np.cosh(βp * np.cos(χ)) +
        np.tanh(β * np.cos(χ)) * np.tanh(βp * np.cos(χ))
    )
    return G

def qfi_sfid_analytical(β, χ, δ):
    return 8 * (1 - np.sqrt(sfid_analytical(β, β + δ, χ)))/δ**2

def qfi_analytical(β, χ):
    return np.cos(χ)**2  / np.cosh(β * np.cos(χ))**2

def _ff(x, a, b):
    return a * (1 - 1/(1 + np.exp(-b*x))) 

###############################################################################
# Plotting function  
###############################################################################
def plot_calibration(ax, idx, df, cf):
    χ      = df['χ'] if idx == 1 else 0
    tgt_βs = np.array(df['tgt_βs'])
    est_βs = np.array(cf[f'{χ:.3f}'])
    βidx   = np.abs(df['β'] - tgt_βs).argmin()
    β0     = est_βs[βidx]

    ax.plot(tgt_βs, tgt_βs, linestyle='--', color='0.5', linewidth=1.5)
    ax.axvline(df['β'], color='C0', linestyle='-', linewidth=1.0)
    ax.axhline(β0, color='C1', linestyle='-', linewidth=1.0)
    ax.plot(tgt_βs, est_βs, color='black', linewidth=0.75, linestyle=':', marker='o', markersize=2, zorder=10)

    ax.grid(color='0.85')
    ax.set_xlabel(r"Target $\beta$")
    if idx == 0:
        ax.set_ylabel(r"Prepared $\beta$")
        ax.set_title("Gibbs")
    else:
        ax.set_title("CTS")
    ax.annotate(
        r"Est. $\beta = " + f"{β0:.3f}$", 
        (0.04, 0.90), xycoords='axes fraction', 
        bbox=dict(facecolor='white', edgecolor='none', pad=1, alpha=0.5),
        fontsize=TICK_FONTSIZE
    )

def plot_superfid(ax, idx, df, cf):
    χ      = df['χ'] if idx == 1 else 0
    tgt_βs = np.array(df['tgt_βs'])
    est_βs = np.array(cf[f'{χ:.3f}'])
    plt_βs = np.linspace(0, 3, 100)
    βidx   = np.abs(df['β'] - tgt_βs).argmin()
    β0     = est_βs[βidx]
    sfids  = compute_superfidelities(df['results_list'][idx::2], df['nshots'])

    ax.plot(plt_βs, 1-np.sqrt(sfid_analytical(β0, plt_βs, χ)), color='0.5', linestyle='--', linewidth=1.5)
    ax.axvline(β0, color='C1', linestyle='-', linewidth=1)
    ax.plot(est_βs, 1-np.sqrt(sfids), color='black', linewidth=0.75, linestyle=':', marker='o', markersize=2, zorder=10)

    ax.grid(color='0.85')
    ax.set_xlabel(r"Prepared $\beta'$")
    if idx == 0:
        ax.set_ylabel(r"Super-infidelity $1 - \sqrt{G}$")
        ax.set_title("Gibbs")
    else:
        ax.set_title("CTS")
    ax.annotate(
        r"$\tilde{G}(\rho_\beta) = " + f"{sfids[βidx]:.4f}$",
        (0.38, 0.90), xycoords='axes fraction',
        bbox=dict(facecolor='white', edgecolor='none', pad=1, alpha=0.5),
        fontsize=TICK_FONTSIZE
    )

def plot_sqfi(ax, idx, df, cf):
    χ      = df['χ'] if idx == 1 else 0
    tgt_βs = np.array(df['tgt_βs'])
    est_βs = np.array(cf[f'{χ:.3f}'])
    βidx   = np.abs(df['β'] - tgt_βs).argmin()
    nskip  = 2
    β0     = est_βs[βidx]
    sfids  = compute_superfidelities(df['results_list'][idx::2], df['nshots'])
    qfi_cn = estimate_qfi(sfids, est_βs, βidx, corrected=False)
    qfi_cc = estimate_qfi(sfids, est_βs, βidx, corrected=True)
    βex = np.linspace(0, 4, 300)
    qfi_ex = qfi_sfid_analytical(β0, χ, βex - β0)

    βmax = max(cf['0.000'][-1], cf['0.963'][-1])

    def fit_qfi_params_v2(indices):
        xs = est_βs[indices]
        ys = qfi_cc[indices]
        opt = scipy.optimize.curve_fit(_ff, xs, ys)
        return opt[0]
    def fit_qfi_params_v3(indices):
        xs = est_βs[indices]
        ys = qfi_cc[indices]
        ds = abs(qfi_cc[indices] - qfi_cn[indices])
        opt = scipy.optimize.curve_fit(_ff, xs, ys, sigma=ds, absolute_sigma=True)
        print(indices)
        return opt[0]

    # opt = fit_qfi_params_v3(list(range(βidx-nskip)) + list(range(βidx+nskip+1,31)))
    opt = fit_qfi_params_v2(list(range(βidx-nskip)) + list(range(βidx+nskip+1,31)))

    ax.plot(βex, qfi_ex, color='0.5', linewidth=1.5, linestyle='--', zorder=-5)
    ax.plot(βex, _ff(βex, *opt), color='C2', linewidth=1.5, linestyle='-', zorder=2)
    ax.plot(est_βs, qfi_cn, linewidth=0.75, linestyle=':', color='purple', marker='o', markersize=2, zorder=3)
    ax.plot(est_βs, qfi_cc, linewidth=0.75, linestyle=':', color='black', marker='o', markersize=2, zorder=2)
    ax.axvline(β0, color='C1', linestyle='-', linewidth=1, zorder=1)


    print(β0, qfi_analytical(β0, χ), _ff(β0, *opt))
    print(qfi_analytical(β0, χ) - _ff(β0, *opt))
    print((qfi_analytical(β0, χ) - _ff(β0, *opt)) / qfi_analytical(β0, χ))
    print()

    ax.grid(color='0.85')
    ax.set_xlabel(r"Prepared $\beta'$")
    ax.set_xlim(-0.05, βmax + 0.05)
    ax.set_ylim(-0.01, 0.61)
    if idx == 0:
        ax.set_ylabel(r"SQFI estimate")
        ax.set_title("Gibbs")
    else:
        ax.set_title("CTS")
    ax.annotate(
        r"$\mathcal{I}^*_{\rm est} \approx " + f"{_ff(β0, *opt):.3f}$", 
        (0.04, 0.91), xycoords='axes fraction',
        bbox=dict(facecolor='white', edgecolor='none', pad=1, alpha=0.5),
        fontsize=TICK_FONTSIZE
    )

###############################################################################
# Plotting
###############################################################################
PLOT_IDX = 10

print(mm_opt_βs[PLOT_IDX])
print(mm_opt_χs[PLOT_IDX])

with open("./big_data/big_calibration_processed.pkl", 'rb') as inf:
    cf = pickle.load(inf)
with open(f"./big_data/run_big_chi{mm_opt_χs[PLOT_IDX]:.3f}_beta{mm_opt_βs[PLOT_IDX]:.1f}_NOSWAP_ionq_simulator_forte-enterprise-1_10000.pkl", 'rb') as inf:
    df = pickle.load(inf)
    assert np.allclose(df['tgt_βs'], cf['tgt_βs'])

fig_cal, ax_cal = plt.subplots(figsize=(3.5, 2), ncols=2, dpi=300, sharey=True, sharex=True)
fig_fid, ax_fid = plt.subplots(figsize=(3.5, 2), ncols=2, dpi=300, sharey=True, sharex=True)
fig_qfi, ax_qfi = plt.subplots(figsize=(3.5, 2), ncols=2, dpi=300, sharey=True, sharex=True)

for i in range(2):
    plot_calibration(ax_cal[i], i, df, cf)
    plot_superfid(ax_fid[i], i, df, cf)
    plot_sqfi(ax_qfi[i], i, df, cf)

fig_cal.tight_layout()
fig_fid.tight_layout()
fig_qfi.tight_layout()

ax_cal[0].annotate(PANEL_LABELS[0], (0.05, 0.94), xycoords='figure fraction')
ax_cal[1].annotate(PANEL_LABELS[1], (0.55, 0.94), xycoords='figure fraction')
ax_fid[0].annotate(PANEL_LABELS[0], (0.05, 0.94), xycoords='figure fraction')
ax_fid[1].annotate(PANEL_LABELS[1], (0.55, 0.94), xycoords='figure fraction')
ax_qfi[0].annotate(PANEL_LABELS[0], (0.05, 0.94), xycoords='figure fraction')
ax_qfi[1].annotate(PANEL_LABELS[1], (0.55, 0.94), xycoords='figure fraction')

fig_cal.savefig(f"./figs/PLOT_{PLOT_IDX}_sim_cal.pdf", format='pdf', bbox_inches='tight')
fig_fid.savefig(f"./figs/PLOT_{PLOT_IDX}_sim_fid.pdf", format='pdf', bbox_inches='tight')
fig_qfi.savefig(f"./figs/PLOT_{PLOT_IDX}_sim_qfi.pdf", format='pdf', bbox_inches='tight')

plt.show()
