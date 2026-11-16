import matplotlib.pyplot as plt
import matplotlib
import numpy as np
import pickle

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

β_range = np.arange(0.0, 1.6, 0.01)

data_cts_free  = np.zeros_like(β_range)
data_cts_noisy = np.zeros_like(β_range)
data_gibbs_free  = np.zeros_like(β_range)
data_gibbs_noisy = np.zeros_like(β_range)

for n, β in enumerate(β_range):
    with open(f"./cts_BFGS_0.01/cts0.785_noisyFalse_beta{β:.3f}_h2.000.pkl", 'rb') as inf:
        df = pickle.load(inf)
        data_cts_free[n] = df['final_infidelity']
    with open(f"./cts_COBYLA_0.01/cts0.785_noisyTrue_beta{β:.3f}_h2.000.pkl", 'rb') as inf:
        df = pickle.load(inf)
        data_cts_noisy[n] = df['final_infidelity']
    with open(f"./gibbs_COBYLA_0.01/gibbs_noisyFalse_beta{β:.3f}_h2.000.pkl", 'rb') as inf:
        df = pickle.load(inf)
        data_gibbs_free[n] = df['final_infidelity']
    with open(f"./gibbs_COBYLA_0.01/gibbs_noisyTrue_beta{β:.3f}_h2.000.pkl", 'rb') as inf:
        df = pickle.load(inf)
        data_gibbs_noisy[n] = df['final_infidelity']

fig, ax = plt.subplots(nrows=2, figsize=(3.5, 3.2), dpi=300, sharey=True)

ax[0].scatter(β_range, data_gibbs_free,  marker='o', s=15, color='C1', label='Noiseless')
ax[0].scatter(β_range, data_gibbs_noisy, marker='x', s=15, color='C0', label='Noisy')
ax[1].scatter(β_range, data_cts_free,    marker='o', s=15, color='C1')
ax[1].scatter(β_range, data_cts_noisy,   marker='x', s=15, color='C0')

ax[0].legend(fontsize=LABEL_FONTSIZE)

ax[0].grid(color='0.85')
ax[1].grid(color='0.85')

ax[0].set_yscale('log')
ax[1].set_yscale('log')

ax[0].set_xlabel(r"Target $\beta$")
ax[1].set_xlabel(r"Target $\beta$")
ax[0].set_ylabel(r"Opt. Infidelity")
ax[1].set_ylabel(r"Opt. Infidelity")

fig.tight_layout()

ax[0].annotate(PANEL_LABELS[0], (0.04, 0.95), xycoords='figure fraction')
ax[1].annotate(PANEL_LABELS[1], (0.04, 0.48), xycoords='figure fraction')

fig.savefig("PLOT__2qConvergence.pdf", format='pdf', bbox_inches='tight')

plt.show()
