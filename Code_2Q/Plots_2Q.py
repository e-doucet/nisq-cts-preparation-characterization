import matplotlib.pyplot as plt
import numpy as np
import pickle
import scipy.optimize

from numpy import sin, cos, sinh, cosh, sqrt, tanh, arctanh, pi
from qutip import *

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

###############################################################################
# DIR    = "forte-enterprise-simulator"
# PREFIX = "ionq-noisy"          # Prefix identifying which data files to use
# PANEL_LABELS = ["(a)", "(b)"]

DIR    = "forte-enterprise-hardware"
PREFIX = "ionq-forte-enterprise"          # Prefix identifying which data files to use
PANEL_LABELS = ["(c)", "(d)"]

TGT_IDX = 17
CALIB_H = 2.0
###############################################################################



###############################################################################
# Helper functions for extracting information
# Using BIN for the keysets for the actual experiment!
###############################################################################
def generate_keysets_for_count(nbits, mask, shift, keytype='bin'):
    keysets = {}
    for n in range(2**nbits):
        if keytype == 'hex':
            key = f"0x{n:0x}"
        elif keytype == 'bin':
            key = bin(n)[2:].zfill(nbits)

        v = (n & mask) >> shift
        if v in keysets:
            keysets[v].append(key)
        else:
            keysets[v] = [key]
    return keysets

# CALIBRATION REGISTER DEFINITIONS
# Bits 0 & 1 is measurement of ancilla (compute purity from this)
# Bits 2 & 3 is measurement of system 
keys_anc  = generate_keysets_for_count(4, 0b0011, 0)
keys_sys  = generate_keysets_for_count(4, 0b1100, 2)
keys_sys1 = generate_keysets_for_count(4, 0b0100, 2)
keys_sys2 = generate_keysets_for_count(4, 0b1000, 3)

# SQFI MEASUREMENT REGISTER DEFINITIONS
# Bits 0 & 1 is measurement of ancilla for FIXED state (compute purity from this)
# Bits 4 & 5 is measurement of ancilla for SWEPT state (compute purity from this)
# Bits 2 & 6 comprise the first CZ measurement
# Bits 3 & 7 comprise the second CZ measurement
keys_ancF = generate_keysets_for_count(8, 0b00000011, 0)
keys_ancS = generate_keysets_for_count(8, 0b00110000, 4)
keys_cz1  = generate_keysets_for_count(8, 0b01000100, 2)
keys_cz2  = generate_keysets_for_count(8, 0b10001000, 3)

###############################################################################
# Numerical calculation of exact (conditional) thermal states
###############################################################################
def thermal_state(β, h=2.0):
    Htfi = sum([
        tensor(sigmaz(), sigmaz()),
        h * tensor(sigmax(), qeye(2)),
        h * tensor(qeye(2), sigmax())
    ])
    return (-β * Htfi).expm().unit()

def cts_state(β, h=2.0, χ=pi/4):
    Htfi = sum([
        tensor(sigmaz(), sigmaz()),
        h * tensor(sigmax(), qeye(2)),
        h * tensor(qeye(2), sigmax())
    ])

    Us = (-1j*pi/2 * (sin(χ)*sigmax() + cos(χ)*sigmaz())).expm()
    xz_pointer_basis = [
        tensor(Us, Us) * ket('gg'),
        tensor(Us, Us) * ket('ge'),
        tensor(Us, Us) * ket('eg'),
        tensor(Us, Us) * ket('ee')
    ]

    G = sum([
        ψ.proj() * expect(Htfi, ψ)
        for ψ in xz_pointer_basis
    ])
    return (-β * G).expm().unit()

###############################################################################
# Calibration functions
###############################################################################
def _gibbs_eX_from_temp(β):
    k = sqrt(1 + 4*CALIB_H**2)
    num = 4*CALIB_H * sinh(k*β)
    den = k*(cosh(β) + cosh(k*β))
    return -num/den

def temp_estimate_gibbs_onlyX(ex):
    # Let k = sqrt(1 + 4 h^2), then the expectation value of X1 + X2 in the Gibbs state is
    #               - 4h Sinh[β]
    #   <H> = ------------------------
    #          k(Cosh[β] + Cosh[k β])
    # This has no nice inverse, so we numerically invert to estimate the temperature
    β_range = np.linspace(0, 2, 1000)
    # Need negatives because of how np.interp() works
    return np.interp(-1*ex, -1*_gibbs_eX_from_temp(β_range), β_range)

def _cts_eX_from_temp(β):
    return -2 * tanh(CALIB_H * β)

def temp_estimate_cts_onlyX(ex):
    # Given the choice χ = π/4, the expectation value of X1 + X2 in the CTS is
    #   <H> = -2 Tanh[h β]
    # which can be inverted to give
    #    β  = -(1/h) ArcTanh[<H>/2]
    return -(1/CALIB_H)*arctanh(ex / 2) 

def process_calibration_onlyX(filename, temperature_estimator):
    with open(filename, 'rb') as inf:
        cf = pickle.load(inf)

    N_points = len(cf['results_list_x'])

    βs_tgt, βs_act = [], []
    eH_act, eX_act, eZ_act = [], [], []
    for args, res_x in zip(cf['args_list'], cf['results_list_x']):
        # X basis measurement, first and second qubits separately
        pX1s, pX2s = np.zeros(2), np.zeros(2)
        for i in range(2):
            pX1s[i] = sum([res_x.get(k, 0) for k in keys_sys1[i]]) / cf['nshots']
            pX2s[i] = sum([res_x.get(k, 0) for k in keys_sys2[i]]) / cf['nshots']

        expect_X1 = pX1s.dot([1, -1])
        expect_X2 = pX2s.dot([1, -1])

        βs_tgt.append(args['β'])
        βs_act.append(temperature_estimator(expect_X1 + expect_X2))

        eX_act.append(expect_X1 + expect_X2)

    return { 
        'βs_tgt': np.array(βs_tgt), 
        'βs_act': np.array(βs_act), 
        'eX_act': np.array(eX_act)
    }

###############################################################################
# Superfidelity and SQFI estimation functions
###############################################################################
def superfidelity(A, B):
    return (A*B).tr() + sqrt(1 - (A*A).tr())*sqrt(1 - (B*B).tr())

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

def numerical_estimate_qfi(state_func, β0, βs, tol=1e-10):
    ρ0 = state_func(β0)

    Fs = []
    for β in βs:
        if abs(β - β0) < tol:
            Fs.append(np.nan)
        else:
            Fs.append(8/((β - β0)**2) * (1 - sqrt(superfidelity(ρ0, state_func(β)))))
    return np.array(Fs)

def numerical_estimate_real_qfi(state_func, β0, βs, tol=1e-10):
    ρ0 = state_func(β0)

    Fs = []
    for β in βs:
        if abs(β - β0) < tol:
            Fs.append(np.nan)
        else:
            Fs.append(8/((β - β0)**2) * (1 - fidelity(ρ0, state_func(β))))
    return np.array(Fs)

def process_superfidelity_measurements(filename):
    with open(filename, 'rb') as inf:
        df = pickle.load(inf)

    sfids = []
    for res in df['results_list']:
        counts_ancF = np.zeros(4)
        counts_ancS = np.zeros(4)
        counts_cz1  = np.zeros(4)
        counts_cz2  = np.zeros(4)
        for i, keys in keys_ancF.items():
            counts_ancF[i] = sum([res.get(k, 0) for k in keys])
        for i, keys in keys_ancS.items():
            counts_ancS[i] = sum([res.get(k, 0) for k in keys])
        for i, j in enumerate([0b00000, 0b00001, 0b10000, 0b10001]):
            counts_cz1[i] = sum([res.get(k, 0) for k in keys_cz1[j]])
            counts_cz2[i] = sum([res.get(k, 0) for k in keys_cz2[j]])

        probs_ancF = counts_ancF / df['nshots']
        probs_ancS = counts_ancS / df['nshots']
        probs_cz1  = counts_cz1  / df['nshots']
        probs_cz2  = counts_cz2  / df['nshots']

        tr_Fsq = sum(probs_ancF ** 2)
        tr_Ssq = sum(probs_ancS ** 2)
        tr_FS  = 0
        for i, ci in enumerate([1, 1, 1, -1]):
            for j, cj in enumerate([1, 1, 1, -1]):
                tr_FS += (ci*cj) * probs_cz1[i]*probs_cz2[j]
        super_fidelity = tr_FS + np.sqrt(1 - tr_Fsq)*np.sqrt(1 - tr_Ssq)

        sfids.append(super_fidelity)

    return np.array(sfids)





###############################################################################
# Process data for plots
###############################################################################
calibration_gibbs = process_calibration_onlyX(f"{DIR}/{PREFIX}_calibration_tgt{TGT_IDX}_gibbs.pkl", temp_estimate_gibbs_onlyX)
βs_tgt_g = calibration_gibbs['βs_tgt']
βs_act_g = calibration_gibbs['βs_act']

calibration_cts = process_calibration_onlyX(f"{DIR}/{PREFIX}_calibration_tgt{TGT_IDX}_cts.pkl", temp_estimate_cts_onlyX)
βs_tgt_c = calibration_cts['βs_tgt']
βs_act_c = calibration_cts['βs_act']

sfids_g = process_superfidelity_measurements(f"{DIR}/{PREFIX}_measurement_tgt{TGT_IDX}_gibbs.pkl")
sfids_c = process_superfidelity_measurements(f"{DIR}/{PREFIX}_measurement_tgt{TGT_IDX}_cts.pkl")

βs_num_g = np.linspace(0, βs_tgt_g[-1], 300)
βs_num_c = np.linspace(0, βs_tgt_g[-1], 300)
sfids_num_g = np.array([superfidelity(thermal_state(βs_act_g[TGT_IDX]), thermal_state(β)) for β in βs_num_g])
sfids_num_c = np.array([superfidelity(cts_state    (βs_act_c[TGT_IDX]), cts_state    (β)) for β in βs_num_c])

sqfi_cor_g   = estimate_qfi(sfids_g, βs_act_g, TGT_IDX, corrected=True)
sqfi_cor_c   = estimate_qfi(sfids_c, βs_act_c, TGT_IDX, corrected=True)
sqfi_uncor_g = estimate_qfi(sfids_g, βs_act_g, TGT_IDX, corrected=False)
sqfi_uncor_c = estimate_qfi(sfids_c, βs_act_c, TGT_IDX, corrected=False)

sqfi_num_g   = numerical_estimate_qfi(thermal_state, βs_act_g[TGT_IDX], βs_num_g)
sqfi_num_c   = numerical_estimate_qfi(cts_state    , βs_act_c[TGT_IDX], βs_num_c)
rqfi_num_g   = numerical_estimate_real_qfi(thermal_state, βs_act_g[TGT_IDX], βs_num_g)
rqfi_num_c   = numerical_estimate_real_qfi(cts_state    , βs_act_c[TGT_IDX], βs_num_c)


def _ff(x, a, b):
    return a * (1 - 1/(1 + np.exp(-b*x)))

def fit_qfi_params_v3(indices):
    xs = βs_act_c[indices]
    ys = sqfi_cor_c[indices]
    ds = abs(sqfi_cor_c[indices] - sqfi_uncor_c[indices])
    opt = scipy.optimize.curve_fit(_ff, xs, ys, sigma=ds, absolute_sigma=True)
    print(indices)
    return opt[0]

nskip = 0


opt = fit_qfi_params_v3(list(range(TGT_IDX-nskip)) + list(range(TGT_IDX+nskip+1,31)))

sqfi_fit_c = _ff(βs_act_c, *opt)

#fig, ax = plt.subplots(figsize=(9, 8), nrows=2, ncols=2)
#
#cg = calibration_gibbs
#cc = calibration_cts
#
#ax[0,0].plot(cg['βs_tgt'], _gibbs_eX_from_temp(cg['βs_tgt']), color='black', linestyle='--')
#ax[0,0].scatter(cg['βs_tgt'], cg['eX_act'], color='C0')
#ax[0,1].plot(cg['βs_tgt'], cg['βs_tgt'], color='black', linestyle='--')
#ax[0,1].scatter(cg['βs_tgt'], cg['βs_act'], color='C0')
#
#ax[1,0].plot(cc['βs_tgt'], _cts_eX_from_temp(cc['βs_tgt']), color='black', linestyle='--')
#ax[1,0].scatter(cc['βs_tgt'], cc['eX_act'], color='C1')
#ax[1,1].plot(cc['βs_tgt'], cc['βs_tgt'], color='black', linestyle='--')
#ax[1,1].scatter(cc['βs_tgt'], cc['βs_act'], color='C1')
#
#fig.tight_layout()
#plt.show()


print("Gibbs tgt: ", numerical_estimate_qfi(thermal_state, βs_tgt_g[TGT_IDX], [βs_tgt_g[TGT_IDX]+1e-6]))
print("Gibbs act: ", numerical_estimate_qfi(thermal_state, βs_act_g[TGT_IDX], [βs_act_g[TGT_IDX]+1e-6]))
print("GibbsRtgt: ", numerical_estimate_real_qfi(thermal_state, βs_tgt_g[TGT_IDX], [βs_tgt_g[TGT_IDX]+1e-6]))
print("GibbsRact: ", numerical_estimate_real_qfi(thermal_state, βs_act_g[TGT_IDX], [βs_act_g[TGT_IDX]+1e-6]))
print("  CTS tgt: ", numerical_estimate_qfi(cts_state, βs_tgt_c[TGT_IDX], [βs_tgt_c[TGT_IDX]+1e-6]))
print("  CTS act: ", numerical_estimate_qfi(cts_state, βs_act_c[TGT_IDX], [βs_act_c[TGT_IDX]+1e-6]))
print("  CTSRtgt: ", numerical_estimate_real_qfi(cts_state, βs_tgt_c[TGT_IDX], [βs_tgt_c[TGT_IDX]+1e-6]))
print("  CTSRact: ", numerical_estimate_real_qfi(cts_state, βs_act_c[TGT_IDX], [βs_act_c[TGT_IDX]+1e-6]))


###############################################################################
# Make plots
###############################################################################
import matplotlib.pyplot as plt

fig_cal, ax_cal = plt.subplots(figsize=(3.5, 2), ncols=2, dpi=300, sharey=True, sharex=True)
fig_fid, ax_fid = plt.subplots(figsize=(3.5, 2), ncols=2, dpi=300, sharey=True, sharex=True)
fig_qfi, ax_qfi = plt.subplots(figsize=(3.5, 2), ncols=2, dpi=300, sharey=True, sharex=True)

# Plot generation for testing
#fig, ax = plt.subplots(figsize=(3.5, 6), nrows=3, ncols=2, dpi=150, sharey='row', sharex='row')
#
#ax_cal = [ax[0,0], ax[0,1]]
#ax_fid = [ax[1,0], ax[1,1]]
#ax_qfi = [ax[2,0], ax[2,1]]


####
# CALIBRATION PLOTS
####
ax_cal[0].plot(βs_tgt_g, βs_tgt_g, linestyle='--', color='0.5', linewidth=1.5)
ax_cal[0].axvline(βs_tgt_g[TGT_IDX], color='C0', linestyle='-', linewidth=1.0)
ax_cal[0].axhline(βs_act_g[TGT_IDX], color='C1', linestyle='-', linewidth=1.0)
ax_cal[0].plot(βs_tgt_g, βs_act_g, color='black', linewidth=0.75, linestyle=':', marker='o', markersize=2, zorder=10)
ax_cal[0].grid(color='0.85')
ax_cal[0].set_xlabel(r"Target $\beta$")
ax_cal[0].set_ylabel(r"Prepared $\beta$")
ax_cal[0].set_title("Gibbs")
ax_cal[0].annotate(
    r"Est. $\beta = " + f"{βs_act_g[TGT_IDX]:.3f}$", 
    (0.04, 0.90), xycoords='axes fraction', 
    bbox=dict(facecolor='white', edgecolor='none', pad=1, alpha=0.5),
    fontsize=TICK_FONTSIZE
)
ax_cal[0].set_xticks([0.0, 0.2, 0.4, 0.6, 0.8])
ax_cal[0].set_xlim(-0.01, 0.81)

ax_cal[1].plot(βs_tgt_c, βs_tgt_c, linestyle='--', color='0.5', linewidth=1.5)
ax_cal[1].axvline(βs_tgt_c[TGT_IDX], color='C0', linestyle='-', linewidth=1.0)
ax_cal[1].axhline(βs_act_c[TGT_IDX], color='C1', linestyle='-', linewidth=1.0)
ax_cal[1].plot(βs_tgt_c, βs_act_c, color='black', linewidth=0.75, linestyle=':', marker='o', markersize=2, zorder=10)
ax_cal[1].grid(color='0.85')
ax_cal[1].set_xlabel(r"Target $\beta$")
ax_cal[1].set_title("CTS")
ax_cal[1].annotate(
    r"Est. $\beta = " + f"{βs_act_c[TGT_IDX]:.3f}$", 
    (0.04, 0.90), xycoords='axes fraction', 
    bbox=dict(facecolor='white', edgecolor='none', pad=1, alpha=0.5),
    fontsize=TICK_FONTSIZE
)
ax_cal[1].set_xticks([0.0, 0.2, 0.4, 0.6, 0.8])
ax_cal[1].set_xlim(-0.01, 0.81)

####
# SUPERINFIDELITY PLOTS
####
ax_fid[0].plot(βs_num_g, 1 - sqrt(sfids_num_g), color='0.5', linestyle='--', linewidth=1.5)
ax_fid[0].axvline(βs_act_g[TGT_IDX], color='C1', linestyle='-', linewidth=1.0)
ax_fid[0].plot(βs_act_g, 1 - sqrt(sfids_g    ), color='black', linewidth=0.75, linestyle=':', marker='o', markersize=2, zorder=10)
ax_fid[0].grid(color='0.85')
ax_fid[0].set_xlabel(r"Prepared $\beta'$")
ax_fid[0].set_ylabel(r"Super-infidelity $1 - \sqrt{G}$")
ax_fid[0].set_title("Gibbs")
ax_fid[0].annotate(
    r"$\tilde{G}(\rho_\beta) = " + f"{sfids_g[TGT_IDX]:.3f}$",
    (0.40, 0.90), xycoords='axes fraction',
    bbox=dict(facecolor='white', edgecolor='none', pad=1, alpha=0.5),
    fontsize=TICK_FONTSIZE
)
ax_fid[0].set_xticks([0.0, 0.2, 0.4, 0.6, 0.8])
ax_fid[0].set_xlim(-0.01, 0.81)

ax_fid[1].plot(βs_num_c, 1 - sqrt(sfids_num_c), color='0.5', linestyle='--', linewidth=1.5)
ax_fid[1].axvline(βs_act_c[TGT_IDX], color='C1', linestyle='-', linewidth=1.0)
ax_fid[1].plot(βs_act_c, 1 - sqrt(sfids_c    ), color='black', linewidth=0.75, linestyle=':', marker='o', markersize=2, zorder=10)
ax_fid[1].grid(color='0.85')
ax_fid[1].set_xlabel(r"Prepared $\beta'$")
ax_fid[1].set_title("CTS")
ax_fid[1].annotate(
    r"$\tilde{G}(\rho_\beta) = " + f"{sfids_c[TGT_IDX]:.3f}$",
    (0.40, 0.90), xycoords='axes fraction',
    bbox=dict(facecolor='white', edgecolor='none', pad=1, alpha=0.5),
    fontsize=TICK_FONTSIZE
)
ax_fid[1].set_xticks([0.0, 0.2, 0.4, 0.6, 0.8])
ax_fid[1].set_xlim(-0.01, 0.81)

####
# SUB-QFI PLOTS
####
ax_qfi[0].plot(βs_num_g, sqfi_num_g  , color='0.5', linestyle='--', linewidth=1.5, zorder=1)
ax_qfi[0].plot(βs_num_g, rqfi_num_g  , color='0.5', linestyle='-.', linewidth=1.0, zorder=1)
#ax_qfi[0].plot(βs_num_c, sqfi_num_c  , color='C4', linestyle='--', linewidth=1.5, zorder=-6)
ax_qfi[0].plot(βs_act_g, sqfi_uncor_g, linewidth=0.75, linestyle=':', color='purple', marker='o', markersize=2, zorder=2)
ax_qfi[0].plot(βs_act_g, sqfi_cor_g  , linewidth=0.75, linestyle=':', color='black' , marker='o', markersize=2, zorder=1)
ax_qfi[0].axvline(βs_act_g[TGT_IDX], color='C1', linestyle='-', linewidth=1.0)
ax_qfi[0].grid(color='0.85')
ax_qfi[0].set_xlabel(r"Prepared $\beta'$")
ax_qfi[0].set_ylabel(r"SQFI estimate")
ax_qfi[0].set_title("Gibbs")
#ax_qfi[0].annotate(
#    r"$\mathcal{I}^*_{\rm est} \approx " + f"{_ff(β0, *opt):.3f}$",
#    (0.04, 0.91), xycoords='axes fraction',
#    bbox=dict(facecolor='white', edgecolor='none', pad=1, alpha=0.5),
#    fontsize=TICK_FONTSIZE
#)
ax_qfi[0].set_xticks([0.0, 0.2, 0.4, 0.6, 0.8])
ax_qfi[0].set_xlim(-0.01, 0.81)
ax_qfi[0].set_ylim(-1, 13)


ax_qfi[1].plot(βs_num_c, sqfi_num_c  , color='0.5', linestyle='--', linewidth=1.5, zorder=1)
ax_qfi[1].plot(βs_num_c, rqfi_num_c  , color='0.5', linestyle='-.', linewidth=1.0, zorder=1)
# ax_qfi[1].plot(βs_num_g, sqfi_num_g  , color='C4', linestyle='--', linewidth=1.5, zorder=-6)
ax_qfi[1].plot(βs_act_c, sqfi_fit_c, linewidth=1.5, color='C2', zorder=1)
ax_qfi[1].plot(βs_act_c, sqfi_uncor_c, linewidth=0.75, linestyle=':', color='purple', marker='o', markersize=2, zorder=2)
ax_qfi[1].plot(βs_act_c, sqfi_cor_c  , linewidth=0.75, linestyle=':', color='black' , marker='o', markersize=2, zorder=1)
ax_qfi[1].axvline(βs_act_c[TGT_IDX], color='C1', linestyle='-', linewidth=1.0)
ax_qfi[1].grid(color='0.85')
ax_qfi[1].set_xlabel(r"Prepared $\beta'$")
ax_qfi[1].set_title("CTS")
ax_qfi[1].annotate(
   r"$\mathcal{I}^*_{\rm est} \approx " + f"{_ff(βs_act_c[TGT_IDX], *opt):.2f}$",
   (0.04, 0.91), xycoords='axes fraction',
   bbox=dict(facecolor='white', edgecolor='none', pad=1, alpha=0.5),
   fontsize=TICK_FONTSIZE
)
ax_qfi[1].set_xticks([0.0, 0.2, 0.4, 0.6, 0.8])
ax_qfi[1].set_xlim(-0.01, 0.81)
ax_qfi[1].set_ylim(-1, 13)
print(_ff(βs_act_c[TGT_IDX], *opt))

fig_cal.tight_layout()
fig_fid.tight_layout()
fig_qfi.tight_layout()

ax_cal[0].annotate(PANEL_LABELS[0], (0.05, 0.94), xycoords='figure fraction')
ax_cal[1].annotate(PANEL_LABELS[1], (0.55, 0.94), xycoords='figure fraction')
ax_fid[0].annotate(PANEL_LABELS[0], (0.05, 0.94), xycoords='figure fraction')
ax_fid[1].annotate(PANEL_LABELS[1], (0.55, 0.94), xycoords='figure fraction')
ax_qfi[0].annotate(PANEL_LABELS[0], (0.05, 0.94), xycoords='figure fraction')
ax_qfi[1].annotate(PANEL_LABELS[1], (0.55, 0.94), xycoords='figure fraction')

fig_cal.savefig(f"{DIR}/PLOT__{PREFIX}_tgt{TGT_IDX}_tfi_cal.pdf", format='pdf', bbox_inches='tight')
fig_fid.savefig(f"{DIR}/PLOT__{PREFIX}_tgt{TGT_IDX}_tfi_fid.pdf", format='pdf', bbox_inches='tight')
fig_qfi.savefig(f"{DIR}/PLOT__{PREFIX}_tgt{TGT_IDX}_tfi_qfi.pdf", format='pdf', bbox_inches='tight')

plt.show()
