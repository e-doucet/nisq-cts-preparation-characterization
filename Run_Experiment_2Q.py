import numpy as np
import pickle
from numpy import pi, cos, tanh, arccos

from qiskit import QuantumCircuit, transpile
from qiskit.circuit import Parameter
from qiskit.quantum_info import SparsePauliOp, partial_trace
from qiskit_aer import AerSimulator

import json
from qiskit_ionq import IonQProvider, ErrorMitigation

import warnings


###############################################################################
PREFIX  = "ionq-noisy"  # Prefix used to identify these data files
TGT_IDX = 14        # Fixed β to compute the SQFI for is 0.03 * TGT_IDX
###############################################################################




###############################################################################
# Set up Aer simulator backend
###############################################################################
#LOCAL_backend = AerSimulator(method='density_matrix')

###############################################################################
# Set up IonQ simulator backend
###############################################################################
with open("/home/emery/ionq-api-key.json", 'r') as inf:
    IONQ_API_KEY = json.load(inf)['apiKey']

NSHOTS        = 10000                       # Seems to be maximum allowed
NOISE_MODEL   = "forte-enterprise-1"
BACKEND_NAME  = "ionq_simulator"
IONQ_provider = IonQProvider(IONQ_API_KEY)
IONQ_backend  = IONQ_provider.get_backend(BACKEND_NAME)
if NOISE_MODEL is not None:
    IONQ_backend.set_options(noise_model=NOISE_MODEL)

###############################################################################
# GIBBS :: Parameters to build a calibration curve for
###############################################################################
CALIB_GIBBS_H = 2.0
CALIB_GIBBS_λ = 1.3258176636680326            # Copied from Mathematica
CALIB_GIBBS_pts = [                           # Copied from Mathematica
#    β     θa                  θb  
    (0.  , 1.5707963270628904, 1.5707963267971798),
    (0.03, 1.6475673879534332, 1.6176257858758936),
    (0.06, 1.7238879652780281, 1.6643527165034562),
    (0.09, 1.799320658849797 , 1.7108757080500634),
    (0.12, 1.8734533241853664, 1.7570955578826395),
    (0.15, 1.9459095299013567, 1.8029162995964974),
    (0.18, 2.0163567229738337, 1.8482461518230482),
    (0.21, 2.0845117554862798, 1.892998363964998 ),
    (0.24, 2.1501437691146754, 1.9370919322264277),
    (0.27, 2.213074538518461 , 1.9804521946400053),
    (0.3 , 2.273176713069295 , 2.0230112784852414),
    (0.33, 2.330370369968382 , 2.064708411247583 ),
    (0.36, 2.384618391484073 , 2.1054900953169273),
    (0.39, 2.435921138806309 , 2.1453101543973507),
    (0.42, 2.484310831071805 , 2.1841296636318916),
    (0.45, 2.5298459693442705, 2.2219167758224634),
    (0.48, 2.5726060523705843, 2.258646466012156 ),
    (0.51, 2.6126866769554926, 2.294300168296559 ),
    (0.54, 2.6501953436400574, 2.3288654436607716),
    (0.57, 2.685247622951064 , 2.362335490137407 ),
    (0.6 , 2.717964059962703 , 2.394708711944064 ),
    (0.63, 2.748467562245091 , 2.4259882393574923),
    (0.66, 2.776881290846681 , 2.4561814549266368),
    (0.69, 2.8033269965161915, 2.485299511817938 ),
    (0.72, 2.8279237217105906, 2.5133568857286095),
    (0.75, 2.8507868908705993, 2.5403709222275683),
    (0.78, 2.872027525436743 , 2.5663614354021855),
    (0.81, 2.891751835836536 , 2.5913503083193565),
    (0.84, 2.9100609439209664, 2.6153611296125088),
    (0.87, 2.9270506578290325, 2.63841887526875  ),
    (0.9 , 2.9428114958855756, 2.6605495962711565)
]

###############################################################################
# CTS :: Parameters to build a calibration curve for
###############################################################################
CALIB_CTS_H = 2.0
CALIB_CTS_λ = 2 * (pi/4 - 0.0)      # Rotate by twice χ, we work with χ = π/4
CALIB_CTS_pts = [                   # Optimized using L_BFGS_B and noiseless simulation, errors around 1e-14
    (0.0 , 0.0               , 1.570796221134353 , 1.9723875058036766, 2.740001389603743 ),
    (0.03, 1.5444428323854382, 2.6717456906026973, 3.061006953434153 , 2.039906802473653 ),
    (0.06, 0.0               , 1.690509316232234 , 0.1981527754053024, 1.492356501720559 ),
    (0.09, 1.641988533380701 , 2.059434335153067 , 2.899115602285692 , 2.628164520520245 ),
    (0.12, 0.5337944844440067, 1.2747305983495874, 1.5707963507038603, 0.2377286383132004),
    (0.15, 0.0               , 1.8663950041033217, 2.335332094853439 , 2.0814582248829385),
    (0.18, 0.0               , 1.9232631621077896, 1.785168820092615 , 2.5747535525061926),
    (0.21, 0.4439065334659253, 1.5350598318927429, 1.5707963610375357, 2.73342239254543  ),
    (0.24, 1.5665812496209834, 2.6832444834764213, 1.570796376648182 , 2.679029535662035 ),
    (0.27, 1.3380488330819997, 1.2155294228918967, 0.679417377407684 , 2.564971275577614 ),
    (0.3 , 3.141592550031248 , 1.0038606855375183, 2.9848971841060212, 1.981036489105006 ),
    (0.33, 1.469209864588369 , 1.022796913314606 , 0.8380084618998299, 2.3460985372012435),
    (0.36, 1.2733628018032486, 1.28658257613669  , 2.2755807190327566, 0.659735200831643 ),
    (0.39, 1.2611449861731228, 1.303743842746514 , 0.9239968953859847, 2.4453322631239383),
    (0.42, 0.8486870843994838, 3.0934012947957954, 0.787199032896756 , 1.5240594091374835),
    (0.45, 3.02708642264642  , 0.8868204385164727, 1.5707956971991404, 2.3431094276215916),
    (0.48, 0.8386704815106732, 1.5715772770334053, 1.5707963624871284, 0.8394512953516343),
    (0.51, 1.719905148057175 , 2.1138518106445385, 1.5707963415812884, 2.262960699800636 ),
    (0.54, 0.7238046327095636, 1.9625603538381735, 0.9764457954333245, 2.5865560442168047),
    (0.57, 1.5457106009717123, 1.0716418238811796, 1.914350625588502 , 1.0360270208104123),
    (0.6 , 3.1415926525608695, 0.5851043308736044, 0.9558362326661575, 1.5409403399496708),
    (0.63, 1.2803319250689429, 1.3898385731844332, 1.8626656744477155, 1.0014643200150297),
    (0.66, 1.328553229652877 , 2.28365611846355  , 1.8298493099269983, 1.9699055671154633),
    (0.69, 0.6088038747840055, 2.039861155831116 , 1.5707967355665005, 2.063723605513883 ),
    (0.72, 0.7926133172355809, 1.9480471000541788, 1.8573574688224566, 0.9450708341470458),
    (0.75, 0.0               , 2.7025246451527694, 2.397079106184297 , 1.1835815477501883),
    (0.78, 1.6087037675230385, 1.118643950985352 , 1.570796269173176 , 1.9850413396252136),
    (0.81, 2.264708612903794 , 1.231872286014733 , 1.7606436437821174, 2.0569962565085538),
    (0.84, 0.8885984777953922, 1.884474201040452 , 1.5707960888253967, 1.939316460958638 ),
    (0.87, 1.4931271371045716, 1.30096442770403  , 1.5707963036679562, 1.223295156124777 ),
    (0.9 , 1.0409756457888608, 1.7729818627870684, 1.570796443188419 , 1.2431611895562085)
]

###############################################################################
# GIBBS :: Calibration circuit, SQFI measurement circuit
###############################################################################
def make_gibbs_calibration_circuit(measure_basis='z'):
    qc = QuantumCircuit(4)

    θa = Parameter("θa")
    θb = Parameter("θb")
    λ  = Parameter("λ")

    # U_{anc} using numerically-optimized parameters
    qc.ry(θa, 0)
    qc.cx(0, 1)
    qc.ry(θb, 0)
    # Entangling layer
    qc.cx(0, 2)
    qc.cx(1, 3)
    # U_{sys} using analytically-optimized parameters
    qc.x(2)
    qc.cry(λ, 2, 3)
    qc.x(2)
    qc.h(2)
    qc.cx(2, 3)

    if measure_basis == 'x' or measure_basis == 'X':
        qc.h(2)
        qc.h(3)
        qc.measure_all()
    elif measure_basis == 'z' or measure_basis == 'Z':
        qc.measure_all()
    else:
        raise f"Unknown measure_basis '{measure_basis}'"

    return qc



def make_gibbs_sqfi_measurement_circuit():
    qc = QuantumCircuit(8)

    Pλ = Parameter("λ")
    Pfθa, Pfθb = Parameter("fθa"), Parameter("fθb")
    Psθa, Psθb = Parameter("sθa"), Parameter("sθb")

    ## Preparation of the FIXED state we compute the SQFI for
    # Ancillas: 0 1
    # System  : 2 3
    qc.ry(Pfθa, 0)
    qc.cx(0, 1)
    qc.ry(Pfθb, 0)
    qc.cx(0, 2)
    qc.cx(1, 3)
    qc.x(2)
    qc.cry(Pλ, 2, 3)
    qc.x(2)
    qc.h(2)
    qc.cx(2, 3)

    ## Preparation of the SWEPT state 
    # Ancillas: 4 5
    # System  : 6 7
    qc.ry(Psθa, 4)
    qc.cx(4, 5)
    qc.ry(Psθb, 4)
    qc.cx(4, 6)
    qc.cx(5, 7)
    qc.x(6)
    qc.cry(Pλ, 6, 7)
    qc.x(6)
    qc.h(6)
    qc.cx(6, 7)

    ## Parallel bell basis measurement for estimating Tr[ρσ]
    qc.cx(2, 6)
    qc.cx(3, 7)
    qc.h(2)
    qc.h(3)

    qc.measure_all()

    return qc

###############################################################################
# CTS :: Calibration circuit, SQFI measurement circuit
###############################################################################
def make_cts_calibration_circuit(measure_basis='z'):
    qc = QuantumCircuit(4)

    θa = Parameter("θa")
    θb = Parameter("θb")
    θc = Parameter("θc")
    θd = Parameter("θd")
    λ  = Parameter("λ")

    # U_{anc} using numerically-optimized parameters
    qc.ry(θa, 0)
    qc.ry(θc, 1)
    qc.cx(0, 1)
    qc.ry(θb, 0)
    qc.ry(θd, 1)
    # Entangling layer
    qc.cx(0, 2)
    qc.cx(1, 3)
    # U_{sys} using analytically-optimized parameters
    qc.ry(λ, 2)
    qc.ry(λ, 3)

    if measure_basis == 'x' or measure_basis == 'X':
        qc.h(2)
        qc.h(3)
        qc.measure_all()
    elif measure_basis == 'z' or measure_basis == 'Z':
        qc.measure_all()
    else:
        raise f"Unknown measure_basis '{measure_basis}'"

    return qc

def make_cts_sqfi_measurement_circuit():
    qc = QuantumCircuit(8)

    Pλ = Parameter("λ")
    Pfθa, Pfθb, Pfθc, Pfθd = Parameter("fθa"), Parameter("fθb"), Parameter("fθc"), Parameter("fθd")
    Psθa, Psθb, Psθc, Psθd = Parameter("sθa"), Parameter("sθb"), Parameter("sθc"), Parameter("sθd")

    ## Preparation of the FIXED state we compute the SQFI for
    # Ancillas: 0 1
    # System  : 2 3
    qc.ry(Pfθa, 0)
    qc.ry(Pfθc, 1)
    qc.cx(0, 1)
    qc.ry(Pfθb, 0)
    qc.ry(Pfθd, 1)
    qc.cx(0, 2)
    qc.cx(1, 3)
    qc.ry(Pλ, 2)
    qc.ry(Pλ, 3)

    ## Preparation of the SWEPT state 
    # Ancillas: 4 5
    # System  : 6 7
    qc.ry(Psθa, 4)
    qc.ry(Psθc, 5)
    qc.cx(4, 5)
    qc.ry(Psθb, 4)
    qc.ry(Psθd, 5)
    qc.cx(4, 6)
    qc.cx(5, 7)
    qc.ry(Pλ, 6)
    qc.ry(Pλ, 7)

    ## Parallel bell basis measurement for estimating overlaps
    qc.cx(2, 6)
    qc.cx(3, 7)
    qc.h(2)
    qc.h(3)

    qc.measure_all()

    return qc


###############################################################################
# Create the full list of circuits to submit
warnings.filterwarnings('ignore') # qiskit-ionq generates tons of spurious warnings
    # IonQ recommends optimization_level=1 (or =0)
    # https://docs.ionq.com/sdks/qiskit
backend=IONQ_backend
###############################################################################

###
# GIBBS, calibration
qc_gibbs_cal_x = make_gibbs_calibration_circuit(measure_basis='x')

circ_list_calib_gibbs, args_list_calib_gibbs = [], []
for pβ, pθa, pθb in CALIB_GIBBS_pts:
    params = {'θa': pθa, 'θb' : pθb, 'λ': CALIB_GIBBS_λ}

    tc_x = transpile(qc_gibbs_cal_x.assign_parameters(params), backend=backend, optimization_level=1) 
    tc_x.name = f"{pβ:.1f} : {pθa:.3f}/{pθb:.3f}/X"
    circ_list_calib_gibbs.append(tc_x)
    args_list_calib_gibbs.append({'basis': 'x', 'β': pβ} | params)


###
# CTS, calibration
qc_cts_cal_x = make_cts_calibration_circuit(measure_basis='x')

circ_list_calib_cts, args_list_calib_cts = [], []
for pβ, pθa, pθb, pθc, pθd in CALIB_CTS_pts:
    params = {'θa': pθa, 'θb': pθb, 'θc': pθc, 'θd': pθd, 'λ': CALIB_CTS_λ}

    tc_x = transpile(qc_cts_cal_x.assign_parameters(params), backend=backend, optimization_level=1) 
    tc_x.name = f"{pβ:.1f} : {pθa:.3f}/{pθb:.3f}/{pθc:.3f}/{pθd:.3f}/X"
    circ_list_calib_cts.append(tc_x)
    args_list_calib_cts.append({'basis': 'x', 'β': pβ} | params)


###
# Gibbs, SQFI measurement
qc_gibbs_sqfi = make_gibbs_sqfi_measurement_circuit()

circ_list_sqfi_gibbs, args_list_sqfi_gibbs = [], []
for pβ, pθa, pθb in CALIB_GIBBS_pts:
    fixed_temp = CALIB_GIBBS_pts[TGT_IDX][0]
    swept_temp = pβ

    fixed_params = {
        'fθa': CALIB_GIBBS_pts[TGT_IDX][1],
        'fθb': CALIB_GIBBS_pts[TGT_IDX][2],
        'λ': CALIB_GIBBS_λ
    }
    swept_params = {
        'sθa': pθa,
        'sθb': pθb
    }


    tc = transpile(qc_gibbs_sqfi.assign_parameters(fixed_params | swept_params), backend=backend, optimization_level=1) 
    tc.name = f"Gibbs {swept_temp:.3f} : {fixed_temp:.3f}"
    circ_list_sqfi_gibbs.append(tc)
    args_list_sqfi_gibbs.append(fixed_params | swept_params)


###
# CTS, SQFI measurement
qc_cts_sqfi = make_cts_sqfi_measurement_circuit()

circ_list_sqfi_cts, args_list_sqfi_cts = [], []
for pβ, pθa, pθb, pθc, pθd in CALIB_CTS_pts:
    fixed_temp = CALIB_CTS_pts[TGT_IDX][0]
    swept_temp = pβ

    fixed_params = {
        'fθa': CALIB_CTS_pts[TGT_IDX][1],
        'fθb': CALIB_CTS_pts[TGT_IDX][2],
        'fθc': CALIB_CTS_pts[TGT_IDX][3],
        'fθd': CALIB_CTS_pts[TGT_IDX][4],
        'λ': CALIB_CTS_λ
    }
    swept_params = {
        'sθa': pθa,
        'sθb': pθb,
        'sθc': pθc,
        'sθd': pθd
    }


    tc = transpile(qc_cts_sqfi.assign_parameters(fixed_params | swept_params), backend=backend, optimization_level=1) 
    tc.name = f"CTS {swept_temp:.3f} : {fixed_temp:.3f}"
    circ_list_sqfi_cts.append(tc)
    args_list_sqfi_cts.append(fixed_params | swept_params)






print(f"Gibbs state calibration: Final circuit list contains {len(circ_list_calib_gibbs)} entries")
print(f"CTS calibration: Final circuit list contains {len(circ_list_calib_cts)} entries")
print()
print(f"Gibbs state SQFI measurement: Final circuit list contains {len(circ_list_sqfi_gibbs)} entries")
print(f"CTS SQFI measurement: Final circuit list contains {len(circ_list_sqfi_cts)} entries")
print()

full_circ_list = []
full_circ_list.extend(circ_list_calib_gibbs)
full_circ_list.extend(circ_list_calib_cts)
full_circ_list.extend(circ_list_sqfi_gibbs)
full_circ_list.extend(circ_list_sqfi_cts)

N_cal_gibbs  = len(circ_list_calib_gibbs)
N_cal_cts    = len(circ_list_calib_cts)
N_sqfi_gibbs = len(circ_list_sqfi_gibbs)
N_sqfi_cts   = len(circ_list_sqfi_cts)

indices_calib_gibbs  = list(range(0, 
                                  N_cal_gibbs))
indices_calib_cts    = list(range(N_cal_gibbs, 
                                  N_cal_gibbs+N_cal_cts))
indices_sqfi_gibbs   = list(range(N_cal_gibbs+N_cal_cts, 
                                  N_cal_gibbs+N_cal_cts+N_sqfi_gibbs))
indices_sqfi_cts     = list(range(N_cal_gibbs+N_cal_cts+N_sqfi_gibbs,
                                  N_cal_gibbs+N_cal_cts+N_sqfi_gibbs+N_sqfi_cts))

###############################################################################
# Simulation
###############################################################################
def dump_dict(d, filename):
    with open(filename, 'wb') as outf:
        pickle.dump(d, outf)
    print(f"Wrote results to {filename}")

print("Running simulation")
#job = LOCAL_backend.run(full_circ_list, shots=NSHOTS)
job = IONQ_backend.run(full_circ_list, shots=NSHOTS)
print(f"Submitted job with ID {job.job_id()}")

calib_result_gibbs = {
    'nshots': NSHOTS,
    'noise_model': NOISE_MODEL,
    'results_list_x': [job.result().results[i].data.counts for i in indices_calib_gibbs],
    'args_list': args_list_calib_gibbs
}

calib_result_cts = {
    'nshots': NSHOTS,
    'noise_model': NOISE_MODEL,
    'results_list_x': [job.result().results[i].data.counts for i in indices_calib_cts],
    'args_list': args_list_calib_cts
}

meas_results_gibbs = {
    'nshots': NSHOTS,
    'noise_model': NOISE_MODEL,
    'results_list': [job.result().results[i].data.counts for i in indices_sqfi_gibbs],
    'args_list': args_list_sqfi_gibbs
}

meas_results_cts = {
    'nshots': NSHOTS,
    'noise_model': NOISE_MODEL,
    'results_list': [job.result().results[i].data.counts for i in indices_sqfi_cts],
    'args_list': args_list_sqfi_cts
}

dump_dict(calib_result_gibbs, f"{PREFIX}_calibration_tgt{TGT_IDX}_gibbs.pkl")
dump_dict(calib_result_cts  , f"{PREFIX}_calibration_tgt{TGT_IDX}_cts.pkl"  )
dump_dict(meas_results_gibbs, f"{PREFIX}_measurement_tgt{TGT_IDX}_gibbs.pkl")
dump_dict(meas_results_cts  , f"{PREFIX}_measurement_tgt{TGT_IDX}_cts.pkl"  )








