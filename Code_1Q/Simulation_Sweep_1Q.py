import numpy as np
import pickle
import pprint
from numpy import pi, cos, tanh, arccos

from qiskit import QuantumCircuit, transpile
from qiskit.circuit import Parameter
from qiskit.quantum_info import SparsePauliOp, partial_trace

import json
from qiskit_ionq import IonQProvider, ErrorMitigation

###############################################################################
# Optimization data from Mathematica
#
# Analytically, the crossover temperature where we start to see some advantage
# for the CTS with some χ comes when βtanh(β)=1 --> β = 1.1996...
#
# For the simulated experiment, we will go from β=1.2 to β=2.4 in steps of 0.1
# This is to see which choice looks to give the clearest result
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
# Set up IonQ simulator backend
###############################################################################
with open("/home/emery/ionq-api-key.json", 'r') as inf:
    IONQ_API_KEY = json.load(inf)['apiKey']

NOISE_MODEL   = 'forte-enterprise-1'
BACKEND_NAME  = "ionq_simulator"
IONQ_provider = IonQProvider(IONQ_API_KEY)
IONQ_backend  = IONQ_provider.get_backend(BACKEND_NAME)
if NOISE_MODEL is not None:
    IONQ_backend.set_options(noise_model=NOISE_MODEL)

###############################################################################
# Create circuit
###############################################################################
qc = QuantumCircuit(4)

Pθa = Parameter("θa")
Pθb = Parameter("θb")
Pχ  = Parameter("χ")

# Prepare reference state
qc.ry(Pθa, 0)
qc.cx(0, 1)
qc.rx(-Pχ, 1)
# Prepare comparison state
qc.ry(Pθb, 2)
qc.cx(2, 3)
qc.rx(-Pχ, 3)
# Bell basis measurement of output to compute overlap via classial post-processing
qc.cx(1, 3)
qc.h(1)

qc.measure_all()
print(qc.draw())

###############################################################################
# Simulation
###############################################################################
NSHOTS = 10000                      # Max number of shots allowed
tgt_βs = np.linspace(0, 3, 31)      # 0.0, 0.1, 0.2, ..., 3.0

for β, χ in zip(mm_opt_βs[START_IDX:STOP_IDX+1], mm_opt_χs[START_IDX:STOP_IDX+1]):
    θth = np.pi - np.arccos(np.tanh(β * np.cos(0)))
    θct = np.pi - np.arccos(np.tanh(β * np.cos(χ)))

    tgt_θs_th = np.pi - np.arccos(np.tanh(tgt_βs * np.cos(0)))
    tgt_θs_ct = np.pi - np.arccos(np.tanh(tgt_βs * np.cos(χ)))


    circ_list = []
    for θp_th, θp_ct in zip(tgt_θs_th, tgt_θs_ct):
        # IonQ recommends optimization_level=1 (or =0)
        # https://docs.ionq.com/sdks/qiskit
        tcth = transpile(qc.assign_parameters({ 'θa': θth, 'θb': θp_th, 'χ' : 0 }), backend=IONQ_backend, optimization_level=1)
        tcct = transpile(qc.assign_parameters({ 'θa': θct, 'θb': θp_ct, 'χ' : χ }), backend=IONQ_backend, optimization_level=1)
        tcth.name = f"GIBBS {θth:.3f}/{θp_th:.3f}/0.000"
        tcct.name = f" CTS  {θct:.3f}/{θp_ct:.3f}/{χ:.3f}"
        circ_list.append(tcth)
        circ_list.append(tcct)


    job_ionq = IONQ_backend.run(circ_list, shots=NSHOTS)
    print(f"Submitted job with ID {job_ionq.job_id()}")

    results_dict = {
        'nshots': NSHOTS,
        'noise_model': NOISE_MODEL,
        'β': β,
        'χ': χ,
        'tgt_βs': tgt_βs,
        'results_list': [
            job_ionq.result().results[i].data.counts
            for i in range(len(circ_list))
        ]
    }

    filename = f"run_big_chi{χ:.3f}_beta{β:.1f}_NOSWAP_{BACKEND_NAME}_{NOISE_MODEL}_{NSHOTS}.pkl"
    with open(filename, 'wb') as outf:
        pickle.dump(results_dict, outf)

    print("Done!")
    print()
    print(f"Wrote results to {filename}")
    print()








