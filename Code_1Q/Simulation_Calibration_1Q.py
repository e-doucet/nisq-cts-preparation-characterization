import numpy as np
import pickle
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

###############################################################################
# Set up IonQ simulator backend
###############################################################################
with open("/home/emery/ionq-api-key.json", 'r') as inf:
    IONQ_API_KEY = json.load(inf)['apiKey']

NOISE_MODEL   = "forte-enterprise-1"
BACKEND_NAME  = "ionq_simulator"
IONQ_provider = IonQProvider(IONQ_API_KEY)
IONQ_backend  = IONQ_provider.get_backend(BACKEND_NAME)
if NOISE_MODEL is not None:
    IONQ_backend.set_options(noise_model=NOISE_MODEL)

###############################################################################
# Create circuit
###############################################################################
qc = QuantumCircuit(2)

θ = Parameter("θ")
χ = Parameter("χ")

qc.ry(θ, 0)
qc.cx(0, 1)
qc.rx(-χ, 1)

qc.measure_all()
print(qc.draw())

###############################################################################
# Parameters
###############################################################################
NSHOTS = 10000                      # Seems to be maximum allowed
tgt_βs = np.linspace(0, 3, 31)      # 0.0, 0.1, 0.2, ..., 3.0

def create_circuit_sweep(χ):
    θs = np.pi - np.arccos(np.tanh(tgt_βs * np.cos(χ)))

    circ_list = []
    args_list = []
    for idx, θ in enumerate(θs):
        # IonQ recommends optimization_level=1 (or =0)
        # https://docs.ionq.com/sdks/qiskit
        tc = transpile(qc.assign_parameters({'θ': θ, 'χ' : χ}), backend=IONQ_backend, optimization_level=1) 
        tc.name = f"{tgt_βs[idx]:.1f} : {θ:.3f}/{χ:.3f}"
        circ_list.append(tc)
        args_list.append({'β': tgt_βs[idx], 'θ': θ, 'χ': χ})

    return circ_list, args_list

###############################################################################
# Create the full list of circuits to submit
###############################################################################
circ_list = []
args_list = []
for χ in mm_opt_χs:
    if χ < 1e-4: # Skip any tiny values, I already have a calibration curve for χ = 0
        continue
    cl, al = create_circuit_sweep(χ)
    circ_list.extend(cl)
    args_list.extend(al)

print(f"Final circuit list contains {len(circ_list)} entries")

###############################################################################
# Simulation
###############################################################################
job_ionq = IONQ_backend.run(circ_list, shots=NSHOTS)
print(f"Submitted job with ID {job_ionq.job_id()}")

results_dict = {
    'nshots': NSHOTS,
    'noise_model': NOISE_MODEL,
    'βs': tgt_βs,
    'results_list': [job_ionq.result().results[i].data.counts for i in range(len(circ_list))],
    'args_list': args_list
}

filename = "big_calibration_raw_data.pkl"
with open(filename, 'wb') as outf:
    pickle.dump(results_dict, outf)

print("Done!")
print()
print(f"Wrote results to {filename}")
print()








