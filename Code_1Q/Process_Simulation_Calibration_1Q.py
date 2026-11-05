import matplotlib.pyplot as plt
import numpy as np
import pickle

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

# Bit 0 is measurement of ancilla (compute purity from this)
# Bit 1 is measurement of system ***in the Z basis***
keys_anc = generate_keysets_for_count(2, 0b01, 0)
keys_sys = generate_keysets_for_count(2, 0b10, 1)

###############################################################################
# Process the data
###############################################################################
seen_βs = set()
seen_χs = set()
calibration_result = dict()

with open("./big_calibration_raw_data.pkl", 'rb') as inf:
    datafile = pickle.load(inf)

for result, args in zip(datafile['results_list'], datafile['args_list']):
    θ     = args['θ']
    χ     = args['χ']
    tgt_β = args['β']

    P0s = sum([result.get(k, 0) for k in keys_sys[0]]) / datafile['nshots']
    P1s = sum([result.get(k, 0) for k in keys_sys[1]]) / datafile['nshots']
    est_β = np.atanh(abs(P1s - P0s)/np.cos(χ))/np.cos(χ)

    calibration_result[f"{tgt_β:.1f}/{χ:.3f}"] = est_β
    seen_βs.add(tgt_β)
    seen_χs.add(χ)

with open("./calibration_gibbs_forte-enterprise-1.pkl", 'rb') as inf:
    datafile = pickle.load(inf)

seen_χs.add(datafile['χ'])
for β, est_β in zip(datafile['tgt_βs'], datafile['est_βs']):
    calibration_result[f"{abs(β):.1f}/0.000"] = est_β # Annoying very tiny negative part for some reason

seen_βs = sorted(list(seen_βs))
seen_χs = sorted(list(seen_χs))

output_dict = {
    'tgt_βs': seen_βs,
    'χs': seen_χs
}
for χ in seen_χs:
    est_βs = [calibration_result[f"{β:.1f}/{χ:.3f}"] for β in seen_βs]
    output_dict[f"{χ:.3f}"] = est_βs

with open("./big_calibration_processed.pkl", 'wb') as outf:
    pickle.dump(output_dict, outf)
