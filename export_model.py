"""Convert your trained vehicle_doodle.joblib into model.js for the web page.
Usage: python export_model.py path/to/vehicle_doodle.joblib
"""
import base64
import json
import os
import sys

import joblib
import numpy as np

source = sys.argv[1] if len(sys.argv) > 1 else "vehicle_doodle.joblib"
model = joblib.load(source)   # only load model files you made yourself

def pack(array):
    return base64.b64encode(np.ascontiguousarray(array, dtype="<f4").tobytes()).decode()

data = {"classes": [str(c) for c in model.classes_],
        "layers": [{"inputs": w.shape[0], "outputs": w.shape[1], "w": pack(w), "b": pack(b)}
                   for w, b in zip(model.coefs_, model.intercepts_)]}
target = os.path.join(os.path.dirname(os.path.abspath(__file__)), "model.js")
with open(target, "w") as f:
    f.write("window.MODEL = " + json.dumps(data) + ";\n")
print("Wrote", target)
