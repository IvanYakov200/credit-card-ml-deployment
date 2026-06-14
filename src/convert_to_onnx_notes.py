"""Optional ONNX conversion sketch.

This file is intentionally a note, not a required runnable script.
For sklearn models you can use skl2onnx:

pip install skl2onnx onnxruntime

from skl2onnx import convert_sklearn
from skl2onnx.common.data_types import FloatTensorType
import joblib

model = joblib.load("models/model_v1.joblib")
initial_type = [("float_input", FloatTensorType([None, 23]))]
onnx_model = convert_sklearn(model, initial_types=initial_type)
open("models/model_v1.onnx", "wb").write(onnx_model.SerializeToString())

Why ONNX:
- unified model format;
- faster inference in some runtimes;
- easier deployment outside Python.
"""
