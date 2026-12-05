import sys
from importlib.metadata import version, PackageNotFoundError

print("Python", sys.executable)
for p in ["inference", "inference-cli", "inference-sdk", "roboflow", "ultralytics"]:
    try:
        print(p, version(p))
    except PackageNotFoundError:
        print(p, "não instalado")

import inference_sdk
print("inference_sdk vem de:", inference_sdk.__file__)