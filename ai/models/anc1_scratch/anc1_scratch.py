"""ANC1 architecture from yaml, random init (no pretrained weights).

Custom NPU-oriented model (LeakyReLU, all operators on the 3 NPU
cores), see ai/models/README.md.
"""

from pathlib import Path

WEIGHTS = str(Path(__file__).with_name("anc1_scratch.yaml"))
