"""ANC1_Slim architecture from yaml, random init (no pretrained).

Pruned ANC1 for the 768x576 NPU input (LeakyReLU, reg_max=1). It is
trained in two phases, which a run config cannot describe, so it has
no config: the recipe is in ai/research/anc1_slim/.
"""

from pathlib import Path

WEIGHTS = str(Path(__file__).with_name("anc1_slim_scratch.yaml"))
