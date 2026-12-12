"""ANC1_Slim, 6 PPE classes, from the 300-epoch COCO2017 weights.

The yaml is the one of anc1_slim_scratch. PRETRAINED is the best.pt
of the stage 1 run (local only, runs are gitignored). Ultralytics
copies the layers with the same shape and maps the class head by
class name, so the COCO person row starts the PPE Person row.
Trained in two phases on Colab, so there is no config: the recipe is
in ai/research/anc1_slim/colab/.
"""

from ai.models.anc1_slim_scratch.anc1_slim_scratch import WEIGHTS
from ai.paths import RUNS_DIR

__all__ = ["PRETRAINED", "WEIGHTS"]

PRETRAINED = str(
    RUNS_DIR / "coco2017_anc1_slim_coco80_300ep_s0" / "weights" / "best.pt"
)
