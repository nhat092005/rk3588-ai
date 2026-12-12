"""ANC1_Slim with the 80 COCO classes, random init (no pretrained).

Same layers as anc1_slim_scratch, nc=80. Pretrained on COCO2017 for
300 epochs on Colab (stage 1, ai/research/anc1_slim/colab/).
"""

from pathlib import Path

WEIGHTS = str(Path(__file__).with_name("anc1_slim_coco80.yaml"))
