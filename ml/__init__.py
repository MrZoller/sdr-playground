"""Stage 5 capstone: a neural modulation classifier.

A PyTorch CNN that classifies modulation type from raw IQ. The training data
closes the loop with the rest of the project -- it comes from the verified
synthesizers in ``sdrkit.mod`` (and optionally the DeepSig RadioML benchmark).

torch lives in the optional ``[ml]`` extra so the lean Mac install stays torch-
free; these modules import torch lazily / inside functions, so ``import ml``
won't pull it in until you actually train.
"""
