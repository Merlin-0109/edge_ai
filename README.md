# Intent SLM V4

Self-contained intent-only branch. The final task checkpoints are FP32 PyTorch (`best.pt` and `last.pt`); detector assets and older-version training notebooks are excluded.

Run `train_intent_massive_pretrain.ipynb` to train the multilingual MASSIVE encoder, then train or resume task fine-tuning with `train_intent_slm_qa_v4.ipynb`. The notebook uses the included MASSIVE encoder initialization, task datasets, model code, and augmenter. See [`khaibao.md`](khaibao.md) for dataset attribution and provenance.

The included data and checkpoints are regular Git files; no Git LFS setup is required.

