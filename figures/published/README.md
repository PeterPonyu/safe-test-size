# Published accuracies used in `benchmarks.py`

`benchmarks.tsv`: 41 public image test sets, their official size, and the accuracy (%) of the two best networks in one published comparison each. Numbers only, no data of the test sets. Read on 29 December 2026.

| Short name | Source |
|---|---|
| Radford 2021 | A. Radford et al., Learning transferable visual models from natural language supervision, ICML 2021, arXiv 2103.00020: Table 9 (sizes), Table 10 (linear probes) |
| Dosovitskiy 2021 | A. Dosovitskiy et al., An image is worth 16x16 words, ICLR 2021, arXiv 2010.11929: Table 2 |
| Yang 2023 | J. Yang et al., MedMNIST v2, Scientific Data 10, 41, doi 10.1038/s41597-022-01721-8 (CC BY 4.0): Tables 2 to 4 |
| Deng 2019 | J. Deng et al., ArcFace, CVPR 2019, arXiv 1801.07698: Table 4; the LFW protocol has 6,000 pairs in ten folds (A. Hasnat et al., DeepVisage, arXiv 1703.08388) |
| An 2020 | S. An et al., An ensemble of simple convolutional neural network models for MNIST digit recognition, arXiv 2008.10400: Table 1, best single networks |
| Arcos-García 2018 | Á. Arcos-García et al., Neural Networks 99, 158–165, doi 10.1016/j.neunet.2018.01.005: Table 6 |

Left out, because their usual score is not a share of right answers: Pascal VOC (mean average precision), Hateful Memes (area under the curve), Kinetics-700 (mean of two accuracies), ChestMNIST (14 labels per image), Caltech-101 (mean over very uneven classes).
Aircraft and Pets are scored per class; their classes have nearly equal size, so the number of mistakes is the same up to rounding.
