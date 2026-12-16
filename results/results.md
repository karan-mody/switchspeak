### LinCE lid_hineng dev (744 sentences)

| Model | Accuracy | Weighted F1 | Macro F1 | F1 EN | F1 HI | F1 NE | F1 OTHER |
|---|---|---|---|---|---|---|---|
| baseline | 0.913 | 0.909 | 0.825 | 0.945 | 0.885 | 0.523 | 0.949 |
| perceptron | 0.971 | 0.971 | 0.945 | 0.984 | 0.961 | 0.853 | 0.982 |
| perceptron, no context features | 0.970 | 0.970 | 0.943 | 0.983 | 0.961 | 0.850 | 0.980 |
| perceptron, no word-list features | 0.970 | 0.970 | 0.944 | 0.983 | 0.959 | 0.853 | 0.982 |
| langid (pretrained, en-hi) | 0.711 | 0.625 | 0.523 | 0.801 | 0.000 | 0.341 | 0.949 |

### hand-labelled sample (30 sentences)

| Model | Accuracy | Weighted F1 | Macro F1 | F1 EN | F1 HI | F1 NE | F1 OTHER |
|---|---|---|---|---|---|---|---|
| baseline | 0.976 | 0.976 | 0.986 | 0.969 | 0.975 | 1.000 | 1.000 |
| perceptron | 0.988 | 0.988 | 0.960 | 0.990 | 0.992 | 0.857 | 1.000 |
| perceptron, no context features | 0.988 | 0.988 | 0.977 | 0.984 | 0.992 | 0.933 | 1.000 |
| perceptron, no word-list features | 0.963 | 0.963 | 0.912 | 0.963 | 0.971 | 0.714 | 1.000 |
| langid (pretrained, en-hi) | 0.522 | 0.396 | 0.639 | 0.619 | 0.080 | 0.857 | 1.000 |
