"""Reference numbers from Kadra et al. (2021), in points of balanced accuracy.

Checked against the PDF (arXiv 2106.11189v2) on 03/12/2026: Table 2 (MLP, XGB., MLP+C),
Table 11 (all columns used), Figure 3 and Figure 6 (selection counts), Table 9 (classes).
SE_DIFFERENCE is not from the paper: it is our own binomial approximation.
"""
VERIFIED = True

# Table 11: effect of one regularizer minus the plain network ("PN"), one split.
# Keys: WD, DO, SE, BN, SWA, MU, and the 13-regularizer cocktail.
TABLE11_EFFECTS = {
    "credit-g":      {"WD": -0.11, "DO": -1.30, "SE": +0.36, "BN": -0.71, "SWA": 0.00,   "MU": +0.60, "COCKTAIL": +5.24},
    "phoneme":       {"WD": -0.77, "DO": +0.88, "SE": -0.48, "BN": -0.49, "SWA": -0.29,  "MU": -0.39, "COCKTAIL": -0.89},
    "mfeat-factors": {"WD": +0.25, "DO": +0.25, "SE": 0.00,  "BN": +0.75, "SWA": -28.50, "MU": +0.25, "COCKTAIL": +0.25},
    "cnae-9":        {"WD": +4.17, "DO": +3.24, "SE": +0.46, "BN": +3.70, "SWA": -37.50, "MU": +6.94, "COCKTAIL": +8.33},
}

# Standard error of a difference of two networks on the paper's single test split
# (binomial approximation per class, times sqrt(2); see docs/proposal.md).
SE_DIFFERENCE = {"credit-g": 5.1, "phoneme": 1.6, "mfeat-factors": 1.0, "cnae-9": 3.3}

# Table 2: balanced accuracy (%) of reference methods.
TABLE2 = {
    "credit-g":      {"MLP": 69.41, "XGBoost": 68.93, "MLP+cocktail": 74.64},
    "phoneme":       {"MLP": 87.51, "XGBoost": 87.97, "MLP+cocktail": 86.62},
    "mfeat-factors": {"MLP": 97.75, "XGBoost": 98.00, "MLP+cocktail": 98.00},
    "cnae-9":        {"MLP": 87.50, "XGBoost": 94.91, "MLP+cocktail": 95.83},
}

# How often the paper's search picks each regularizer (Figure 3, % of 40 datasets).
# SWA and MU are not in Figure 3 (only >= 30%); their 9 of 40 datasets are read from
# the bars of Figure 6, which also gives 29, 25, 23, 14 for SE, BN, WD, DO.
SELECTION_FREQUENCY = {"SE": 72.5, "BN": 62.5, "WD": 57.5, "DO": 35.0, "SWA": 22.5, "MU": 22.5}
