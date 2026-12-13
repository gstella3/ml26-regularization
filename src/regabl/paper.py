"""Reference numbers from Kadra et al. (2021), in points of balanced accuracy.

Checked against the PDF (arXiv 2106.11189v2): Table 2 (MLP, XGB., MLP+C),
Table 11 (all columns used), Table 9 (classes). The Table 2 rows of adult and
bank-marketing are also checked against the arXiv HTML version (ar5iv).
SE_DIFFERENCE is not from the paper: it is our own binomial approximation.
"""

# Table 11: effect of one regularizer minus the plain network ("PN"), one split.
# Keys: WD, DO, SE, BN, SWA, MU, and the 13-regularizer cocktail.
TABLE11_EFFECTS = {
    "mfeat-factors": {"WD": +0.25, "DO": +0.25, "SE": 0.00,  "BN": +0.75, "SWA": -28.50, "MU": +0.25, "COCKTAIL": +0.25},
    "cnae-9":        {"WD": +4.17, "DO": +3.24, "SE": +0.46, "BN": +3.70, "SWA": -37.50, "MU": +6.94, "COCKTAIL": +8.33},
    "adult":         {"WD": +0.10, "DO": +1.63, "SE": +1.34, "BN": +1.03, "SWA": -0.51,  "MU": +1.78, "COCKTAIL": +5.55},
    "bank-marketing": {"WD": -5.74, "DO": +5.06, "SE": +5.32, "BN": -5.50, "SWA": -11.15, "MU": -3.99, "COCKTAIL": +7.91},
}

# Standard error of a difference of two networks on the paper's single test split
# (binomial approximation per class, times sqrt(2)).
SE_DIFFERENCE = {"mfeat-factors": 1.0, "cnae-9": 3.3, "adult": 0.7, "bank-marketing": 1.0}

# Table 2: balanced accuracy (%) of reference methods.
TABLE2 = {
    "mfeat-factors": {"MLP": 97.75, "XGBoost": 98.00, "MLP+cocktail": 98.00},
    "cnae-9":        {"MLP": 87.50, "XGBoost": 94.91, "MLP+cocktail": 95.83},
    "adult":         {"MLP": 76.89, "XGBoost": 79.82, "MLP+cocktail": 82.44},
    "bank-marketing": {"MLP": 78.08, "XGBoost": 72.66, "MLP+cocktail": 85.99},
}
