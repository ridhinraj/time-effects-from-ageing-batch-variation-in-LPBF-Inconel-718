"""[EXP] hardness data for Work 2 (HV1, 3 indents, 1 coupon each) and coupon metadata.
Sources: LPBF_Hardness.xlsx (raw indents), HEAT TREATMENT_LPBF.docx Tables 6-7,
user messages of 21 Dec 2026 (furnace grouping), grain size from original 20X micrographs."""
import numpy as np

# id, solution run, ageing batch, chain index (0=720/4,1=720/8,2..5=+620/1,2,4,8), HV mean, SE (SD/sqrt3), d (um, 20X MLI)
AGED = [
    ('L1', 'S1', 'A', 0, 410.13, 3.21, 34.8),
    ('L2', 'S1', 'A', 1, 429.03, 2.74, 36.2),
    ('L3', 'S1', 'A', 2, 449.60, 6.69, 32.9),
    ('L4', 'S1', 'A', 3, 459.10, 10.85, 34.2),
    ('L5', 'S1', 'A', 4, 444.77, 5.49, 45.7),
    ('L6', 'S1', 'A', 5, 457.87, 7.10, 39.9),
    ('L11', 'S3', 'B', 0, 350.73, 13.14, 49.4),
    ('L12', 'S3', 'B', 1, 359.40, 14.58, 40.0),
    ('L13', 'S3', 'B', 2, 330.43, 3.26, 41.1),
    ('L14', 'S3', 'B', 3, 359.33, 5.29, 42.8),
    ('L15', 'S3', 'B', 4, 413.40, 6.48, 21.2),
    ('L7', 'S2', 'A', 5, 447.27, 3.21, 16.2),
]
# solution-annealed reference coupons: HV, SE, d
BASE = {'S1': (198.87, 4.20, 46.3), 'S3': (183.37, 3.89, 43.8)}
# S2 (L7's own 3 h solution run) has no SA coupon: base taken as S3's SA1 value with an
# offset parameter (prior N(0, 10 HV)) [ASSUMPTION]
