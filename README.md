# Data and code: solution-time effects vs ageing-batch variation in LPBF Inconel 718

Archive for the article "Can hardness distinguish solution-time effects from ageing-batch variation in laser powder bed fused Inconel 718? A Bayesian precipitation-model study" (Jaison K A, Ridhin Raj V R, T Suresh Kumar; Department of Materials Science and Engineering, National Institute of Technology Calicut).

Zenodo DOI: [to be added]. Licence: [to be chosen by the authors before release, for example CC BY 4.0 for data and MIT for code].

## Contents

| Folder | What it holds |
| --- | --- |
| `data/experimental/` | Measured data [EXP]: raw HV1 indents, the 14 coupons used in the model with solution run, ageing batch, state, hardness and grain size, and grain-size results per field and per coupon |
| `data/literature/` | Literature values used in the likelihood [LIT]: gamma'' sizes from Ghaemifar and Mirzadeh (2023, doi:10.1016/j.jmrt.2023.10.267, Table 1) and values from Drexler et al. (2018, doi:10.1016/j.msea.2018.03.013) |
| `code/` | KWN model, surrogate training, inference, verification and figure scripts |
| `runs/` | Trained surrogates, training sets and nested-sampling outputs [SIM]/[ML] |
| `results/` | Tables 2-4 of the article as CSV, design analysis, prior mass, ramp test, out-of-laboratory check |
| `figures/` | Figures 1-5 as PNG |

### data/experimental
- `hardness_raw_indents.csv`: three HV1 indents per coupon (1 kgf, 10 s dwell), mean, SD, SE. Rows `AsBuilt` and `SHT_1060C1h_FC_DA` are not used in the article.
- `coupons_used_in_model.csv`: the 12 aged and 2 solution-treated coupons as used in `code/data.py`. Solution runs: S1 = 1200 C/1 h; S2 = 1200 C/3 h (L7 only); S3 = 1200 C/3 h. Ageing batch A = S1 + L7, batch B = S3.
- `grain_size_fields.csv`, `grain_size_coupon_summary.csv`: mean linear intercept per optical field and per coupon, from the automated script `code/gs_originals.py` (method in Section 2.3 of the article). The files also list image sets that are not used in the article (for example R1-R6, which have no hardness data). The original micrographs are not in this repository because of their size (about 0.75 GB); [to be added to the Zenodo record by the authors if required].

### runs (main files)
- `ens_chain5.pkl`, `ens_iso3.pkl`: final chain and isothermal surrogates (scikit-learn MLP ensembles; load with `code/surrogate.py` on the path).
- `train_chain5.npz`, `train_iso3.npz`: their training sets (KWN inputs `X`, outputs `Y`, prior box `box`).
- `g1_<model>.npz`, `g2_<model>.npz`: main nested-sampling runs (800 live points, seeds 1 and 2): equal-weight posterior samples, parameter names, log Z and its error. Models: `Mnull`, `M0`, `M1`, `M2`, `M4`.
- `h_<model>.npz`: held-out fits without L5, L6, L15 and L7.
- `r6_<variant>_<model>.npz/.out`: sensitivity runs (Table 3); `r6_M0M2_s1/s2`: combined M0+M2 model.
- `rv_<truth>_<kind><rep>_<fit>.npz/.out`: recovery study (72 fits; Fig. 4b); `recovery2_summary.json`: one row per synthetic set.

## Reproducing the analysis

Run every script from inside `code/` (paths are relative: `../runs/`, `../results/`, `../figures/`).

1. `pip install -r requirements.txt`
2. Training data and surrogates: `gen_training.py`, `gen_al.py` (active learning) and `merge_train.py`.
3. Main fits: `python infer5.py <model> ../runs/ens_chain5.pkl ../runs/ens_iso3.pkl ../runs/g1_<model>.npz 800 1 hv` (last argument `hv` uses the hardness data; `lit` fits the literature data only)
4. Sensitivity fits: `infer6.py` with environment variables `RMIN` (m), `DTB` (K), `QLO` (kJ/mol), `DROP` (coupon ids) and `SURVAR` (HV^2); see `jobs_sensitivity.txt` and `run_sensitivity.sh`.
5. Recovery: `run_recovery.sh` over `jobs_recovery.txt` (calls `recover2.py`), then `analyse_recovery.py`.
6. Held-out, design, out-of-laboratory, prior mass and ramp checks: `holdout.py`, `design.py`, `outoflab.py`, `prior_mass.py`, `ramp_test.py`.
7. Figures: `fig3_surrogate.py`, `fig4_verification.py`.

Nested sampling is stochastic: repeat runs differ by about 0.1-0.6 in log Z (see the article). The scripts were run with Python 3.13 on a 4-core CPU with `OMP_NUM_THREADS=1`.

Data labels: [EXP] measured in this study; [LIT] taken from cited work; [SIM] KWN model output; [ML] surrogate and Bayesian-inference output. No simulated or inferred value is experimentally validated.
