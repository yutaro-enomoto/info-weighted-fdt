# Numerical checks for "Information-weighted dissipation and the thermal noise of precision measurements"
 
Scripts that reproduce the numerical checks in the Supplemental Material and Fig. 2 of
 
> Y. Enomoto, *Information-weighted dissipation and the thermal noise of precision measurements* (submitted).
 
Each script is short, self-contained, and prints the numbers quoted in the Supplemental Material (SM).
 
## Requirements
 
Python ≥ 3.9 with NumPy, SciPy, and Matplotlib (see `requirements.txt`). Tested with Python 3.13, NumPy 2.5, SciPy 1.18, Matplotlib 3.11.
 
```bash
pip install -r requirements.txt
```
 
## Usage
 
Run everything and write the outputs to `output/`:
 
```bash
python run_all.py
```
 
or run one script from the `scripts/` directory, e.g.
 
```bash
cd scripts
python s1_parallel_temperature.py
```
 
The total run time is about 20 s on a laptop. The outputs of the version used for the paper are in `expected_output/`. Deterministic values agree to the printed digits. Monte Carlo values use fixed random seeds and should agree as well; on a different platform they may differ within the quoted statistical errors.
 
## Contents
 
| Script | Paper | What it checks |
|---|---|---|
| `s1_parallel_temperature.py` | SM S1, Eqs. (3)–(4) | Optimal offline residual of the electrostatic transducer equals 4k<sub>B</sub>γT<sub>eff</sub> with 1/T<sub>eff</sub> = 1/T<sub>ch</sub> + 1/T<sub>n</sub> (ratio 1.000000) |
| `s1_coil_magnet.py` | SM S1 | Coil–magnet damper: closed form for the conditional noise with the back electromotive force removed, against a direct Schur-complement calculation |
| `s2_conditioned_ft.py` | SM S2, Eq. (5) | Conditioned fluctuation theorem: exact path-probability ratios for the dual process, the Bayes decomposition Δi = β(W<sub>ι</sub> − W), and Monte Carlo checks of ⟨e<sup>−βW<sub>ι</sub></sup>⟩ = 1, ⟨W<sub>ι</sub>⟩ = βVar(W<sub>ι</sub>)/2, and S<sub>x\|Y</sub> = S<sub>x</sub><sup>FDT</sup>e<sup>−ι</sup> |
| `s3_offline_bound.py` | SM S3, Eq. (6) | Information bound with quantized (non-Gaussian) sensors |
| `s4_realtime_bound.py` | SM S4, Eq. (7) | Offline (mutual information) vs real-time (directed information) limits when part of the information arrives late; causal MMSE estimate vs a coloring filter of the record that attains the directed-information bound |
| `s5_cold_resistor_di.py` | SM S5, Eq. (10) | Artificial cold resistor: noise temperature (Monte Carlo and closed form) vs the directed-information floor |
| `s6_offline_damping.py` | SM S6, Eq. (9) | Simple reconstruction vs optimal estimate vs passive damping for the electrostatic transducer |
| `s7_optical_loss.py` | SM S7 | Optical loss with a detected loss port: exact signal-referred noise and its first-order approximation for a tuned configuration |
| `fig2_tradeoff.py` | Fig. 2 | Damping-channel noise vs damping for the passive resistor, the cold resistor, and offline reconstruction |
| `transducer.py` | SM S6 | Electrostatic transducer model shared by `s1` and `s6` |
 
Amplifier noise values (S<sub>v</sub> = 5×10<sup>−19</sup> V²/Hz, S<sub>i</sub> = 1.3×10<sup>−29</sup> A²/Hz) follow K. Oide, Y. Ogawa, and H. Hirakawa, Jpn. J. Appl. Phys. **17**, 429 (1978), where they are quoted above 200 Hz. They are used as illustrative frequency-independent values for numerical verification, rather than as a model of the measured low-frequency noise of that amplifier.
 
## Citation
 
If you use these scripts, please cite the paper and the archived version of this repository (DOI: [10.5281/zenodo.25314915](https://doi.org/10.5281/zenodo.25314915)). Citation metadata are in `CITATION.cff`.
 
## License
 
MIT License (see `LICENSE`).
 
