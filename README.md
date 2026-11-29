# SmartGrid-Cyberattack-EMT-Generator

EMT dataset generator for cyberattack identification in a converter-dominated smart grid.

This repository contains the code used to generate the dataset of the paper

> B. Taheri and J. Nazarzadeh, "PI-RCAN: A Physics-Informed Deep Learning Framework for Cyberattack Identification in Converter-Dominated Power Systems", submitted to *IET Renewable Power Generation*.

Only the dataset generator is provided. The detection and localization models are not included.

## Contents

| File | Description |
|------|-------------|
| `Main.py` | Builds the network, creates the scenario plan and runs the EMT simulations in parallel. |
| `emt_model.py` | Electromagnetic transient (EMT) model of the network, the converters, their controllers and the attacked communication channels. |
| `requirements.txt` | Required Python packages. |

## Requirements

Python 3.10 or newer is required. The following packages are used:

- `numpy`
- `pandas`
- `pandapower` (base power flow)
- `scipy` (installed with `pandapower`)

The packages are installed with

```
pip install -r requirements.txt
```

## Generating the dataset

The dataset is generated with

```
python Main.py
```

By default, 50 scenarios are simulated for each of the 10 classes, so 500 EMT runs are performed. This is the dataset used in the paper. Another number of scenarios per class can be given as an argument, for example `python Main.py 150`. Since the operating conditions are sampled by stratified sampling, a different number of scenarios produces a different set of scenarios.

The simulations are distributed over all CPU cores except one. The run time depends on the processor. If the run is interrupted, it is continued by running the same command again: completed files are checked and are not simulated again.

All random numbers are drawn from fixed seeds, so the same dataset is obtained on every run.

## Output

The files are written to the `Dataset` folder next to `Main.py`:

```
Dataset/
    NORMAL/scenario_001.csv ... scenario_050.csv
    FDI/
    BIAS/
    SCALING/
    RAMP/
    RANDOM/
    REPLAY/
    DELAY/
    DOS/
    DDOS/
    dataset_manifest.csv
```

Each CSV file contains one EMT run of 0.4 s sampled at 20 kHz (8000 rows) and 388 columns:

- 360 signal columns: the true and received (`_meas`) values of the bus voltages, line currents, load currents and converter quantities, and the local reference copies (`_refsig`) of the converter channels;
- 28 information columns: time, scenario identifier, class label, attacked channel, attack and event flags, attack severity and the operating conditions of the run.

The `attack_active` column is equal to 1 only inside the attack interval, so samples before and after the attack are labelled as normal. The file `dataset_manifest.csv` lists the parameters of every scenario.

## Simulation model

- 230-kV, 50-Hz meshed network with six buses (GRID, NORTH, EAST, CENTRAL, SOUTH and WEST) and eight overhead lines of 45–70 km, modelled as π-sections.
- External grid represented by a Thévenin equivalent of 0.45 Ω and 25 mH with a parallel 150-Ω damping resistor.
- Constant-impedance loads of 185 MW and 47 Mvar in total.
- Two grid-following PV converters (GFL1 80 MVA, GFL2 65 MVA) with an SRF-PLL, a DC-link voltage loop and a dq current loop.
- Two grid-forming battery converters (GFM1 100 MVA, GFM2 75 MVA) with a virtual synchronous machine, Q–V droop and a virtual impedance.
- Switched two-level VSCs with a 2.5-kHz triangular carrier, a damped LCL filter and 13.8/230-kV transformers.
- EMT time step of 10 µs and controller rate of 10 kHz. Each run starts from a Newton–Raphson power flow and settles for 0.2 s before recording.

## Communication channels and attacks

Thirty networked channels are modelled: six bus PMU voltages, eight line relay currents and four channels of each converter. At each sample, the received signal and the local copy taken before transmission are recorded.

Nine attacks are applied by a man-in-the-middle over the attack interval with a severity σ in [0.18, 1]:

| Class | Received signal |
|-------|-----------------|
| FDI | sinusoidal false data, amplitude 0.10 + 0.25σ, frequency 6–20 Hz |
| BIAS | constant offset ±(0.05 + 0.20σ) |
| SCALING | gain 1 ± (0.08 + 0.40σ) |
| RAMP | linearly growing offset up to ±(0.08 + 0.40σ) |
| RANDOM | additive Gaussian noise with standard deviation 0.05 + 0.25σ |
| REPLAY | looped pre-attack segment of 24–56 ms, taken 5–30 ms before the attack |
| DELAY | constant delay of 2–12 ms |
| DOS | hold of the last packet received before the attack |
| DDOS | three to ten channels; packet loss with probability 0.2 + 0.65σ and latency of 1–6 ms |

The amplitudes are relative to the channel magnitude at the attack onset. SCALING and DELAY are applied only to the 22 AC channels. In addition, every run includes one of five physical conditions (no event, load step, grid voltage sag, grid frequency step or solar ramp), and 14 operating parameters are varied by stratified sampling. Gaussian sensor noise of 0.02–0.3% is added to every received signal.

## Citation

When the dataset or the code is used, citation of the paper above is requested.

## Contact

Questions about the code can be sent to Behrooz Taheri: behrooztaheri1372@gmail.com
