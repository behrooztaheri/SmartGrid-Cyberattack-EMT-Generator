from __future__ import annotations

import csv
import math
import os
import re
import sys
import time
import traceback
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import pandapower as pp

import emt_model

RANDOM_SEED = 42
OUTPUT_FOLDER = "Dataset"
SCENARIOS_PER_CLASS = 50
N_WORKERS = max(1, (os.cpu_count() or 2) - 1)

WARMUP_S = 0.20
T_SIM = 0.40
EMT_FS = 100000
CONTROL_FS = 10000
SAVE_FS = 20000
PWM_FS = 2500
DATASET_VERSION = emt_model.DATASET_VERSION

ATTACK_TYPES = ["FDI", "BIAS", "SCALING", "RAMP", "RANDOM", "REPLAY", "DELAY", "DOS", "DDOS"]
CLASS_SEQUENCE = ["NORMAL"] + ATTACK_TYPES
CONVERTER_LOCATIONS = [
    "GFL1_PLL_V", "GFL1_GRID_I", "GFL1_VDC", "GFL1_PQ_REF",
    "GFL2_PLL_V", "GFL2_GRID_I", "GFL2_VDC", "GFL2_PQ_REF",
    "GFM1_PQ_MEAS", "GFM1_VOLTAGE", "GFM1_CURRENT", "GFM1_VREF",
    "GFM2_PQ_MEAS", "GFM2_VOLTAGE", "GFM2_CURRENT", "GFM2_VREF",
]
BUS_LOCATIONS = [
    "BUS_GRID_PMU_V", "BUS_NORTH_PMU_V", "BUS_EAST_PMU_V",
    "BUS_CENTRAL_PMU_V", "BUS_SOUTH_PMU_V", "BUS_WEST_PMU_V",
]
LINE_LOCATIONS = [
    "LINE_GRID_NORTH_RELAY_I", "LINE_NORTH_EAST_RELAY_I",
    "LINE_EAST_CENTRAL_RELAY_I", "LINE_CENTRAL_SOUTH_RELAY_I",
    "LINE_SOUTH_WEST_RELAY_I", "LINE_WEST_GRID_RELAY_I",
    "LINE_NORTH_CENTRAL_RELAY_I", "LINE_WEST_CENTRAL_RELAY_I",
]
ATTACK_LOCATIONS = CONVERTER_LOCATIONS + BUS_LOCATIONS + LINE_LOCATIONS
AC_LOCATIONS = [loc for loc in ATTACK_LOCATIONS
                if not any(loc.endswith(sfx) for sfx in ("_VDC", "_PQ_REF", "_PQ_MEAS", "_VREF"))]
ADMISSIBLE_LOCATIONS = {"SCALING": AC_LOCATIONS, "DELAY": AC_LOCATIONS}
PHYSICAL_EVENTS = ["NONE", "LOAD_STEP", "GRID_SAG", "GRID_FREQ_STEP", "SOLAR_RAMP"]

MANIFEST_KEYS = [
    "scenario_id", "case_index", "attack_type", "attack_location", "physical_event",
    "grid_voltage_scale", "grid_frequency_offset_hz", "load_base_scale",
    "gfl1_power_scale", "gfl2_power_scale", "gfm1_power_scale", "gfm2_power_scale",
    "line_r_scale", "line_l_scale", "controller_gain_scale", "dc_ref_scale",
    "measurement_noise_pu", "initial_phase_deg", "event_severity",
    "attack_severity", "attack_start_s", "attack_end_s", "event_start_s", "event_end_s",
    "replay_record_ms", "replay_offset_ms", "network_delay_ms", "ddos_latency_ms",
    "ddos_packet_loss", "fdi_freq_hz", "scaling_sign", "bias_sign",
]


def build_network() -> dict:
    net = pp.create_empty_network(sn_mva=100.0, f_hz=50.0)
    buses = {name: pp.create_bus(net, vn_kv=230.0, name=name)
             for name in ["GRID", "NORTH", "EAST", "CENTRAL", "SOUTH", "WEST"]}
    pp.create_ext_grid(net, buses["GRID"], vm_pu=1.01, va_degree=0.0, name="GRID_SOURCE")

    line_specs = [
        ("GRID_NORTH", "GRID", "NORTH", 55.0, 0.032, 0.31, 10.5),
        ("NORTH_EAST", "NORTH", "EAST", 70.0, 0.030, 0.30, 10.0),
        ("EAST_CENTRAL", "EAST", "CENTRAL", 50.0, 0.034, 0.32, 10.8),
        ("CENTRAL_SOUTH", "CENTRAL", "SOUTH", 65.0, 0.031, 0.30, 10.2),
        ("SOUTH_WEST", "SOUTH", "WEST", 60.0, 0.033, 0.31, 10.4),
        ("WEST_GRID", "WEST", "GRID", 52.0, 0.032, 0.30, 10.3),
        ("NORTH_CENTRAL", "NORTH", "CENTRAL", 45.0, 0.029, 0.29, 10.0),
        ("WEST_CENTRAL", "WEST", "CENTRAL", 48.0, 0.031, 0.30, 10.1),
    ]
    line_indices = {}
    for name, fb, tb, length, r, x, c in line_specs:
        line_indices[name] = pp.create_line_from_parameters(
            net, buses[fb], buses[tb], length_km=length,
            r_ohm_per_km=r, x_ohm_per_km=x, c_nf_per_km=c,
            max_i_ka=1.2, name=name,
        )

    load_specs = [
        ("LOAD_EAST", "EAST", 48.0, 12.0),
        ("LOAD_CENTRAL", "CENTRAL", 62.0, 16.0),
        ("LOAD_SOUTH", "SOUTH", 40.0, 10.0),
        ("LOAD_WEST", "WEST", 35.0, 9.0),
    ]
    for name, bus, p, q in load_specs:
        pp.create_load(net, buses[bus], p_mw=p, q_mvar=q, name=name)

    pp.create_sgen(net, buses["EAST"], p_mw=60.0, q_mvar=0.0, name="GFL1")
    pp.create_sgen(net, buses["SOUTH"], p_mw=45.0, q_mvar=0.0, name="GFL2")
    pp.create_gen(net, buses["CENTRAL"], p_mw=40.0, vm_pu=1.01, name="GFM1")
    pp.create_gen(net, buses["NORTH"], p_mw=30.0, vm_pu=1.01, name="GFM2")

    pp.runpp(net, calculate_voltage_angles=True, init="auto", enforce_q_lims=False,
             tolerance_mva=1e-8, max_iteration=50)
    if not net.converged:
        raise RuntimeError("Base power flow did not converge")

    bus_payload = []
    for name, idx in buses.items():
        r = net.res_bus.loc[idx]
        bus_payload.append({"name": name, "vm_pu": float(r.vm_pu), "va_deg": float(r.va_degree)})

    line_payload = []
    for name, fb, tb, length, rpkm, xpkm, cpkm in line_specs:
        idx = line_indices[name]
        rr = net.res_line.loc[idx]
        p = float(rr.p_from_mw) * 1e6
        q = float(rr.q_from_mvar) * 1e6
        va = math.radians(float(net.res_bus.loc[buses[fb], "va_degree"]))
        phi = math.atan2(q, p) if abs(p) + abs(q) > 1e-9 else 0.0
        line_payload.append({
            "name": name, "from": fb, "to": tb,
            "r_ohm": rpkm * length, "l_h": xpkm * length / (2 * math.pi * 50.0),
            "c_f": cpkm * 1e-9 * length,
            "i_rms_init": float(rr.i_from_ka) * 1000.0, "i_angle_rad": va - phi,
        })

    load_payload = []
    for name, bus, p, q in load_specs:
        vll = 230e3
        p_w, q_var = p * 1e6, q * 1e6
        den = max(p_w * p_w + q_var * q_var, 1.0)
        va = math.radians(float(net.res_bus.loc[buses[bus], "va_degree"]))
        load_payload.append({
            "name": name, "bus": bus, "p_w": p_w, "q_var": q_var,
            "r_ohm": vll * vll * p_w / den,
            "l_h": vll * vll * q_var / den / (2 * math.pi * 50.0),
            "i_rms_init": math.sqrt(p_w * p_w + q_var * q_var) / (math.sqrt(3) * vll),
            "i_angle_rad": va - math.atan2(q_var, p_w),
        })

    conv_payload = []
    for name, kind, bus, s_mva, p_mw in [("GFL1", "GFL", "EAST", 80.0, 60.0),
                                         ("GFL2", "GFL", "SOUTH", 65.0, 45.0),
                                         ("GFM1", "GFM", "CENTRAL", 100.0, 40.0),
                                         ("GFM2", "GFM", "NORTH", 75.0, 30.0)]:
        conv_payload.append({
            "name": name, "kind": kind, "bus": bus, "s_rated_va": s_mva * 1e6,
            "p_set_w": p_mw * 1e6, "q_set_var": 0.0,
            "v_lv_ll_rms": 13.8e3, "v_dc_ref": 25.0e3,
            "transformer_ratio": 230.0 / 13.8,
            "l1_h": 0.00055, "r1_ohm": 0.018,
            "cf_f": 20e-6, "rd_ohm": 1.5,
            "l2_h": 0.00035, "r2_ohm": 0.012,
            "ltr_h": 0.00085, "rtr_ohm": 0.015,
            "cdc_f": 0.02,
        })

    return {
        "base": {"f_hz": 50.0, "v_ll_rms": 230e3, "s_base_va": 100e6},
        "buses": bus_payload,
        "lines": line_payload,
        "loads": load_payload,
        "converters": conv_payload,
    }


def stratified(rng: np.random.Generator, n: int, lo: float, hi: float) -> np.ndarray:
    u = (np.arange(n, dtype=float) + rng.random(n)) / max(n, 1)
    rng.shuffle(u)
    return lo + (hi - lo) * u


def balanced(items: list[str], n: int, rng: np.random.Generator) -> list[str]:
    reps = (n + len(items) - 1) // len(items)
    out = (items * reps)[:n]
    rng.shuffle(out)
    return out


def ddos_groups(rng: np.random.Generator, severities: np.ndarray) -> list[list[str]]:
    groups = []
    for sev in severities:
        if sev < 0.45:
            k = int(rng.integers(3, 5))
        elif sev < 0.75:
            k = int(rng.integers(5, 8))
        else:
            k = int(rng.integers(8, 11))
        group = rng.choice(np.asarray(ATTACK_LOCATIONS, dtype=object), size=k, replace=False).tolist()
        groups.append([str(x) for x in group])
    return groups


def operating_conditions(n: int, seed: int) -> list[dict]:
    rng = np.random.default_rng(seed)
    fields = {
        "grid_voltage_scale": stratified(rng, n, 0.970, 1.030),
        "grid_frequency_offset_hz": stratified(rng, n, -0.15, 0.15),
        "load_base_scale": stratified(rng, n, 0.72, 1.28),
        "gfl1_power_scale": stratified(rng, n, 0.62, 1.05),
        "gfl2_power_scale": stratified(rng, n, 0.62, 1.05),
        "gfm1_power_scale": stratified(rng, n, 0.76, 1.14),
        "gfm2_power_scale": stratified(rng, n, 0.76, 1.14),
        "line_r_scale": stratified(rng, n, 0.95, 1.05),
        "line_l_scale": stratified(rng, n, 0.95, 1.05),
        "controller_gain_scale": stratified(rng, n, 0.90, 1.10),
        "dc_ref_scale": stratified(rng, n, 0.985, 1.015),
        "measurement_noise_pu": stratified(rng, n, 0.0002, 0.0030),
        "initial_phase_deg": stratified(rng, n, -15.0, 15.0),
        "event_severity": stratified(rng, n, 0.10, 1.00),
    }
    return [{k: float(v[i]) for k, v in fields.items()} for i in range(n)]


def make_scenarios(network: dict, n: int = SCENARIOS_PER_CLASS) -> list[dict]:
    scenarios: list[dict] = []
    sid = 0
    for class_index, attack in enumerate(CLASS_SEQUENCE):
        rng = np.random.default_rng(RANDOM_SEED + 10007 * (class_index + 1))
        conds = operating_conditions(n, RANDOM_SEED + 20011 * (class_index + 1))
        events = balanced(PHYSICAL_EVENTS, n, rng)
        admissible = ADMISSIBLE_LOCATIONS.get(attack, ATTACK_LOCATIONS)
        targets = balanced(admissible, n, rng) if attack not in {"NORMAL", "DDOS"} else ["NONE"] * n
        severity = stratified(rng, n, 0.18, 1.00) if attack != "NORMAL" else np.zeros(n)
        groups = ddos_groups(rng, severity) if attack == "DDOS" else [[] for _ in range(n)]

        attack_start = stratified(rng, n, 0.095, 0.145)
        attack_duration = stratified(rng, n, 0.105, 0.160)
        event_start = stratified(rng, n, 0.040, 0.205)
        event_duration = stratified(rng, n, 0.070, 0.145)
        replay_record_ms = stratified(rng, n, 24.0, 56.0)
        for i in range(n):
            if abs(replay_record_ms[i] - 40.0) < 4.0:
                replay_record_ms[i] += 8.0 if replay_record_ms[i] >= 40.0 else -8.0
        replay_offset_ms = stratified(rng, n, 5.0, 30.0)
        network_delay_ms = stratified(rng, n, 2.0, 12.0)
        ddos_latency_ms = stratified(rng, n, 1.0, 6.0)
        fdi_freq_hz = stratified(rng, n, 6.0, 20.0)
        fdi_phase_rad = stratified(rng, n, 0.0, 2.0 * np.pi)
        scaling_sign = np.where(rng.random(n) < 0.5, -1.0, 1.0)
        bias_sign = np.where(rng.random(n) < 0.5, -1.0, 1.0)

        for j in range(n):
            sid += 1
            start = float(attack_start[j])
            ev_start = float(event_start[j])
            target_list = groups[j] if attack == "DDOS" else ([] if attack == "NORMAL" else [targets[j]])
            primary = "MULTIPLE" if attack == "DDOS" else ("NONE" if attack == "NORMAL" else targets[j])
            scenarios.append({
                "scenario_id": sid,
                "case_index": j + 1,
                "class_index": class_index,
                "attack_type": attack,
                "attack_location": primary,
                "attack_locations": target_list,
                "attack_severity": float(severity[j]),
                "attack_start_s": 1.0 if attack == "NORMAL" else start,
                "attack_end_s": 1.0 if attack == "NORMAL" else min(T_SIM - 0.030, start + float(attack_duration[j])),
                "replay_delay_ms": float(replay_record_ms[j] + replay_offset_ms[j]),
                "replay_record_ms": float(replay_record_ms[j]),
                "replay_offset_ms": float(replay_offset_ms[j]),
                "network_delay_ms": float(network_delay_ms[j]),
                "ddos_latency_ms": float(ddos_latency_ms[j]),
                "fdi_freq_hz": float(fdi_freq_hz[j]),
                "fdi_phase_rad": float(fdi_phase_rad[j]),
                "scaling_sign": float(scaling_sign[j]),
                "bias_sign": float(bias_sign[j]),
                "ddos_packet_loss": float(0.0 if attack != "DDOS" else np.clip(0.20 + 0.65 * severity[j], 0.20, 0.90)),
                "physical_event": events[j],
                "event_start_s": ev_start,
                "event_end_s": min(T_SIM - 0.010, ev_start + float(event_duration[j])),
                "seed": RANDOM_SEED + sid * 7919,
                **conds[j],
                "t_sim": T_SIM,
                "warmup_s": WARMUP_S,
                "emt_fs": EMT_FS,
                "control_fs": CONTROL_FS,
                "save_fs": SAVE_FS,
                "pwm_fs": PWM_FS,
                "network": network,
            })
    return scenarios


def output_path(root: Path, s: dict) -> Path:
    return root / re.sub(r"[^A-Za-z0-9_]+", "_", s["attack_type"]) / f"scenario_{s['case_index']:03d}.csv"


def is_complete(path: Path, s: dict) -> bool:
    if not path.exists() or path.stat().st_size < 100:
        return False
    try:
        with path.open("r", encoding="utf-8", newline="") as f:
            header = next(csv.reader([f.readline()]))
            n_rows = sum(1 for _ in f)
        with path.open("rb") as f:
            f.seek(0, 2)
            size = f.tell()
            f.seek(max(0, size - 2 * 1024 * 1024))
            last = [ln for ln in f.read().decode("utf-8", errors="replace").splitlines() if ln.strip()][-1]
        row = next(csv.reader([last]))
        idx = {name: i for i, name in enumerate(header)}
        return (len(row) == len(header)
                and n_rows == int(round(T_SIM * SAVE_FS))
                and row[idx["dataset_version"]] == DATASET_VERSION
                and int(float(row[idx["scenario_id"]])) == s["scenario_id"]
                and row[idx["scenario_attack_type"]] == s["attack_type"])
    except Exception:
        return False


def manifest_row(s: dict, path: Path, root: Path, status: str, runtime: float) -> dict:
    row = {k: s.get(k) for k in MANIFEST_KEYS}
    row["attack_locations"] = "|".join(s["attack_locations"])
    row["file"] = path.relative_to(root).as_posix()
    row["status"] = status
    row["runtime_s"] = round(float(runtime), 2)
    return row


def run_one(args: tuple) -> tuple:
    index, scenario, out_file = args
    t0 = time.time()
    out_file = Path(out_file)
    tmp = out_file.with_name(out_file.name + ".part")
    try:
        emt_model.simulate_python_scenario(scenario, tmp, None)
        os.replace(tmp, out_file)
        return index, True, time.time() - t0, ""
    except Exception as exc:
        return index, False, time.time() - t0, f"{type(exc).__name__}: {exc}\n{traceback.format_exc()}"


def fmt(seconds: float) -> str:
    seconds = int(max(seconds, 0))
    h, r = divmod(seconds, 3600)
    m, s = divmod(r, 60)
    return f"{h:d} h {m:02d} min" if h else f"{m:d} min {s:02d} s"


def main() -> None:
    n = int(sys.argv[1]) if len(sys.argv) > 1 else SCENARIOS_PER_CLASS
    root = Path(__file__).resolve().parent / OUTPUT_FOLDER
    root.mkdir(parents=True, exist_ok=True)
    manifest_path = root / "dataset_manifest.csv"
    error_log = root / "generation_errors.log"

    print("Building the 230-kV network and solving the base power flow")
    network = build_network()
    scenarios = make_scenarios(network, n)
    for s in scenarios:
        output_path(root, s).parent.mkdir(parents=True, exist_ok=True)

    manifest, pending = [], []
    for s in scenarios:
        path = output_path(root, s)
        if is_complete(path, s):
            manifest.append(manifest_row(s, path, root, "EXISTING_COMPLETE", 0.0))
        else:
            pending.append(s)
    print(f"Scenarios: {len(scenarios)} ({n} per class, {len(CLASS_SEQUENCE)} classes)")
    print(f"Already complete: {len(manifest)}  To simulate: {len(pending)}  Workers: {N_WORKERS}")
    print(f"Output folder: {root}")

    t_start = time.time()
    jobs = [(i, s, str(output_path(root, s))) for i, s in enumerate(pending)]
    failed = 0
    with ProcessPoolExecutor(max_workers=N_WORKERS) as pool:
        futures = [pool.submit(run_one, j) for j in jobs]
        for done, fut in enumerate(as_completed(futures), 1):
            i, ok, runtime, err = fut.result()
            s = pending[i]
            path = output_path(root, s)
            manifest.append(manifest_row(s, path, root, "OK" if ok else "ERROR", runtime))
            if not ok:
                failed += 1
                with error_log.open("a", encoding="utf-8") as f:
                    f.write(f"{datetime.now():%Y-%m-%d %H:%M:%S} {s['attack_type']} case {s['case_index']}\n{err}\n")
            eta = (time.time() - t_start) / done * (len(jobs) - done)
            print(f"[{'OK' if ok else 'ERROR':5s}] {done:4d}/{len(jobs)} {s['attack_type']:<8s} "
                  f"case {s['case_index']:03d} | {runtime:6.1f} s | remaining {fmt(eta)}", flush=True)
            if done % 10 == 0:
                pd.DataFrame(manifest).sort_values("scenario_id").to_csv(manifest_path, index=False)

    pd.DataFrame(manifest).sort_values("scenario_id").to_csv(manifest_path, index=False)
    print(f"Finished in {fmt(time.time() - t_start)}. Failed: {failed}. Manifest: {manifest_path}")


if __name__ == "__main__":
    main()
