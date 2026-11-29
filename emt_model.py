from __future__ import annotations

from pathlib import Path
from typing import Callable

import numpy as np
import pandas as pd

PHASE = np.array([0.0, -2.0 * np.pi / 3.0, 2.0 * np.pi / 3.0], dtype=float)
EPS = 1e-9

def clip(x, lo, hi):
    return np.clip(x, lo, hi)


def abc_to_dq(x: np.ndarray, theta: float) -> np.ndarray:
    a = theta + PHASE
    return np.array([
        (2.0 / 3.0) * np.sum(x * np.sin(a)),
        (2.0 / 3.0) * np.sum(x * np.cos(a)),
    ], dtype=float)


def dq_to_abc(d: float, q: float, theta: float) -> np.ndarray:
    a = theta + PHASE
    return d * np.sin(a) + q * np.cos(a)


def rms3(x: np.ndarray) -> float:
    return float(np.sqrt(np.mean(np.asarray(x, dtype=float) ** 2)))


def limit_dq(d: float, q: float, limit: float) -> tuple[float, float]:
    mag = float(np.hypot(d, q))
    if mag <= limit or mag <= EPS:
        return float(d), float(q)
    scale = limit / mag
    return float(d * scale), float(q * scale)


def limit_modulation(m: np.ndarray, mmax: float = 0.92) -> np.ndarray:
    m = np.asarray(m, dtype=float)
    peak = float(np.max(np.abs(m)))
    if peak <= mmax or peak <= EPS:
        return m
    return m * (mmax / peak)

def tri_carrier(t: float, fs: float) -> float:
    return 4.0 * abs((t * fs) % 1.0 - 0.5) - 1.0


DATASET_VERSION = "v3"

VSM_H_S = 0.5
VSM_D_PU = 45.0
GFM_XV_PU = 0.25
GFM_RV_PU = 0.025
GFM_QV_DROOP = 0.05

VFF_FC_HZ = 150.0
C_BUS_NUMERIC_F = 1e-8
SRC_RP_OHM = 150.0


def _pattern(shape) -> np.ndarray | float:
    if shape == ():
        return 1.0
    return np.resize(np.array([1.0, -1.0, 1.0]), shape)


class CyberChannelBank:

    def __init__(self, scenario: dict):
        self.s = scenario
        self.rng = np.random.default_rng(int(scenario["seed"]))
        self.history: dict[str, list] = {}
        self.last_valid: dict[str, object] = {}
        self.last_out: dict[str, object] = {}
        self.scale: dict[str, float] = {}
        self.onset_scale: dict[str, float] = {}
        self.replay_seg: dict[str, list] = {}
        self.attack_count: dict[str, int] = {}
        self.noise_pu = float(scenario.get("measurement_noise_pu", 0.0))
        self.multi_targets = set(str(x) for x in scenario.get("attack_locations", []))
        self.typ = str(scenario["attack_type"])
        sev = float(scenario.get("attack_severity", 0.0))
        self.sev = sev
        self.fdi_amp = 0.10 + 0.25 * sev
        self.fdi_f = float(scenario.get("fdi_freq_hz", 12.0))
        self.fdi_phi = float(scenario.get("fdi_phase_rad", 0.0))
        off_sign = float(scenario.get("bias_sign", 1.0))
        self.bias = off_sign * (0.05 + 0.20 * sev)
        self.gain = float(scenario.get("scaling_sign", 1.0)) * (0.08 + 0.40 * sev)
        self.ramp = off_sign * (0.08 + 0.40 * sev)
        self.rand_std = 0.05 + 0.25 * sev

    def active(self, t: float) -> bool:
        return (
            self.typ != "NORMAL"
            and float(self.s["attack_start_s"]) <= t <= float(self.s["attack_end_s"])
        )

    def targeted(self, location: str) -> bool:
        if self.typ == "DDOS":
            return location in self.multi_targets
        return self.s.get("attack_location", "NONE") == location

    def rho(self, t: float) -> float:
        a = float(self.s["attack_start_s"])
        b = float(self.s["attack_end_s"])
        return float(np.clip((t - a) / max(b - a, EPS), 0.0, 1.0))

    def _add_sensor_noise(self, value):
        arr = np.asarray(value, dtype=float)
        if self.noise_pu <= 0.0:
            return float(arr) if arr.ndim == 0 else arr.copy()
        mag = max(float(np.max(np.abs(arr))) if arr.ndim else abs(float(arr)), 1e-6)
        noise = self.rng.normal(0.0, self.noise_pu * mag, size=None if arr.ndim == 0 else arr.shape)
        out = arr + noise
        return float(out) if arr.ndim == 0 else np.asarray(out, dtype=float)

    def _lag(self, ms: float, rate: float) -> int:
        return max(1, int(round(1e-3 * ms * rate)))

    def measure(self, location: str, current, t: float, sample_rate_hz: float):
        value = self._add_sensor_noise(current)
        arr = np.asarray(value, dtype=float)
        h = self.history.setdefault(location, [])
        attacked = self.active(t) and self.targeted(location)

        if not attacked:
            mag = float(np.max(np.abs(arr))) if arr.ndim else abs(float(arr))
            self.scale[location] = max(mag, 0.9995 * self.scale.get(location, mag))
            out = arr
        else:
            n_att = self.attack_count.get(location, 0)
            if n_att == 0:
                self.onset_scale[location] = max(self.scale.get(location, 1e-6), 1e-6)
            S = self.onset_scale[location]
            pat = _pattern(arr.shape)
            typ = self.typ
            if typ == "FDI":
                t0 = float(self.s["attack_start_s"])
                out = arr + self.fdi_amp * S * np.sin(2.0*np.pi*self.fdi_f*(t - t0) + self.fdi_phi) * pat
            elif typ == "BIAS":
                out = arr + self.bias * S * pat
            elif typ == "SCALING":
                out = arr * (1.0 + self.gain)
            elif typ == "RAMP":
                out = arr + self.ramp * S * self.rho(t) * pat
            elif typ == "RANDOM":
                out = arr + self.rng.normal(0.0, self.rand_std * S, size=None if arr.ndim == 0 else arr.shape)
            elif typ == "REPLAY":
                if n_att == 0:
                    L = self._lag(float(self.s.get("replay_record_ms", 33.0)), sample_rate_hz)
                    off = self._lag(float(self.s.get("replay_offset_ms", 10.0)), sample_rate_hz)
                    end = max(1, len(h) - off)
                    seg = h[max(0, end - L):end]
                    self.replay_seg[location] = seg if seg else [arr.copy()]
                seg = self.replay_seg[location]
                out = np.asarray(seg[n_att % len(seg)], dtype=float)
            elif typ == "DELAY":
                lag = self._lag(float(self.s.get("network_delay_ms", 6.0)), sample_rate_hz)
                out = np.asarray(h[-lag] if len(h) >= lag else (h[0] if h else arr), dtype=float)
            elif typ == "DOS":
                out = np.asarray(self.last_valid.get(location, arr), dtype=float)
            elif typ == "DDOS":
                p_loss = float(self.s.get("ddos_packet_loss", 0.5))
                if self.rng.random() < p_loss:
                    out = np.asarray(self.last_out.get(location, arr), dtype=float)
                else:
                    lag = self._lag(float(self.s.get("ddos_latency_ms", 3.0)), sample_rate_hz)
                    out = np.asarray(h[-lag] if len(h) >= lag else arr, dtype=float)
            else:
                out = arr
            self.attack_count[location] = n_att + 1

        h.append(arr.copy() if arr.ndim else float(arr))
        if len(h) > 6000:
            del h[: len(h) - 6000]
        if not attacked:
            self.last_valid[location] = arr.copy() if arr.ndim else float(arr)
        out = np.asarray(out, dtype=float)
        self.last_out[location] = out.copy() if out.ndim else float(out)
        return float(out) if out.ndim == 0 else out.copy()


def simulate_python_scenario(
    scenario: dict,
    out_file: Path,
    progress_callback: Callable[[float, float, str], None] | None = None,
) -> str:
    p = scenario
    net = p["network"]
    buses = net["buses"]
    lines = net["lines"]
    loads = net["loads"]
    conv_specs = net["converters"]
    bus_names = [x["name"] for x in buses]
    bus_index = {name: i for i, name in enumerate(bus_names)}
    nb, nl, nd, nc = len(buses), len(lines), len(loads), len(conv_specs)

    fs = float(p["emt_fs"])
    cfs = float(p["control_fs"])
    sfs = float(p["save_fs"])
    pwmfs = float(p["pwm_fs"])
    dt = 1.0 / fs
    dtc = 1.0 / cfs
    warmup_s = float(p.get("warmup_s", 0.0))
    record_s = float(p["t_sim"])
    n_steps = round((warmup_s + record_s) * fs)
    ctrl_div = max(1, round(fs / cfs))
    save_div = max(1, round(fs / sfs))
    f0 = float(net["base"]["f_hz"])
    w0 = 2.0 * np.pi * f0
    vll = float(net["base"]["v_ll_rms"])
    vpk = np.sqrt(2.0) * vll / np.sqrt(3.0)
    rng = np.random.default_rng(int(p["seed"]))
    cyber = CyberChannelBank(p)
    grid_voltage_scale = float(p.get("grid_voltage_scale", 1.0))
    grid_frequency_offset_hz = float(p.get("grid_frequency_offset_hz", 0.0))
    load_base_scale = float(p.get("load_base_scale", 1.0))
    line_r_scale = float(p.get("line_r_scale", 1.0))
    line_l_scale = float(p.get("line_l_scale", 1.0))
    controller_gain_scale = float(p.get("controller_gain_scale", 1.0))
    dc_ref_scale = float(p.get("dc_ref_scale", 1.0))
    initial_phase_rad = np.deg2rad(float(p.get("initial_phase_deg", 0.0)))
    event_severity = float(p.get("event_severity", 0.5))
    converter_power_scale = {
        "GFL1": float(p.get("gfl1_power_scale", 1.0)),
        "GFL2": float(p.get("gfl2_power_scale", 1.0)),
        "GFM1": float(p.get("gfm1_power_scale", 1.0)),
        "GFM2": float(p.get("gfm2_power_scale", 1.0)),
    }

    vm0 = np.array([x["vm_pu"] for x in buses], dtype=float)
    va0 = np.deg2rad([x["va_deg"] for x in buses]).astype(float)
    v_bus = np.vstack([
        grid_voltage_scale * vpk * vm0[i] * np.sin(va0[i] + initial_phase_rad + PHASE)
        for i in range(nb)
    ])

    line_from = np.array([bus_index[x["from"]] for x in lines], dtype=int)
    line_to = np.array([bus_index[x["to"]] for x in lines], dtype=int)
    line_r = line_r_scale * np.array([x["r_ohm"] for x in lines], dtype=float)
    line_l = line_l_scale * np.array([x["l_h"] for x in lines], dtype=float)
    line_c = np.array([x["c_f"] for x in lines], dtype=float)
    i_line = np.vstack([
        np.sqrt(2.0) * x["i_rms_init"] * np.sin(x["i_angle_rad"] + initial_phase_rad + PHASE)
        for x in lines
    ])
    c_bus = np.full(nb, C_BUS_NUMERIC_F, dtype=float)
    for i in range(nl):
        c_bus[line_from[i]] += line_c[i] / 2.0
        c_bus[line_to[i]] += line_c[i] / 2.0

    load_bus = np.array([bus_index[x["bus"]] for x in loads], dtype=int)
    load_r = np.array([x["r_ohm"] for x in loads], dtype=float) / max(load_base_scale, 0.2)
    load_l = np.array([x["l_h"] for x in loads], dtype=float) / max(load_base_scale, 0.2)
    i_load = np.vstack([
        load_base_scale * np.sqrt(2.0) * x["i_rms_init"] * np.sin(x["i_angle_rad"] + initial_phase_rad + PHASE)
        for x in loads
    ])

    r_src, l_src = 0.45, 0.025
    gi = bus_index["GRID"]
    i_grid = np.zeros(3, dtype=float)
    for li in range(nl):
        if line_from[li] == gi:
            i_grid += i_line[li]
        if line_to[li] == gi:
            i_grid -= i_line[li]
    theta_grid = float(va0[bus_index["GRID"]] + initial_phase_rad)

    conv = []
    for spec in conv_specs:
        b = bus_index[spec["bus"]]
        theta = float(va0[b] + initial_phase_rad)
        ratio = float(spec["transformer_ratio"])
        vv = v_bus[b] / ratio
        pset = float(spec["p_set_w"]) * converter_power_scale.get(spec["name"], 1.0)
        qset = float(spec["q_set_var"])
        vd0 = max(abs(abc_to_dq(vv, theta)[0]), 1000.0)
        id0 = 2.0 * pset / (3.0 * vd0)
        iq0 = -2.0 * qset / (3.0 * vd0)
        iabc = dq_to_abc(id0, iq0, theta)
        vdc_ref = float(spec["v_dc_ref"]) * dc_ref_scale
        vref0 = np.sqrt(2.0) * float(spec["v_lv_ll_rms"]) / np.sqrt(3.0)
        zb = float(spec["v_lv_ll_rms"]) ** 2 / float(spec["s_rated_va"])
        xv, rv = GFM_XV_PU * zb, GFM_RV_PU * zb
        if spec["kind"] == "GFM":
            delta0 = float(np.arcsin(np.clip(pset * xv / (1.5 * vref0 * vd0), -0.9, 0.9)))
            theta += delta0
        conv.append({
            "name": spec["name"], "kind": spec["kind"], "bus": b, "n": ratio,
            "s": float(spec["s_rated_va"]), "pSet": pset, "qSet": qset,
            "vdcRef": vdc_ref, "vdc": vdc_ref, "cdc": float(spec["cdc_f"]),
            "l1": float(spec["l1_h"]), "r1": float(spec["r1_ohm"]),
            "cf": float(spec["cf_f"]), "rd": float(spec["rd_ohm"]),
            "l2": float(spec["l2_h"]), "r2": float(spec["r2_ohm"]),
            "ltr": float(spec["ltr_h"]), "rtr": float(spec["rtr_ohm"]),
            "i1": iabc.copy(), "vc": vv.copy(), "i2": iabc.copy(),
            "theta": theta, "omega": w0, "xiPLL": 0.0, "xiVdc": 0.0,
            "xiD": 0.0, "xiQ": 0.0, "xiVd": 0.0, "xiVq": 0.0,
            "pF": pset, "qF": qset, "pVSM": pset, "qVSM": qset,
            "m": np.zeros(3), "gate": np.zeros(3),
            "vPole": np.zeros(3), "vInv": np.zeros(3),
            "idRef": id0, "iqRef": iq0, "pRef": pset, "qRef": qset,
            "vdCmd": 0.0, "vqCmd": 0.0,
            "sensorV": vv.copy(), "sensorI": iabc.copy(), "sensorVdc": vdc_ref,
            "sensorPQ": np.array([pset, qset], dtype=float),
            "sensorPQRef": np.array([pset, qset], dtype=float), "sensorVref": vref0,
            "vrefTrue": vref0,
            "xv": xv, "rv": rv,
            "refV": vv.copy(), "refI": iabc.copy(), "refVdc": vdc_ref,
            "refPQ": np.array([pset, qset], dtype=float),
            "pllVdqF": abc_to_dq(vv, theta).copy(),
            "vffF": abc_to_dq(vv, theta).copy(),
            "IgridRms2": float(np.mean(iabc**2)),
            "VpccRms2": float(np.mean(vv**2)),
        })

    def event_active(t: float) -> bool:
        return p["physical_event"] != "NONE" and p["event_start_s"] <= t <= p["event_end_s"]

    def grid_amp(t: float) -> float:
        if event_active(t) and p["physical_event"] == "GRID_SAG":
            sag = 0.06 + 0.18 * event_severity
            return grid_voltage_scale * (1.0 - sag)
        return grid_voltage_scale

    def grid_freq(t: float) -> float:
        base = f0 + grid_frequency_offset_hz
        if event_active(t) and p["physical_event"] == "GRID_FREQ_STEP":
            return base - (0.15 + 0.65 * event_severity)
        return base

    def load_scale(t: float) -> float:
        if event_active(t) and p["physical_event"] == "LOAD_STEP":
            return 1.0 + 0.08 + 0.25 * event_severity
        return 1.0

    def solar_scale(t: float) -> float:
        if p["physical_event"] == "SOLAR_RAMP" and t >= p["event_start_s"]:
            low = 1.0 - (0.15 + 0.35 * event_severity)
            x = low + (1.0 - low) * (t - p["event_start_s"]) / max(p["event_end_s"] - p["event_start_s"], 0.05)
            return float(np.clip(x, low, 1.0))
        return 1.0

    rows: list[dict] = []
    report_every = max(1, n_steps // 20)
    bus_rms2 = np.mean(v_bus**2, axis=1)
    line_rms2 = np.mean(i_line**2, axis=1)
    load_rms2 = np.mean(i_load**2, axis=1)
    rms_alpha = dt / (0.020 + dt)

    for k in range(n_steps):
        t_abs = k * dt
        t = t_abs - warmup_s
        v_old = v_bus.copy()
        i_line_old = i_line.copy()
        i_load_old = i_load.copy()
        i_grid_old = i_grid.copy()

        theta_grid += 2.0 * np.pi * grid_freq(t) * dt
        v_source = grid_amp(t) * vpk * np.sin(theta_grid + PHASE)
        carrier = tri_carrier(t_abs, pwmfs)
        conv_inj = np.zeros((nb, 3), dtype=float)

        for cv in conv:
            bi = cv["bus"]
            vbus_lv = v_old[bi] / cv["n"]

            if k % ctrl_div == 0:
                if cv["kind"] == "GFL":
                    v_meas = np.asarray(cyber.measure(cv["name"] + "_PLL_V", vbus_lv, t, cfs), dtype=float)
                    i_meas = np.asarray(cyber.measure(cv["name"] + "_GRID_I", cv["i2"], t, cfs), dtype=float)
                    vdc_meas = float(cyber.measure(cv["name"] + "_VDC", cv["vdc"], t, cfs))
                    pq_cmd = np.asarray(cyber.measure(
                        cv["name"] + "_PQ_REF",
                        np.array([cv["pSet"] * solar_scale(t), cv["qSet"]]), t, cfs,
                    ), dtype=float)
                    cv["sensorV"], cv["sensorI"], cv["sensorVdc"], cv["sensorPQRef"] = (
                        v_meas.copy(), i_meas.copy(), vdc_meas, pq_cmd.copy()
                    )
                    cv["refV"], cv["refI"], cv["refVdc"] = vbus_lv.copy(), cv["i2"].copy(), cv["vdc"]
                    cv["refPQ"] = np.array([cv["pSet"] * solar_scale(t), cv["qSet"]], dtype=float)
                    vdq_raw = abc_to_dq(v_meas, cv["theta"])
                    idq = abc_to_dq(i_meas, cv["theta"])
                    pll_fc = 60.0
                    a_pll = dtc / (1.0/(2.0*np.pi*pll_fc) + dtc)
                    cv["pllVdqF"] += a_pll * (vdq_raw - cv["pllVdqF"])
                    vdq = cv["pllVdqF"]
                    pll_bw = 2.0 * np.pi * 12.0
                    kppll = controller_gain_scale * 2.0 * 0.707 * pll_bw
                    kipll = controller_gain_scale * pll_bw**2
                    epll = vdq[1] / max(abs(vdq[0]), 1000.0)
                    cv["xiPLL"] = float(np.clip(cv["xiPLL"] + kipll * epll * dtc, -2*np.pi*2.5, 2*np.pi*2.5))
                    cv["omega"] = float(np.clip(w0 + kppll * epll + cv["xiPLL"], 2*np.pi*48.0, 2*np.pi*52.0))
                    cv["theta"] = float((cv["theta"] + cv["omega"] * dtc) % (2*np.pi))
                    ev = (vdc_meas - cv["vdcRef"]) / cv["vdcRef"]
                    cv["xiVdc"] = float(np.clip(cv["xiVdc"] + 4.0 * ev * dtc, -0.25, 0.25))
                    p_ref = float(np.clip(pq_cmd[0] * (1.0 + 0.45 * ev + cv["xiVdc"]), -0.15*cv["s"], 1.05*cv["s"]))
                    q_ref = float(np.clip(pq_cmd[1], -0.5*cv["s"], 0.5*cv["s"]))
                    vdq = abc_to_dq(v_meas, cv["theta"])
                    idq = abc_to_dq(i_meas, cv["theta"])
                    imax = 1.25 * np.sqrt(2.0) * cv["s"] / (np.sqrt(3.0) * 13.8e3)
                    id_ref = 2.0*p_ref/(3.0*max(abs(vdq[0]), 1000.0))
                    iq_ref = -2.0*q_ref/(3.0*max(abs(vdq[0]), 1000.0))
                    id_ref, iq_ref = limit_dq(id_ref, iq_ref, imax)
                    leq = cv["l1"] + cv["l2"] + cv["ltr"]
                    req = cv["r1"] + cv["r2"] + cv["rtr"]
                    wci = controller_gain_scale * 2.0*np.pi*300.0
                    kpi, kii = leq*wci, req*wci
                    ed, eq = id_ref-idq[0], iq_ref-idq[1]
                    cv["xiD"] = float(np.clip(cv["xiD"] + kii*ed*dtc, -0.45*cv["vdc"], 0.45*cv["vdc"]))
                    cv["xiQ"] = float(np.clip(cv["xiQ"] + kii*eq*dtc, -0.45*cv["vdc"], 0.45*cv["vdc"]))
                    a_ff = dtc / (1.0/(2.0*np.pi*VFF_FC_HZ) + dtc)
                    cv["vffF"] = cv["vffF"] + a_ff * (vdq - cv["vffF"])
                    vff = cv["vffF"]
                    vd_cmd = vff[0] + req*idq[0] - cv["omega"]*leq*idq[1] + kpi*ed + cv["xiD"]
                    vq_cmd = vff[1] + req*idq[1] + cv["omega"]*leq*idq[0] + kpi*eq + cv["xiQ"]
                    cv.update({"pRef": p_ref, "qRef": q_ref, "idRef": id_ref, "iqRef": iq_ref})
                else:
                    v_meas = np.asarray(cyber.measure(cv["name"] + "_VOLTAGE", vbus_lv, t, cfs), dtype=float)
                    i_meas = np.asarray(cyber.measure(cv["name"] + "_CURRENT", cv["i2"], t, cfs), dtype=float)
                    vdq = abc_to_dq(v_meas, cv["theta"])
                    idq = abc_to_dq(i_meas, cv["theta"])
                    p_inst = 1.5 * (vdq[0]*idq[0] + vdq[1]*idq[1])
                    q_inst = 1.5 * (vdq[1]*idq[0] - vdq[0]*idq[1])
                    pq_meas = np.asarray(cyber.measure(cv["name"] + "_PQ_MEAS", np.array([p_inst, q_inst]), t, cfs), dtype=float)
                    cv["refV"], cv["refI"] = vbus_lv.copy(), cv["i2"].copy()
                    cv["refPQ"] = np.array([p_inst, q_inst], dtype=float)
                    alpha = dtc / (0.005 + dtc)
                    cv["pVSM"] += alpha * (pq_meas[0] - cv["pVSM"])
                    cv["qVSM"] += alpha * (pq_meas[1] - cv["qVSM"])
                    ppu_err = (cv["pSet"] - cv["pVSM"]) / cv["s"]
                    wdot = w0 / (2.0*VSM_H_S) * (ppu_err - VSM_D_PU*(cv["omega"]-w0)/w0)
                    cv["omega"] = float(np.clip(cv["omega"] + wdot*dtc, 2*np.pi*47, 2*np.pi*53))
                    cv["theta"] = float((cv["theta"] + cv["omega"]*dtc) % (2*np.pi))
                    v_ref_true = np.sqrt(2.0)*13.8e3/np.sqrt(3.0) * (1.0 - GFM_QV_DROOP*(cv["qVSM"]-cv["qSet"])/cv["s"])
                    cv["vrefTrue"] = float(v_ref_true)
                    v_ref = float(cyber.measure(cv["name"] + "_VREF", v_ref_true, t, cfs))
                    vdq = abc_to_dq(v_meas, cv["theta"])
                    idq = abc_to_dq(i_meas, cv["theta"])
                    a_ff = dtc / (1.0/(2.0*np.pi*VFF_FC_HZ) + dtc)
                    cv["vffF"] = cv["vffF"] + a_ff * (vdq - cv["vffF"])
                    vff = cv["vffF"]
                    dvd, dvq = v_ref - vff[0], -vff[1]
                    den = cv["rv"]**2 + cv["xv"]**2
                    evd, evq = dvd, dvq
                    imax = 1.25*np.sqrt(2.0)*cv["s"]/(np.sqrt(3.0)*13.8e3)
                    id_ref = (dvd*cv["rv"] + dvq*cv["xv"]) / den
                    iq_ref = (dvq*cv["rv"] - dvd*cv["xv"]) / den
                    id_ref, iq_ref = limit_dq(id_ref, iq_ref, imax)
                    leq = cv["l1"] + cv["l2"] + cv["ltr"]
                    req = cv["r1"] + cv["r2"] + cv["rtr"]
                    wci = controller_gain_scale * 2.0*np.pi*350.0
                    kpi, kii = leq*wci, req*wci
                    ed, eq = id_ref-idq[0], iq_ref-idq[1]
                    cv["xiD"] = float(np.clip(cv["xiD"] + kii*ed*dtc, -0.45*cv["vdc"], 0.45*cv["vdc"]))
                    cv["xiQ"] = float(np.clip(cv["xiQ"] + kii*eq*dtc, -0.45*cv["vdc"], 0.45*cv["vdc"]))
                    vd_cmd = vff[0] + req*idq[0] - cv["omega"]*leq*idq[1] + kpi*ed + cv["xiD"]
                    vq_cmd = vff[1] + req*idq[1] + cv["omega"]*leq*idq[0] + kpi*eq + cv["xiQ"]
                    cv["sensorV"], cv["sensorI"], cv["sensorPQ"], cv["sensorVref"] = (
                        v_meas.copy(), i_meas.copy(), pq_meas.copy(), v_ref
                    )
                    cv.update({"pRef": cv["pSet"], "qRef": cv["qSet"], "idRef": id_ref, "iqRef": iq_ref})

                v_cmd_abc = dq_to_abc(vd_cmd, vq_cmd, cv["theta"])
                cv["m"] = limit_modulation(2.0*v_cmd_abc/max(cv["vdc"], 1000.0), 0.92)
                cv["vdCmd"], cv["vqCmd"] = float(vd_cmd), float(vq_cmd)

            cv["gate"] = (cv["m"] >= carrier).astype(float)
            cv["vPole"] = (2.0*cv["gate"] - 1.0) * cv["vdc"] / 2.0
            cv["vInv"] = cv["vPole"] - np.mean(cv["vPole"])
            ic = cv["i1"] - cv["i2"]
            vnode = cv["vc"] + cv["rd"]*ic
            di1 = (cv["vInv"] - vnode - cv["r1"]*cv["i1"]) / cv["l1"]
            dvc = ic / cv["cf"]
            di2 = (vnode - vbus_lv - (cv["r2"] + cv["rtr"])*cv["i2"]) / (cv["l2"] + cv["ltr"])
            cv["i1"] += dt*di1
            cv["vc"] += dt*dvc
            cv["i2"] += dt*di2
            p_bridge = float(np.dot(cv["vInv"], cv["i1"]))
            vdc_err_pu = (cv["vdcRef"] - cv["vdc"]) / max(cv["vdcRef"], 1000.0)
            if cv["kind"] == "GFL":
                p_available = cv["pSet"] * solar_scale(t)
                pdc_in = float(np.clip(p_available + 3.0*cv["s"]*vdc_err_pu, 0.05*cv["s"], 1.15*cv["s"]))
            else:
                pdc_in = float(np.clip(p_bridge + 6.0*cv["s"]*vdc_err_pu, -1.15*cv["s"], 1.15*cv["s"]))
            cv["vdc"] = float(np.clip(
                cv["vdc"] + dt*((pdc_in - p_bridge)/max(cv["vdc"], 1000.0))/cv["cdc"],
                0.90*cv["vdcRef"], 1.10*cv["vdcRef"],
            ))
            vdq_true = abc_to_dq(vbus_lv, cv["theta"])
            idq_true = abc_to_dq(cv["i2"], cv["theta"])
            p_inst = 1.5*(vdq_true[0]*idq_true[0] + vdq_true[1]*idq_true[1])
            q_inst = 1.5*(vdq_true[1]*idq_true[0] - vdq_true[0]*idq_true[1])
            alpha = dt/(0.003 + dt)
            cv["pF"] += alpha*(p_inst-cv["pF"])
            cv["qF"] += alpha*(q_inst-cv["qF"])
            conv_inj[bi] += cv["i2"] / cv["n"]

        for li in range(nl):
            i_line[li] += dt * ((v_old[line_from[li]] - v_old[line_to[li]] - line_r[li]*i_line_old[li]) / line_l[li])
        ls = load_scale(t)
        for li in range(nd):
            i_load[li] += dt * ((v_old[load_bus[li]] - (load_r[li]/ls)*i_load_old[li]) / (load_l[li]/ls))
        i_grid += dt * ((v_source - v_old[bus_index["GRID"]] - r_src*i_grid_old) / l_src)
        i_damp = (v_source - v_old[bus_index["GRID"]]) / SRC_RP_OHM

        injections = conv_inj.copy()
        injections[bus_index["GRID"]] += i_grid + i_damp
        for li in range(nl):
            injections[line_from[li]] -= i_line[li]
            injections[line_to[li]] += i_line[li]
        for li in range(nd):
            injections[load_bus[li]] -= i_load[li]
        v_bus += dt * injections / c_bus[:, None]
        v_bus = np.clip(v_bus, -1.7*vpk, 1.7*vpk)

        bus_rms2 += rms_alpha * (np.mean(v_bus**2, axis=1) - bus_rms2)
        line_rms2 += rms_alpha * (np.mean(i_line**2, axis=1) - line_rms2)
        load_rms2 += rms_alpha * (np.mean(i_load**2, axis=1) - load_rms2)
        for cv in conv:
            v_pcc_now = v_bus[cv["bus"]] / cv["n"]
            cv["IgridRms2"] += rms_alpha * (float(np.mean(cv["i2"]**2)) - cv["IgridRms2"])
            cv["VpccRms2"] += rms_alpha * (float(np.mean(v_pcc_now**2)) - cv["VpccRms2"])

        if k % save_div == 0 and t >= 0.0:
            attack_active = cyber.active(t)
            row = {
                "time_s": t,
                "warmup_s": warmup_s,
                "scenario_id": int(p["scenario_id"]),
                "simulation_backend": "PYTHON",
                "dataset_version": DATASET_VERSION,
                "attack_active": int(attack_active),
                "attack_type": p["attack_type"] if attack_active else "NORMAL",
                "attack_location": p["attack_location"] if attack_active else "NONE",
                "scenario_attack_type": p["attack_type"],
                "scenario_attack_location": p["attack_location"],
                "scenario_attack_locations": "|".join(str(x) for x in p.get("attack_locations", [])),
                "attack_severity": float(p["attack_severity"]),
                "physical_event": p["physical_event"],
                "event_active": int(event_active(t)),
                "condition_grid_voltage_scale": grid_voltage_scale,
                "condition_grid_frequency_offset_hz": grid_frequency_offset_hz,
                "condition_load_base_scale": load_base_scale,
                "condition_gfl1_power_scale": converter_power_scale["GFL1"],
                "condition_gfl2_power_scale": converter_power_scale["GFL2"],
                "condition_gfm1_power_scale": converter_power_scale["GFM1"],
                "condition_gfm2_power_scale": converter_power_scale["GFM2"],
                "condition_line_r_scale": line_r_scale,
                "condition_line_l_scale": line_l_scale,
                "condition_controller_gain_scale": controller_gain_scale,
                "condition_dc_ref_scale": dc_ref_scale,
                "condition_measurement_noise_pu": float(p.get("measurement_noise_pu", 0.0)),
                "condition_initial_phase_deg": float(p.get("initial_phase_deg", 0.0)),
                "condition_event_severity": event_severity,
            }

            for bi, name in enumerate(bus_names):
                key = f"BUS_{name}_PMU_V"
                meas = np.asarray(cyber.measure(key, v_bus[bi], t, sfs), dtype=float)
                for ph, ix in zip("abc", range(3)):
                    row[f"BUS_{name}_V{ph}_kV"] = v_bus[bi, ix]/1000.0
                    row[f"BUS_{name}_V{ph}_meas_kV"] = meas[ix]/1000.0
                row[f"BUS_{name}_Vrms_kV"] = float(np.sqrt(max(bus_rms2[bi], 0.0)))/1000.0
                row[f"BUS_{name}_Vrms_meas_kV"] = rms3(meas)/1000.0

            for li, spec in enumerate(lines):
                key = f"LINE_{spec['name']}_RELAY_I"
                meas = np.asarray(cyber.measure(key, i_line[li], t, sfs), dtype=float)
                for ph, ix in zip("abc", range(3)):
                    row[f"LINE_{spec['name']}_I{ph}_A"] = i_line[li, ix]
                    row[f"LINE_{spec['name']}_I{ph}_meas_A"] = meas[ix]
                row[f"LINE_{spec['name']}_Irms_A"] = float(np.sqrt(max(line_rms2[li], 0.0)))
                row[f"LINE_{spec['name']}_Irms_meas_A"] = rms3(meas)

            for li, spec in enumerate(loads):
                for ph, ix in zip("abc", range(3)):
                    row[f"LOAD_{spec['name']}_I{ph}_A"] = i_load[li, ix]
                row[f"LOAD_{spec['name']}_Irms_A"] = float(np.sqrt(max(load_rms2[li], 0.0)))

            for cv in conv:
                name = cv["name"]
                v_pcc = v_bus[cv["bus"]] / cv["n"]
                idq_true = abc_to_dq(cv["i2"], cv["theta"])
                for ph, ix in zip("abc", range(3)):
                    row[f"{name}_Vpcc_{ph}_kV"] = v_pcc[ix]/1000.0
                    row[f"{name}_Vctrl_meas_{ph}_kV"] = cv["sensorV"][ix]/1000.0
                    row[f"{name}_Igrid_{ph}_A"] = cv["i2"][ix]
                    row[f"{name}_Ictrl_meas_{ph}_A"] = cv["sensorI"][ix]
                    row[f"{name}_Iinv_{ph}_A"] = cv["i1"][ix]
                    row[f"{name}_Vcap_{ph}_kV"] = cv["vc"][ix]/1000.0
                    row[f"{name}_Vpole_{ph}_kV"] = cv["vPole"][ix]/1000.0
                    row[f"{name}_m_{ph}"] = cv["m"][ix]
                    row[f"{name}_gate_{ph}"] = cv["gate"][ix]
                for ph, ix in zip("abc", range(3)):
                    row[f"{name}_Vctrl_refsig_{ph}_kV"] = cv["refV"][ix]/1000.0
                    row[f"{name}_Ictrl_refsig_{ph}_A"] = cv["refI"][ix]
                row[f"{name}_Vdc_refsig_kV"] = float(cv["refVdc"])/1000.0
                row[f"{name}_PQ_refsig_P_MW"] = cv["refPQ"][0]/1e6
                row[f"{name}_PQ_refsig_Q_Mvar"] = cv["refPQ"][1]/1e6
                row[f"{name}_Vdc_kV"] = cv["vdc"]/1000.0
                row[f"{name}_Vdc_meas_kV"] = float(cv["sensorVdc"])/1000.0
                row[f"{name}_P_MW"] = cv["pF"]/1e6
                row[f"{name}_Q_Mvar"] = cv["qF"]/1e6
                row[f"{name}_P_meas_MW"] = cv["sensorPQ"][0]/1e6
                row[f"{name}_Q_meas_Mvar"] = cv["sensorPQ"][1]/1e6
                row[f"{name}_P_ref_MW"] = cv["pRef"]/1e6
                row[f"{name}_Q_ref_Mvar"] = cv["qRef"]/1e6
                row[f"{name}_PQ_ref_meas_P_MW"] = cv["sensorPQRef"][0]/1e6
                row[f"{name}_PQ_ref_meas_Q_Mvar"] = cv["sensorPQRef"][1]/1e6
                row[f"{name}_Vref_true_kV"] = cv["vrefTrue"]/1000.0
                row[f"{name}_Vref_meas_kV"] = cv["sensorVref"]/1000.0
                row[f"{name}_f_Hz"] = cv["omega"]/(2*np.pi)
                row[f"{name}_theta_rad"] = cv["theta"]
                row[f"{name}_Id_A"] = idq_true[0]
                row[f"{name}_Iq_A"] = idq_true[1]
                row[f"{name}_Id_ref_A"] = cv["idRef"]
                row[f"{name}_Iq_ref_A"] = cv["iqRef"]
                row[f"{name}_Vd_cmd_V"] = cv["vdCmd"]
                row[f"{name}_Vq_cmd_V"] = cv["vqCmd"]
                row[f"{name}_Igrid_rms_A"] = float(np.sqrt(max(cv["IgridRms2"], 0.0)))
                row[f"{name}_Vpcc_rms_kV"] = float(np.sqrt(max(cv["VpccRms2"], 0.0)))/1000.0
            rows.append(row)

        if progress_callback is not None and (k % report_every == 0 or k == n_steps - 1):
            frac = (k + 1) / n_steps
            if t < 0.0:
                phase = "hidden warm-up / settling"
            elif p["attack_type"] == "NORMAL":
                phase = "recorded normal EMT interval"
            elif t < p["attack_start_s"]:
                phase = "recorded pre-attack interval"
            elif t <= p["attack_end_s"]:
                phase = "recorded attack-active interval"
            else:
                phase = "recorded post-attack interval"
            progress_callback(frac, max(t, 0.0), phase)

    df = pd.DataFrame(rows)
    out_file.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_file, index=False, float_format="%.8g")
    return str(out_file)


