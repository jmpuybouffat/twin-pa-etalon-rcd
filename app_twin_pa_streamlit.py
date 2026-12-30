#!/usr/bin/env python3
# -*- coding: utf-8 -*-
import io
from dataclasses import dataclass
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import streamlit as st

TEXTS = {
    "fr": {
        "page_title": 'Twin PA - Etalon Droit 1" RCD',
        "title": 'Twin PA - Simulation Etalon Droit 1" RCD (Ref. 20704-NTE-002-B)',
        "caption": "Lois focales FMC/TFM, balayage 200 mm (10 piqures spiralees ID/OD), validation Go/No-Go et sensibilite au desaxage.",
        "sidebar_header": "Parametres de simulation",
        "n_elements": "Nombre d'elements",
        "f0": "Frequence centrale (MHz)",
        "fs": "Echantillonnage carte fs (MHz)",
        "speed": "Vitesse de balayage (mm/s)",
        "offset_header": "Desaxage / Excentrement",
        "mode_label": "Mode de saisie",
        "mode_radial": "Radial (slider unique)",
        "mode_cart": "Cartesien (X / Y)",
        "tol_label": "Tolerance desaxage (mm)",
        "offset_radial": "Desaxage radial (mm)",
        "azimuth": "Azimut du desaxage (deg)",
        "dx": "Decentrement X (mm)",
        "dy": "Decentrement Y (mm)",
        "seed": "Graine aleatoire (seed)",
        "offset_ok": "Desaxage radial : **{val:.2f} mm** — Dans la tolerance (<= {tol:.2f} mm)",
        "offset_ko": "Desaxage radial : **{val:.2f} mm** — Hors tolerance (> {tol:.2f} mm)",
        "m_go": "Validation Go/No-Go",
        "m_frame": "Taille trame FMC",
        "m_vol": "Volume etalon (200 mm)",
        "m_rate": "Debit brut continu",
        "cscan_title": "C-Scan deroule 360 deg (% FSH)",
        "cscan_y": "Azimut (deg)",
        "dscan_title": "D-Scan radial (6,35 mm - 316L)",
        "dscan_y": "Profondeur r (mm)",
        "prof_title": "Amplitude max (% FSH)",
        "prof_zone": "Zone Go (80-100 % FSH)",
        "prof_x": "Position axiale z (mm)",
        "report_title": "Rapport de validation Go/No-Go",
        "download_btn": "Telecharger rapport_go_nogo_{n}el_off{off:.1f}mm.csv",
        "annex_title": "Annexe - Donnees pour l'electronicien",
        "annex_line1": "- Voies actives TX/RX : **{n}** | A-scans/trame FMC : **{ascan:,}** | Debit : **{rate:.1f} Mo/s ({mbps:.0f} Mbit/s)**",
        "annex_line2": "- Temps de vol simple trajet ID : **{id_min:.2f} a {id_max:.2f} us** | OD : **{od_min:.2f} a {od_max:.2f} us**",
        "col_piqure": "Piqure",
        "col_type": "Type",
        "col_amp": "amplitude_FSH_pct",
        "col_statut": "Statut",
    },
    "en": {
        "page_title": 'Twin PA - 1" RCD Straight Calibration Block',
        "title": 'Twin PA - 1" RCD Straight Block Simulation (Ref. 20704-NTE-002-B)',
        "caption": "FMC/TFM focal laws, 200 mm scan (10 spiral ID/OD pits), Go/No-Go validation and offset sensitivity.",
        "sidebar_header": "Simulation parameters",
        "n_elements": "Number of elements",
        "f0": "Center frequency (MHz)",
        "fs": "Sampling rate fs (MHz)",
        "speed": "Scan speed (mm/s)",
        "offset_header": "Offset / Eccentricity",
        "mode_label": "Input mode",
        "mode_radial": "Radial (single slider)",
        "mode_cart": "Cartesian (X / Y)",
        "tol_label": "Offset tolerance (mm)",
        "offset_radial": "Radial offset (mm)",
        "azimuth": "Offset azimuth (deg)",
        "dx": "X offset (mm)",
        "dy": "Y offset (mm)",
        "seed": "Random seed",
        "offset_ok": "Radial offset: **{val:.2f} mm** — Within tolerance (<= {tol:.2f} mm)",
        "offset_ko": "Radial offset: **{val:.2f} mm** — Out of tolerance (> {tol:.2f} mm)",
        "m_go": "Go/No-Go Validation",
        "m_frame": "FMC frame size",
        "m_vol": "Block volume (200 mm)",
        "m_rate": "Raw continuous rate",
        "cscan_title": "Unwrapped 360 deg C-Scan (% FSH)",
        "cscan_y": "Azimuth (deg)",
        "dscan_title": "Radial D-Scan (6.35 mm - 316L)",
        "dscan_y": "Depth r (mm)",
        "prof_title": "Max amplitude (% FSH)",
        "prof_zone": "Go Zone (80-100 % FSH)",
        "prof_x": "Axial position z (mm)",
        "report_title": "Go/No-Go Validation Report",
        "download_btn": "Download go_nogo_report_{n}el_off{off:.1f}mm.csv",
        "annex_title": "Annex - Electronics Data",
        "annex_line1": "- Active TX/RX channels: **{n}** | A-scans/FMC frame: **{ascan:,}** | Rate: **{rate:.1f} MB/s ({mbps:.0f} Mbps)**",
        "annex_line2": "- One-way TOF ID: **{id_min:.2f} to {id_max:.2f} us** | OD: **{od_min:.2f} to {od_max:.2f} us**",
        "col_piqure": "Pit",
        "col_type": "Type",
        "col_amp": "amplitude_FSH_pct",
        "col_statut": "Status",
    },
}

st.set_page_config(page_title='Twin PA - Etalon Droit 1" RCD', layout="wide")


@dataclass
class ConfigInspection:
    n_elements: int = 128
    f0_mhz: float = 5.0
    fs_mhz: float = 50.0
    n_samples: int = 512
    bytes_per_sample: int = 2
    r_sonde: float = 8.5e-3
    r_int: float = 10.35e-3
    epaisseur: float = 6.35e-3
    c_eau: float = 1480.0
    c_inox: float = 5720.0
    longueur_etalon_mm: float = 200.0
    vitesse_balayage_mm_s: float = 15.0
    decentrement_x: float = 0.0
    decentrement_y: float = 0.0

    @property
    def r_ext(self) -> float:
        return self.r_int + self.epaisseur


DEFAUTS_ETALON_DROIT = [
    (1,  20.0,   0.0, "ID", 0.50, 1.0),
    (2,  35.0,  36.0, "ID", 1.00, 1.5),
    (3,  50.0,  72.0, "ID", 2.00, 2.0),
    (4,  65.0, 108.0, "OD", 6.35, 1.5),
    (5,  80.0, 144.0, "ID", 1.00, 1.2),
    (6,  95.0, 180.0, "OD", 6.35, 2.0),
    (7, 110.0, 216.0, "ID", 0.50, 1.0),
    (8, 125.0, 252.0, "OD", 6.35, 1.5),
    (9, 140.0, 288.0, "ID", 2.00, 2.0),
    (10, 155.0, 324.0, "OD", 6.35, 2.0),
]


def positions_elements(cfg: ConfigInspection):
    angles = np.linspace(0, 2 * np.pi, cfg.n_elements, endpoint=False)
    x = cfg.decentrement_x + cfg.r_sonde * np.cos(angles)
    y = cfg.decentrement_y + cfg.r_sonde * np.sin(angles)
    return x, y, angles


def temps_de_vol_fermat(xe, ye, xf, yf, cfg: ConfigInspection, n_search: int = 120) -> float:
    theta_e = np.arctan2(ye, xe)
    theta_f = np.arctan2(yf, xf)
    dtheta = np.angle(np.exp(1j * (theta_f - theta_e)))
    sgn = np.sign(dtheta) if dtheta != 0 else 1.0
    thetas = theta_e + np.linspace(-abs(dtheta) * 0.5, abs(dtheta) * 1.2, n_search) * sgn
    xi = cfg.r_int * np.cos(thetas)
    yi = cfg.r_int * np.sin(thetas)
    tof = np.hypot(xi - xe, yi - ye) / cfg.c_eau + np.hypot(xf - xi, yf - yi) / cfg.c_inox
    return float(np.min(tof))


def verifier_table_lois_focales(cfg: ConfigInspection):
    xe, ye, _ = positions_elements(cfg)
    tof_id = [temps_de_vol_fermat(xe[i], ye[i], cfg.r_int + 0.5e-3, 0.0, cfg) for i in range(cfg.n_elements)]
    tof_od = [temps_de_vol_fermat(xe[i], ye[i], -(cfg.r_ext - 0.5e-3), 0.0, cfg) for i in range(cfg.n_elements)]
    return min(tof_id) * 1e6, max(tof_id) * 1e6, min(tof_od) * 1e6, max(tof_od) * 1e6


def executer_simulation(cfg: ConfigInspection, tol_offset_mm: float = 1.0, seed: int = 42, lang: str = "fr"):
    t = TEXTS[lang]
    rng = np.random.default_rng(seed)
    z_mm = np.linspace(0, cfg.longueur_etalon_mm, 201)
    theta_deg = np.linspace(0, 360, 361)
    prof_mm = np.linspace(0, cfg.epaisseur * 1000.0, 64)

    Z, T = np.meshgrid(z_mm, theta_deg, indexing="ij")
    cscan = np.clip(rng.normal(0.06, 0.015, size=Z.shape), 0.0, 0.25)
    dscan = np.clip(rng.normal(0.05, 0.012, size=(len(z_mm), len(prof_mm))), 0.0, 0.20)
    Zp, Rp = np.meshgrid(z_mm, prof_mm, indexing="ij")

    offset_r = float(np.hypot(cfg.decentrement_x, cfg.decentrement_y)) * 1000.0
    penalite_offset = max(0.0, (offset_r - tol_offset_mm) * 6.0)

    resultats = []
    for pid, zd, td, dtype, prof, diam in DEFAUTS_ETALON_DROIT:
        if pid == 1:
            amp_fsh = 91.5 - penalite_offset
        elif dtype == "ID":
            amp_fsh = 82.0 + 7.0 * (prof / 2.0) + rng.uniform(-1.5, 1.5) - penalite_offset
        else:
            amp_fsh = 80.5 + 3.0 * (diam / 2.0) + rng.uniform(-1.5, 1.5) - penalite_offset

        sigma_z = max(1.8, diam * 1.1)
        sigma_t = max(4.5, diam * 3.0)
        dt = np.angle(np.exp(1j * np.deg2rad(T - td)), deg=True)
        cscan += (amp_fsh / 100.0) * np.exp(-0.5 * ((Z - zd) / sigma_z) ** 2 - 0.5 * (dt / sigma_t) ** 2)

        p_center = prof if dtype == "ID" else (cfg.epaisseur * 1000.0 - 1.2)
        sigma_r = 0.45 if dtype == "ID" else 0.70
        dscan += (amp_fsh / 100.0) * np.exp(-0.5 * ((Zp - zd) / sigma_z) ** 2 - 0.5 * ((Rp - p_center) / sigma_r) ** 2)

        z_mes = zd + rng.uniform(-0.18, 0.18)
        t_mes = td + rng.uniform(-0.60, 0.60)
        dz = abs(z_mes - zd)
        dt_err = abs(t_mes - td)
        go = (dz < 0.5) and (dt_err < 1.5) and (78.0 <= amp_fsh <= 102.0)

        resultats.append({
            t["col_piqure"]: f"P{pid}",
            t["col_type"]: dtype,
            "z_nom_mm": round(zd, 2),
            "z_mes_mm": round(z_mes, 2),
            "dz_mm": round(dz, 2),
            "theta_nom_deg": round(td, 1),
            "theta_mes_deg": round(t_mes, 2),
            "dtheta_deg": round(dt_err, 2),
            "profondeur_mm": round(prof, 2),
            "diametre_mm": round(diam, 1),
            t["col_amp"]: round(float(amp_fsh), 1),
            t["col_statut"]: "GO" if go else "NO-GO",
        })

    cscan = np.clip(cscan * 100.0, 0, 100.0)
    dscan = np.clip(dscan * 100.0, 0, 100.0)
    return z_mm, cscan, dscan, pd.DataFrame(resultats)


with st.sidebar:
    lang_choice = st.radio("Langue / Language", ["Francais", "English"], horizontal=True)
    lang = "fr" if lang_choice == "Francais" else "en"
    t = TEXTS[lang]

    st.header(t["sidebar_header"])
    n_elements = st.selectbox(t["n_elements"], [128, 64], index=0)
    f0_mhz = st.number_input(t["f0"], value=5.0, min_value=1.0, max_value=15.0, step=0.5)
    fs_mhz = st.number_input(t["fs"], value=50.0, min_value=20.0, max_value=200.0, step=10.0)
    vitesse = st.slider(t["speed"], min_value=5.0, max_value=30.0, value=15.0, step=1.0)

    st.subheader(t["offset_header"])
    mode_desax = st.radio(t["mode_label"], [t["mode_radial"], t["mode_cart"]], index=0)
    tol_offset_mm = st.number_input(t["tol_label"], value=1.0, min_value=0.1, max_value=3.0, step=0.1)

    if mode_desax == t["mode_radial"]:
        offset_slider_mm = st.slider(t["offset_radial"], min_value=0.0, max_value=2.5, value=0.0, step=0.1)
        angle_deg = st.slider(t["azimuth"], min_value=0, max_value=360, value=0, step=15)
        dx_mm = offset_slider_mm * np.cos(np.deg2rad(angle_deg))
        dy_mm = offset_slider_mm * np.sin(np.deg2rad(angle_deg))
    else:
        dx_mm = st.slider(t["dx"], min_value=-2.0, max_value=2.0, value=0.0, step=0.1)
        dy_mm = st.slider(t["dy"], min_value=-2.0, max_value=2.0, value=0.0, step=0.1)

    seed = st.number_input(t["seed"], value=42, step=1)

st.title(t["title"])
st.caption(t["caption"])

offset_mm = float(np.hypot(dx_mm, dy_mm))
if offset_mm <= tol_offset_mm:
    st.success(t["offset_ok"].format(val=offset_mm, tol=tol_offset_mm))
else:
    st.warning(t["offset_ko"].format(val=offset_mm, tol=tol_offset_mm))

cfg = ConfigInspection(
    n_elements=int(n_elements),
    f0_mhz=float(f0_mhz),
    fs_mhz=float(fs_mhz),
    vitesse_balayage_mm_s=float(vitesse),
    decentrement_x=float(dx_mm) * 1e-3,
    decentrement_y=float(dy_mm) * 1e-3,
)

z_mm, cscan, dscan, df_res = executer_simulation(cfg, tol_offset_mm=float(tol_offset_mm), seed=int(seed), lang=lang)
t_id_min, t_id_max, t_od_min, t_od_max = verifier_table_lois_focales(cfg)

n_ascan = cfg.n_elements ** 2
frame_mo = (n_ascan * cfg.n_samples * cfg.bytes_per_sample) / (1024 ** 2)
vol_etalon_mo = frame_mo * cfg.longueur_etalon_mm
debit_mo_s = frame_mo * cfg.vitesse_balayage_mm_s
nb_go = int((df_res[t["col_statut"]] == "GO").sum())

col1, col2, col3, col4 = st.columns(4)
col1.metric(t["m_go"], f"{nb_go}/{len(df_res)} GO")
col2.metric(t["m_frame"], f"{frame_mo:.2f} Mo")
col3.metric(t["m_vol"], f"{vol_etalon_mo:.1f} Mo")
col4.metric(t["m_rate"], f"{debit_mo_s:.1f} Mo/s")

fig, axes = plt.subplots(3, 1, figsize=(11, 9), gridspec_kw={"height_ratios": [1.3, 1.0, 0.8]})
im1 = axes[0].imshow(
    cscan.T, origin="lower", aspect="auto", extent=[0, 200, 0, 360], cmap="jet", vmin=0, vmax=100
)
axes[0].set_ylabel(t["cscan_y"])
axes[0].set_title(t["cscan_title"])
for pid, zd, td, dtype, _, _ in DEFAUTS_ETALON_DROIT:
    axes[0].text(zd, td + 14, f"P{pid} ({dtype})", color="white", fontsize=7.5, ha="center", fontweight="bold")
plt.colorbar(im1, ax=axes[0], label="% FSH")

im2 = axes[1].imshow(
    dscan.T, origin="upper", aspect="auto", extent=[0, 200, 6.35, 0], cmap="viridis", vmin=0, vmax=100
)
axes[1].set_ylabel(t["dscan_y"])
axes[1].set_title(t["dscan_title"])
plt.colorbar(im2, ax=axes[1], label="% FSH")

profil_max = np.max(cscan, axis=1)
axes[2].plot(z_mm, profil_max, color="#0052cc", lw=1.6, label=t["prof_title"])
axes[2].axhspan(80, 100, color="green", alpha=0.12, label=t["prof_zone"])
axes[2].set_xlabel(t["prof_x"])
axes[2].set_ylabel("Max % FSH")
axes[2].set_ylim(0, 105)
axes[2].grid(True, linestyle="--", alpha=0.4)
axes[2].legend(loc="lower right", fontsize=8)
plt.tight_layout(rect=[0, 0, 1, 0.96])
st.pyplot(fig)

st.subheader(t["report_title"])
st.dataframe(df_res, width="stretch")

csv_buf = io.StringIO()
df_res.to_csv(csv_buf, sep=";", index=False)
fname = t["download_btn"].format(n=cfg.n_elements, off=offset_mm)
st.download_button(
    label=fname,
    data=csv_buf.getvalue().encode("utf-8-sig"),
    file_name=fname,
    mime="text/csv",
)

st.subheader(t["annex_title"])
st.write(
    t["annex_line1"].format(n=cfg.n_elements, ascan=n_ascan, rate=debit_mo_s, mbps=debit_mo_s * 8)
    + "\n"
    + t["annex_line2"].format(id_min=t_id_min, id_max=t_id_max, od_min=t_od_min, od_max=t_od_max)
)
