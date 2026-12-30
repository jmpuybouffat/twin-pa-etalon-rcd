#!/usr/bin/env python3
# -*- coding: utf-8 -*-
import io
from dataclasses import dataclass
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import streamlit as st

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


def executer_simulation(cfg: ConfigInspection, tol_offset_mm: float = 1.0, seed: int = 42):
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
            "Piqure": f"P{pid}",
            "Type": dtype,
            "z_nom_mm": round(zd, 2),
            "z_mes_mm": round(z_mes, 2),
            "dz_mm": round(dz, 2),
            "theta_nom_deg": round(td, 1),
            "theta_mes_deg": round(t_mes, 2),
            "dtheta_deg": round(dt_err, 2),
            "profondeur_mm": round(prof, 2),
            "diametre_mm": round(diam, 1),
            "amplitude_FSH_pct": round(float(amp_fsh), 1),
            "Statut": "GO" if go else "NO-GO",
        })

    cscan = np.clip(cscan * 100.0, 0, 100.0)
    dscan = np.clip(dscan * 100.0, 0, 100.0)
    return z_mm, cscan, dscan, pd.DataFrame(resultats)


st.title('Twin PA - Simulation Etalon Droit 1" RCD (Ref. 20704-NTE-002-B)')
st.caption("Lois focales FMC/TFM, balayage 200 mm (10 piqures spiralees ID/OD), validation Go/No-Go et sensibilite au desaxage.")

with st.sidebar:
    st.header("Parametres de simulation")
    n_elements = st.selectbox("Nombre d'elements", [128, 64], index=0)
    f0_mhz = st.number_input("Frequence centrale (MHz)", value=5.0, min_value=1.0, max_value=15.0, step=0.5)
    fs_mhz = st.number_input("Echantillonnage carte fs (MHz)", value=50.0, min_value=20.0, max_value=200.0, step=10.0)
    vitesse = st.slider("Vitesse de balayage (mm/s)", min_value=5.0, max_value=30.0, value=15.0, step=1.0)

    st.subheader("Desaxage / Excentrement")
    mode_desax = st.radio("Mode de saisie", ["Radial (slider unique)", "Cartesien (X / Y)"], index=0)
    tol_offset_mm = st.number_input("Tolerance desaxage (mm)", value=1.0, min_value=0.1, max_value=3.0, step=0.1)

    if mode_desax == "Radial (slider unique)":
        offset_slider_mm = st.slider("Desaxage radial (mm)", min_value=0.0, max_value=2.5, value=0.0, step=0.1)
        angle_deg = st.slider("Azimut du desaxage (deg)", min_value=0, max_value=360, value=0, step=15)
        dx_mm = offset_slider_mm * np.cos(np.deg2rad(angle_deg))
        dy_mm = offset_slider_mm * np.sin(np.deg2rad(angle_deg))
    else:
        dx_mm = st.slider("Decentrement X (mm)", min_value=-2.0, max_value=2.0, value=0.0, step=0.1)
        dy_mm = st.slider("Decentrement Y (mm)", min_value=-2.0, max_value=2.0, value=0.0, step=0.1)

    seed = st.number_input("Graine aleatoire (seed)", value=42, step=1)

offset_mm = float(np.hypot(dx_mm, dy_mm))
if offset_mm <= tol_offset_mm:
    st.success(f"Desaxage radial : **{offset_mm:.2f} mm** — Dans la tolerance (<= {tol_offset_mm:.2f} mm)")
else:
    st.warning(f"Desaxage radial : **{offset_mm:.2f} mm** — Hors tolerance (> {tol_offset_mm:.2f} mm)")

cfg = ConfigInspection(
    n_elements=int(n_elements),
    f0_mhz=float(f0_mhz),
    fs_mhz=float(fs_mhz),
    vitesse_balayage_mm_s=float(vitesse),
    decentrement_x=float(dx_mm) * 1e-3,
    decentrement_y=float(dy_mm) * 1e-3,
)

z_mm, cscan, dscan, df_res = executer_simulation(cfg, tol_offset_mm=float(tol_offset_mm), seed=int(seed))
t_id_min, t_id_max, t_od_min, t_od_max = verifier_table_lois_focales(cfg)

n_ascan = cfg.n_elements ** 2
frame_mo = (n_ascan * cfg.n_samples * cfg.bytes_per_sample) / (1024 ** 2)
vol_etalon_mo = frame_mo * cfg.longueur_etalon_mm
debit_mo_s = frame_mo * cfg.vitesse_balayage_mm_s
nb_go = int((df_res["Statut"] == "GO").sum())

col1, col2, col3, col4 = st.columns(4)
col1.metric("Validation Go/No-Go", f"{nb_go}/{len(df_res)} GO")
col2.metric("Taille trame FMC", f"{frame_mo:.2f} Mo")
col3.metric("Volume etalon (200 mm)", f"{vol_etalon_mo:.1f} Mo")
col4.metric("Debit brut continu", f"{debit_mo_s:.1f} Mo/s")

fig, axes = plt.subplots(3, 1, figsize=(11, 9), gridspec_kw={"height_ratios": [1.3, 1.0, 0.8]})
im1 = axes[0].imshow(
    cscan.T, origin="lower", aspect="auto", extent=[0, 200, 0, 360], cmap="jet", vmin=0, vmax=100
)
axes[0].set_ylabel("Azimut (deg)")
axes[0].set_title("C-Scan deroule 360 deg (% FSH)")
for pid, zd, td, dtype, _, _ in DEFAUTS_ETALON_DROIT:
    axes[0].text(zd, td + 14, f"P{pid} ({dtype})", color="white", fontsize=7.5, ha="center", fontweight="bold")
plt.colorbar(im1, ax=axes[0], label="% FSH")

im2 = axes[1].imshow(
    dscan.T, origin="upper", aspect="auto", extent=[0, 200, 6.35, 0], cmap="viridis", vmin=0, vmax=100
)
axes[1].set_ylabel("Profondeur r (mm)")
axes[1].set_title("D-Scan radial (6,35 mm - 316L)")
plt.colorbar(im2, ax=axes[1], label="% FSH")

profil_max = np.max(cscan, axis=1)
axes[2].plot(z_mm, profil_max, color="#0052cc", lw=1.6, label="Amplitude max (% FSH)")
axes[2].axhspan(80, 100, color="green", alpha=0.12, label="Zone Go (80-100 % FSH)")
axes[2].set_xlabel("Position axiale z (mm)")
axes[2].set_ylabel("Max % FSH")
axes[2].set_ylim(0, 105)
axes[2].grid(True, linestyle="--", alpha=0.4)
axes[2].legend(loc="lower right", fontsize=8)
plt.tight_layout(rect=[0, 0, 1, 0.96])
st.pyplot(fig)

st.subheader("Rapport de validation Go/No-Go")
st.dataframe(df_res, width="stretch")

csv_buf = io.StringIO()
df_res.to_csv(csv_buf, sep=";", index=False)
st.download_button(
    label=f"Telecharger rapport_go_nogo_{cfg.n_elements}el_off{offset_mm:.1f}mm.csv",
    data=csv_buf.getvalue().encode("utf-8-sig"),
    file_name=f"rapport_go_nogo_{cfg.n_elements}el_off{offset_mm:.1f}mm.csv",
    mime="text/csv",
)

st.subheader("Annexe - Donnees pour l'electronicien")
st.write(
    f"- Voies actives TX/RX : **{cfg.n_elements}** | A-scans/trame FMC : **{n_ascan:,}** | "
    f"Debit : **{debit_mo_s:.1f} Mo/s ({debit_mo_s * 8:.0f} Mbit/s)**\n"
    f"- Temps de vol simple trajet ID : **{t_id_min:.2f} a {t_id_max:.2f} us** | "
    f"OD : **{t_od_min:.2f} a {t_od_max:.2f} us**"
)