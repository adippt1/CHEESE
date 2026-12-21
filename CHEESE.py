# CHEESE — CO₂ Handling and Electrolyzer Efficiency Scaling Evaluator

# Because scaling electrolysis shouldn’t be this gouda!
# ... and
# Because serious scaling deserves the full CHEESEboard!

# Author: Aditya Prajapati
#
# Open-source license: BSD-3-Clause 
# Copyright (c) 2026, Lawrence Livermore National Security, LLC
# All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
# LLNL-CODE-2023675
#
# Dependencies: streamlit, numpy, pandas, altair, plotly

from contextlib import contextmanager
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple
import numpy as np
import pandas as pd
import altair as alt
import plotly.graph_objects as go
import streamlit as st

# -------------------- Page setup --------------------
st.set_page_config(
    page_title="CHEESE: CO₂ Handling and Electrolyzer Efficiency Scaling Evaluator",
    page_icon="🧀",
    layout="wide",
)

st.markdown(
    '<h1>🧀 CHEESE: CO<sub>2</sub> Handling and Electrolyzer '
    'Efficiency Scaling Evaluator</h1>',
    unsafe_allow_html=True,
)
st.markdown(
    """
<style>
.block-container {max-width: 1250px;}
div[data-testid="stMetric"] {text-align:center;}
div[data-testid="stMetric"] > label {justify-content:center;}
.fe-grid .stNumberInput > div > div { min-width: 160px; }

/* Tab hover and keyboard-focus feedback in both modes. */
[role="tablist"] [role="tab"] {
    border-radius: 8px 8px 0 0;
    padding-left: 12px;
    padding-right: 12px;
    transition: background-color 160ms ease, box-shadow 160ms ease;
}
[role="tablist"] [role="tab"]:hover {
    background-color: rgba(45, 150, 145, 0.15);
    box-shadow: inset 0 -2px 0 rgba(45, 150, 145, 0.25);
}
[role="tablist"] [role="tab"][aria-selected="true"]:hover {
    background-color: rgba(45, 150, 145, 0.2);
}
[role="tablist"] [role="tab"]:focus-visible {
    outline: 2px solid #d99a16;
    outline-offset: -2px;
}
@keyframes cheeseModeFade {
    from { opacity: 0; }
    to { opacity: 1; }
}
@media (prefers-reduced-motion: reduce) {
    [role="tablist"] [role="tab"] { transition: none !important; }
    [class*="st-key-cheese_mode_"] { animation: none !important; }
}

</style>
""",
    unsafe_allow_html=True,
)
with st.sidebar:
    st.markdown(
        """
        ---
        **Created by**  
        **[Aditya Prajapati (Adi)](https://people.llnl.gov/prajapati3)**
        ---
        """,
        unsafe_allow_html=True
    )

# -------------------- Constants --------------------
F = 96485.33212  # C/mol e-
R = 8.314462618  # J/(mol·K)
MW_CO2_G_MOL = 44.0095
SECONDS_PER_MIN = 60.0
EPS = 1e-12

# Molar volume options (L/mol)
MV_OPTIONS = {
    # A quick sanity check before blaming the GC calibrations: what does your flow controller call standard? In my experience working with different flow meters/controllers,
    # MKS and AliCat sometimes have different references between STP and SATP it is SATP.
    "STP (0°C, 1 atm) — 22.414 L/mol": 22.414,
    "SATP (25°C, 1 atm) — 24.465 L/mol": 24.465,
}

# -------------------- Interface and sidebar controls --------------------
st.sidebar.markdown("### Interface")
UI_MODE = st.sidebar.radio(
    "Experience level",
    options=["Simple", "Advanced"],
    index=0,
    horizontal=True,
    key="ui_mode",
    help=(
        "Simple Mode provides the essential inputs and results. "
        "Advanced Mode enables the complete carbon, energy, sensitivity, "
        "stack-sizing, and durability tools."
    ),
)
IS_Simple = UI_MODE == "Simple"

MODE_TAGLINE = (
    "Because scaling electrolysis shouldn’t be this gouda!"
    if IS_Simple
    else "Because serious scaling deserves the full CHEESEboard!"
)
st.caption(MODE_TAGLINE)

st.sidebar.caption(
    "Simple Mode is intended for quick estimates and new users. "
    "Advanced Mode exposes the complete CHEESE model."
)
st.sidebar.divider()
st.sidebar.header("Simple Settings" if IS_Simple else "Global Settings")

# Global display units. Calculations remain internally in SLPM for gas and
# kg/h + L/h for condensed products.
if "_previous_gas_flow_unit" not in st.session_state:
    if "gs_gas_flow_unit" in st.session_state:
        st.session_state["_previous_gas_flow_unit"] = st.session_state["gs_gas_flow_unit"]
    else:
        legacy_unit = "SCCM" if st.session_state.get("gs_use_sccm", False) else ("SCCM" if IS_Simple else "SLPM")
        st.session_state["_previous_gas_flow_unit"] = legacy_unit
if "gs_gas_flow_unit" not in st.session_state:
    st.session_state["gs_gas_flow_unit"] = st.session_state["_previous_gas_flow_unit"]

GAS_FLOW_UNIT = st.sidebar.selectbox(
    "Gas-flow display unit",
    options=["SCCM", "SLPM"],
    key="gs_gas_flow_unit",
    help="All gas inputs and outputs use this display unit. Calculations remain on a standard dry-flow basis.",
)
GAS_FLOW_SCALE = 1000.0 if GAS_FLOW_UNIT == "SCCM" else 1.0

if IS_Simple:
    n_units_global = st.sidebar.number_input(
        "Number of identical cells",
        min_value=1,
        value=1,
        step=1,
        key="gs_units",
        help="Use 1 for a single cell or enter the number of identical cells in the stack.",
    )
    use_stack_global = n_units_global > 1
    LIQUID_FLOW_UNIT = "mg/h"

    with st.sidebar.expander("Calculation assumptions", expanded=False):
        basis_label = st.selectbox(
            "Gas molar volume basis",
            options=list(MV_OPTIONS.keys()),
            index=0,
            key="global_basis",
            help="STP is the common default for reported SCCM/SLPM values.",
        )
        st.caption(
            "Simple Mode treats gas flows as dry standard flows. "
            "Open Advanced Mode for wet-flow, humidity, pressure-drop, and liquid-unit controls."
        )

    # Defaults retained for shared helper functions. Simple Mode does not expose
    # gas-condition conversions because they are intentionally part of Advanced Mode.
    gas_temperature_C = 25.0
    gas_relative_humidity_pct = 0.0
    gas_outlet_pressure_bar_abs = 1.01325
    gas_pressure_drop_bar = 0.0
    liquid_pressure_drop_bar = 0.0
else:
    basis_label = st.sidebar.selectbox(
        "Gas molar volume basis",
        options=list(MV_OPTIONS.keys()),
        index=0,
        key="global_basis",
        help="Used to convert between gas molar flow and volumetric flow, and to calculate gas densities from MW.",
    )

    LIQUID_FLOW_UNIT = st.sidebar.selectbox(
        "Liquid-product display unit",
        options=["mg/h", "g/h", "kg/h", "µL/min", "mL/h", "L/h"],
        index=0,
        key="gs_liquid_flow_unit",
        help="Choose a mass-rate or volume-rate unit. Volume rates use the liquid densities listed in Constants & Properties.",
    )

    use_stack_global = st.sidebar.checkbox(
        "Use a stack (multiple identical units)?",
        value=True,
        key="gs_stack",
    )
    n_units_global = st.sidebar.number_input(
        "Number of identical cells",
        min_value=1,
        value=1,
        step=1,
        key="gs_units",
    )

    # Real gas settings are global because the same test conditions usually apply
    # across sizing, carbon-balance, and sensitivity calculations. Standard-flow
    # calculations remain on the selected STP/SATP basis.
    with st.sidebar.expander("Gas temperature, pressure, and humidity", expanded=False):
        gas_temperature_C = st.number_input(
            "Gas temperature (°C)",
            min_value=-20.0, max_value=150.0, value=25.0, step=1.0,
            key="gs_gas_temperature_C",
            help="Used only to translate standard dry flow into actual wet volumetric flow.",
        )
        gas_relative_humidity_pct = st.number_input(
            "Relative humidity (%)",
            min_value=0.0, max_value=100.0, value=0.0, step=5.0,
            key="gs_gas_rh_pct",
        )
        gas_outlet_pressure_bar_abs = st.number_input(
            "Gas outlet pressure (bar absolute)",
            min_value=0.05, value=1.01325, step=0.05,
            key="gs_gas_outlet_p_bar_abs",
            help="Use absolute pressure, not gauge pressure.",
        )
        gas_pressure_drop_bar = st.number_input(
            "Measured gas ΔP: inlet − outlet (bar)",
            min_value=0.0, value=0.0, step=0.01,
            key="gs_gas_dp_bar",
            help="This is the pressure drop measured across the gas flow path. Inlet absolute pressure = outlet absolute pressure + ΔP.",
        )
        liquid_pressure_drop_bar = st.number_input(
            "Liquid-side ΔP (bar, optional reference)",
            min_value=0.0, value=0.0, step=0.01,
            key="gs_liquid_dp_bar",
            help="Recorded as a hydraulic reference. It is not treated as membrane differential pressure or pumping power without absolute pressures and liquid flowrate.",
        )
        st.caption("SLPM/SCCM remain standard dry-flow units. These settings add an actual wet-flow interpretation without changing the electrochemical material balance.")

mv_L_per_mol = MV_OPTIONS[basis_label]  # L/mol
mv_m3_per_mol = mv_L_per_mol / 1000.0  # m³/mol

# Convert existing user-entered gas-flow values when the display unit changes.
_previous_unit = st.session_state["_previous_gas_flow_unit"]
if GAS_FLOW_UNIT != _previous_unit:
    _unit_conversion = 1000.0 if GAS_FLOW_UNIT == "SCCM" else 1.0 / 1000.0
    for _flow_widget_key in (
        "Simple_co2_inlet",
        "calc_inlet", "cb_inlet", "sz_inlet", "cap_cap",
        "exp_v1", "exp_v2", "exp_liquid_carbon", "exp_salt_carbon",
        "exp_dissolved_carbon", "exp_product_crossover", "exp_other_loss",
        "exp_anode_co2",
    ):
        if _flow_widget_key in st.session_state:
            st.session_state[_flow_widget_key] = float(st.session_state[_flow_widget_key]) * _unit_conversion

    if "axs_metric" in st.session_state:
        _old_metric = str(st.session_state["axs_metric"])
        _old_suffix = f"_{_previous_unit}"
        if _old_metric.endswith(_old_suffix):
            st.session_state["axs_metric"] = _old_metric[:-len(_old_suffix)] + f"_{GAS_FLOW_UNIT}"

    st.session_state["_previous_gas_flow_unit"] = GAS_FLOW_UNIT

gas_inlet_pressure_bar_abs = gas_outlet_pressure_bar_abs + gas_pressure_drop_bar

# -------------------- Helper: numeric sanitizer  --------------------
NUMERIC_COLS = {
    "MW (g/mol)",
    "nₑ⁻ to product",
    "LHV (MJ/kg)",
    "HHV (MJ/kg)",
    "ρ_liq (kg/L)",
    "E0 (V) [display]",
}

CLEAN_NULLS = {
    r"^\s*$": np.nan,
    "—": np.nan,
    "–": np.nan,
    "NA": np.nan,
    "N/A": np.nan,
    "n/a": np.nan,
}

def sanitize_numeric_columns(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    for c in df.columns:
        if c in NUMERIC_COLS:
            series = out[c]
            if series.dtype == "O":
                series = (
                    series.replace(CLEAN_NULLS, regex=True)
                    .astype(str)
                    .str.replace(r"[^\d\.\-eE+]", "", regex=True)
                )
            out[c] = pd.to_numeric(series, errors="coerce").astype(float)
    return out

# -------------------- Product properties  --------------------

# E0 stores the reversible cell voltage used in the energy calculation.
# E0 = 1.23 V - Ered (Nitopi et al., Table 2, doi:10.1021/acs.chemrev.8b00705).
# Use aqueous reference states for the oxygenates below. I couldn't find any values for E0 for MGO at the time of writing code so it has no assigned E0. Can be updated in the future.
# Corrected heating values use NIST SRD 69 thermochemistry at 298.15 K:
# CO: (393.51 - 110.53)/28.010 = 10.10 MJ/kg, LHV = HHV.
# Ethylene: HHV = 1411.20/28.054 = 50.30 MJ/kg.
# Formic-acid equivalents: HHV = 254.6/46.026 = 5.532 MJ/kg (Sinke, 1959).
# LHV subtracts 44.004 kJ/mol combustion water (2 for C2H4, 1 for HCOOH).
# Sources: https://webbook.nist.gov/cgi/cbook.cgi?ID=C630080&Mask=1
# https://webbook.nist.gov/cgi/cbook.cgi?ID=C124389&Mask=1
# https://webbook.nist.gov/cgi/cbook.cgi?ID=C74851&Mask=1
# https://webbook.nist.gov/cgi/cbook.cgi?ID=C64186&Mask=2
# https://webbook.nist.gov/cgi/cbook.cgi?ID=C7732185&Mask=3
# Acetate is reported as acetic-acid equivalents, consistent with Formate.
# 2 CO2 + 7 H+ + 8 e- -> CH3COO- + 2 H2O.
# NIST: MW 60.052 g/mol; liquid combustion enthalpy -875.16 kJ/mol.
# HHV = 875.16/60.052; LHV = (875.16 - 2*44.004)/60.052 MJ/kg.
# NIOSH method 1603: neat-acetic-acid density 1.049 kg/L at 25 C.
# https://webbook.nist.gov/cgi/cbook.cgi?ID=C64197&Mask=2
# https://www.cdc.gov/niosh/docs/2003-154/pdfs/1603.pdf
PRODUCTS: List[Dict] = [
    # Gases
    {"Product": "CO",         "Phase": "gas",    "MW (g/mol)": 28.010, "nₑ⁻ to product": 2,  "co2_per_mol": 1.0, "LHV (MJ/kg)": 10.1,  "HHV (MJ/kg)": 10.1, "ρ_liq (kg/L)": np.nan, "E0 (V) [display]": 1.33},
    {"Product": "H₂",         "Phase": "gas",    "MW (g/mol)": 2.016,  "nₑ⁻ to product": 2,  "co2_per_mol": 0.0, "LHV (MJ/kg)": 120.0, "HHV (MJ/kg)": 141.9,"ρ_liq (kg/L)": np.nan, "E0 (V) [display]": 1.23},
    {"Product": "CH₄",        "Phase": "gas",    "MW (g/mol)": 16.043, "nₑ⁻ to product": 8,  "co2_per_mol": 1.0, "LHV (MJ/kg)": 50.0,  "HHV (MJ/kg)": 55.5, "ρ_liq (kg/L)": np.nan, "E0 (V) [display]": 1.06},
    {"Product": "C₂H₄",       "Phase": "gas",    "MW (g/mol)": 28.054, "nₑ⁻ to product": 12, "co2_per_mol": 2.0, "LHV (MJ/kg)": 47.2,  "HHV (MJ/kg)": 50.3, "ρ_liq (kg/L)": np.nan, "E0 (V) [display]": 1.15},
    # Liquid-equivalent reporting. Densities use their individual reference temperatures.
    {"Product": "Methanol",   "Phase": "liquid", "MW (g/mol)": 32.042, "nₑ⁻ to product": 6,  "co2_per_mol": 1.0, "LHV (MJ/kg)": 19.9,  "HHV (MJ/kg)": 22.7, "ρ_liq (kg/L)": 0.791, "E0 (V) [display]": 1.20},
    {"Product": "Ethanol",    "Phase": "liquid", "MW (g/mol)": 46.069, "nₑ⁻ to product": 12, "co2_per_mol": 2.0, "LHV (MJ/kg)": 26.8,  "HHV (MJ/kg)": 29.7, "ρ_liq (kg/L)": 0.789, "E0 (V) [display]": 1.14},
    {"Product": "Formate",    "Phase": "liquid", "MW (g/mol)": 46.026, "nₑ⁻ to product": 2,  "co2_per_mol": 1.0, "LHV (MJ/kg)": 4.58,  "HHV (MJ/kg)": 5.53, "ρ_liq (kg/L)": 1.220, "E0 (V) [display]": 1.35},
    {"Product": "Acetate",    "Phase": "liquid", "MW (g/mol)": 60.052, "nₑ⁻ to product": 8, "co2_per_mol": 2.0, "LHV (MJ/kg)": (875.16 - 2 * 44.004) / 60.052, "HHV (MJ/kg)": 875.16 / 60.052, "ρ_liq (kg/L)": 1.049, "E0 (V) [display]": 1.12},
    {"Product": "MGO",        "Phase": "liquid", "MW (g/mol)": 72.060, "nₑ⁻ to product": 12, "co2_per_mol": 3.0, "LHV (MJ/kg)": np.nan,"HHV (MJ/kg)": np.nan,"ρ_liq (kg/L)": 1.050, "E0 (V) [display]": np.nan},
    # NIST SRD 69, SI S16. Combustion enthalpy magnitudes in kJ/mol.
    # Acetaldehyde: 2(393.51) + 2(285.830) - 196.4 = 1162.28.
    {"Product": "n-propanol", "Phase": "liquid",
     "MW (g/mol)": 60.095, "nₑ⁻ to product": 18, "co2_per_mol": 3.0,
     "LHV (MJ/kg)": (2021.31 - 4 * 44.004) / 60.095,
     "HHV (MJ/kg)": 2021.31 / 60.095,
     "ρ_liq (kg/L)": 0.803, "E0 (V) [display]": 1.13},
    {"Product": "Acetaldehyde", "Phase": "liquid",
     "MW (g/mol)": 44.0526, "nₑ⁻ to product": 10, "co2_per_mol": 2.0,
     "LHV (MJ/kg)": (1162.28 - 2 * 44.004) / 44.0526,
     "HHV (MJ/kg)": 1162.28 / 44.0526,
     "ρ_liq (kg/L)": 0.7834, "E0 (V) [display]": 1.17},
    {"Product": "Propanal", "Phase": "liquid",
     "MW (g/mol)": 58.0791, "nₑ⁻ to product": 16, "co2_per_mol": 3.0,
     "LHV (MJ/kg)": (1816.50 - 3 * 44.004) / 58.0791,
     "HHV (MJ/kg)": 1816.50 / 58.0791,
     "ρ_liq (kg/L)": 0.805, "E0 (V) [display]": 1.14},
]

PRODUCT_LIST = [p["Product"] for p in PRODUCTS]
GASES = [p["Product"] for p in PRODUCTS if p["Phase"].lower() == "gas"]
LIQUIDS = [p["Product"] for p in PRODUCTS if p["Phase"].lower() == "liquid"]
PRODUCT_MAP = {p["Product"]: p for p in PRODUCTS}

# -------------------- Utility helpers --------------------
def product_label(product: str) -> str:
    """Display the reporting basis while retaining stable internal product keys."""
    if product == "Formate":
        return "Formate (formic-acid equivalents)"
    if product == "Acetate":
        return "Acetate (acetic-acid equivalents)"
    if product == "Propanal":
        return "Propionaldehyde (propanal)"
    return "Methylglyoxal (MGO)" if product == "MGO" else product

def minimum_gross_feed_slpm(product_slpm: float, carbonate_ratio: float, dissolved_fraction: float) -> float:
    """Solve feed >= product*(1 + carbonate_ratio) + dissolved_fraction*feed."""
    if product_slpm <= 0:
        return 0.0
    if dissolved_fraction >= 1.0:
        return np.inf
    return product_slpm * (1.0 + carbonate_ratio) / (1.0 - dissolved_fraction)

def deployment_operating_hours(window_h: float, cycle_h: float, downtime_h: float) -> Tuple[float, int]:
    """Count replacements only when a new stack operates before the horizon."""
    if window_h <= 0.0:
        return 0.0, 0
    if cycle_h <= 0.0 or downtime_h < 0.0:
        raise ValueError("Cycle life must be positive and downtime nonnegative.")
    blocks = int(np.floor(window_h / (cycle_h + downtime_h)))
    remainder_h = max(0.0, window_h - blocks * (cycle_h + downtime_h))
    operating_h = blocks * cycle_h + min(cycle_h, remainder_h)
    replacements = max(0, int(np.ceil(operating_h / cycle_h - 1e-12)) - 1)
    return operating_h, replacements

def to_m2(area_value: float, area_unit: str) -> float:
    return area_value * 1e-4 if area_unit == "cm²" else area_value

def to_A_per_m2(j_value: float, j_unit: str) -> float:
    if j_unit == "mA/cm²": return j_value * 10.0
    if j_unit == "A/cm²":  return j_value * 1e4
    return j_value

def fe_to_frac(fe_pct: float) -> float:
    return max(0.0, min(1.0, (fe_pct or 0.0) / 100.0))

def amps(area_m2: float, j_A_m2: float) -> float:
    return area_m2 * j_A_m2

def prod_mol_s(I: float, fe_frac: float, ne_per_mol: int) -> float:
    return (I * fe_frac) / (max(ne_per_mol, EPS) * F)

def mol_s_to_slpm(n_dot: float, molar_volume_L: float) -> float:
    return n_dot * molar_volume_L * 60.0

def slpm_to_mol_s(flow_slpm: float, molar_volume_L: float) -> float:
    return flow_slpm / (molar_volume_L * 60.0 if molar_volume_L > 0 else np.inf)

def slpm_to_display(flow_slpm: float) -> float:
    """Convert an internal SLPM value to the selected display unit."""
    return flow_slpm * GAS_FLOW_SCALE

def display_to_slpm(flow_display: float) -> float:
    """Convert a user-facing SLPM/SCCM value back to internal SLPM."""
    return flow_display / GAS_FLOW_SCALE

def format_gas_flow(flow_slpm: float) -> str:
    """Format an internal SLPM value in the selected display unit."""
    decimals = 3 if GAS_FLOW_UNIT == "SCCM" else 6
    return f"{slpm_to_display(flow_slpm):,.{decimals}f}"


def liquid_rate_to_display(kg_h: float, L_h: Optional[float], unit: Optional[str] = None) -> float:
    """Convert internal condensed-product rates to the selected display unit."""
    chosen = unit or LIQUID_FLOW_UNIT
    kg_h = float(kg_h or 0.0)
    L_h_value = float(L_h or 0.0)
    if chosen == "kg/h":
        return kg_h
    if chosen == "g/h":
        return kg_h * 1e3
    if chosen == "mg/h":
        return kg_h * 1e6
    if chosen == "L/h":
        return L_h_value
    if chosen == "mL/h":
        return L_h_value * 1e3
    if chosen == "µL/min":
        return L_h_value * 1e6 / 60.0
    raise ValueError(f"Unsupported liquid rate unit: {chosen}")

def format_liquid_rate(kg_h: float, L_h: Optional[float]) -> str:
    value = liquid_rate_to_display(kg_h, L_h)
    if abs(value) >= 1000:
        return f"{value:,.1f}"
    if abs(value) >= 10:
        return f"{value:,.2f}"
    return f"{value:,.4f}"

def make_sankey_figure(
    labels: List[str],
    source: List[int],
    target: List[int],
    values_slpm: List[float],
    node_colors: List[str],
    link_colors: List[str],
    title: str,
    height: int = 540,
) -> go.Figure:
    """Create a high-contrast carbon Sankey with readable text."""
    values_display = [slpm_to_display(max(0.0, float(v))) for v in values_slpm]
    fig = go.Figure(
        data=[
            go.Sankey(
                arrangement="snap",
                valueformat=".3f",
                valuesuffix=f" {GAS_FLOW_UNIT} CO₂-eq",
                textfont=dict(
                    family="Arial Black, Arial, Helvetica, sans-serif",
                    size=15,
                    color="black",
                ),
                node=dict(
                    label=labels,
                    color=node_colors,
                    pad=22,
                    thickness=22,
                    line=dict(color="#263238", width=0.8),
                    hovertemplate="%{label}<br>%{value:.3f} " + GAS_FLOW_UNIT + " CO₂-eq<extra></extra>",
                ),
                link=dict(
                    source=source,
                    target=target,
                    value=values_display,
                    color=link_colors,
                    hovertemplate="%{source.label} → %{target.label}<br>%{value:.3f} " + GAS_FLOW_UNIT + " CO₂-eq<extra></extra>",
                ),
            )
        ]
    )
    fig.update_layout(
        title=dict(text=title, x=0.01, xanchor="left", font=dict(family="Arial Black, Arial, Helvetica, sans-serif", size=18, color="black")),
        font=dict(family="Arial Black, Arial, Helvetica, sans-serif", size=15, color="black"),
        paper_bgcolor="#FFFFFF",
        plot_bgcolor="#FFFFFF",
        hoverlabel=dict(bgcolor="#FFFFFF", bordercolor="black", font=dict(family="Arial Black, Arial, Helvetica, sans-serif", size=13, color="black")),
        height=height,
        margin=dict(l=18, r=18, t=70, b=18),
    )
    fig.update_traces(
        textfont=dict(
            family="Arial Black, Arial, Helvetica, sans-serif",
            size=15,
            color="black",
        ),
        selector=dict(type="sankey"),
    )
    return fig

def gas_flow_number_input(
    base_label: str,
    default_slpm: float,
    step_slpm: float,
    key: str,
) -> float:
    """Create a gas-flow input that follows the global gas-unit dropdown."""
    if key not in st.session_state:
        st.session_state[key] = slpm_to_display(default_slpm)
    return st.number_input(
        f"{base_label} ({GAS_FLOW_UNIT})",
        min_value=0.0,
        step=slpm_to_display(step_slpm),
        format="%.3f" if GAS_FLOW_UNIT == "SCCM" else "%.6f",
        key=key,
    )

def water_vapor_pressure_kpa(temperature_C: float) -> float:
    """Approximate saturation vapor pressure of water from −20 to 150 °C."""
    T = min(150.0, max(-20.0, float(temperature_C)))
    if T < 1.0:
        # Buck-type expression, suitable for sub-ambient temperatures.
        return 0.61115 * np.exp((23.036 - T / 333.7) * T / (279.82 + T))
    if T <= 99.0:
        A, B, C = 8.07131, 1730.63, 233.426
    else:
        A, B, C = 8.14019, 1810.94, 244.485
    p_mmHg = 10 ** (A - B / (C + T))
    return p_mmHg * 0.133322368

def standard_dry_to_actual_wet_lpm(
    flow_slpm: float,
    temperature_C: float,
    pressure_bar_abs: float,
    relative_humidity_pct: float,
) -> Tuple[float, float, Optional[str]]:
    """Convert standard dry-gas flow to actual wet L/min at T, P, and RH.

    Returns (actual wet L/min, water vapor vol%, optional warning).
    """
    if flow_slpm <= EPS:
        return 0.0, 0.0, None

    T_K = float(temperature_C) + 273.15
    P_total_Pa = max(float(pressure_bar_abs), EPS) * 1e5
    p_sat_kPa = water_vapor_pressure_kpa(temperature_C)
    p_h2o_Pa = max(0.0, min(1.0, relative_humidity_pct / 100.0)) * p_sat_kPa * 1000.0

    warning = None
    if p_h2o_Pa >= 0.95 * P_total_Pa:
        p_h2o_Pa = 0.95 * P_total_Pa
        warning = "Water-vapor pressure approached total pressure; RH contribution was capped for numerical stability."

    P_dry_Pa = max(P_total_Pa - p_h2o_Pa, EPS)
    n_dry_mol_s = slpm_to_mol_s(flow_slpm, mv_L_per_mol)
    actual_m3_s = n_dry_mol_s * R * T_K / P_dry_Pa
    actual_L_min = actual_m3_s * 1000.0 * 60.0
    water_vol_pct = 100.0 * p_h2o_Pa / P_total_Pa
    return actual_L_min, water_vol_pct, warning

def product_specific_energy_rows(
    core: Dict[str, float],
    fe_map_pct: Dict[str, float],
    V_cell: float,
) -> pd.DataFrame:
    """Build product-level production and electrical-energy metrics."""
    I_total = core.get("I_total_A", 0.0)
    power_W = I_total * V_cell
    rows = []

    for p in PRODUCT_LIST:
        fe_frac = fe_to_frac(fe_map_pct.get(p, 0.0))
        if fe_frac <= EPS:
            continue

        props = PRODUCT_MAP[p]
        n_e = props["nₑ⁻ to product"]
        MW_kg_mol = props["MW (g/mol)"] / 1000.0
        n_p = core.get(f"{p}_mol_s", 0.0)
        mass_kg_h = n_p * MW_kg_mol * 3600.0

        sec_kWh_kg = (
            n_e * F * V_cell / (fe_frac * MW_kg_mol * 3.6e6)
            if MW_kg_mol > EPS and mass_kg_h > EPS and V_cell > EPS else np.nan
        )
        thermo_eff_pct = (
            100.0 * fe_frac * props["E0 (V) [display]"] / V_cell
            if power_W > EPS and pd.notna(props["E0 (V) [display]"]) else np.nan
        )

        lhv = props["LHV (MJ/kg)"]
        hhv = props["HHV (MJ/kg)"]
        mass_kg_s = mass_kg_h / 3600.0
        lhv_contribution = (100.0 * mass_kg_s * lhv * 1e6 / power_W) if power_W > EPS and pd.notna(lhv) else np.nan
        hhv_contribution = (100.0 * mass_kg_s * hhv * 1e6 / power_W) if power_W > EPS and pd.notna(hhv) else np.nan

        if props["Phase"].lower() == "gas":
            display_rate = f"{format_gas_flow(core.get(f'{p}_slpm', 0.0))} {GAS_FLOW_UNIT}"
        else:
            rho = props["ρ_liq (kg/L)"]
            liquid_L_h = mass_kg_h / rho if pd.notna(rho) and rho > EPS else 0.0
            display_rate = f"{format_liquid_rate(mass_kg_h, liquid_L_h)} {LIQUID_FLOW_UNIT}"

        rows.append({
            "Product": product_label(p),
            "FE (%)": 100.0 * fe_frac,
            "Displayed production rate": display_rate,
            "Production (kg/h)": mass_kg_h,
            "Specific electricity (kWh/kg)": sec_kWh_kg,
            "Thermodynamic efficiency contribution (%)": thermo_eff_pct,
            "LHV efficiency contribution (%)": lhv_contribution,
            "HHV efficiency contribution (%)": hhv_contribution,
        })

    return pd.DataFrame(rows)

def first_positive_minimum(candidates: Dict[str, float]) -> Tuple[str, float]:
    valid = {k: v for k, v in candidates.items() if np.isfinite(v) and v > EPS}
    if not valid:
        return "No active replacement trigger", np.inf
    trigger = min(valid, key=valid.get)
    return trigger, valid[trigger]

def trapezoid_integral(y: np.ndarray, x: np.ndarray) -> float:
    """NumPy-version-compatible trapezoidal integration."""
    if hasattr(np, "trapezoid"):
        return float(np.trapezoid(y, x))
    return float(np.trapz(y, x))

def mflow_to_mass_and_vol(n_mol_s: float, MW_g_mol: float, rho_liq_kg_L: Optional[float]) -> Tuple[float, Optional[float]]:
    kg_h = n_mol_s * MW_g_mol * 3600.0 / 1000.0
    if rho_liq_kg_L is None or rho_liq_kg_L <= 0:
        return kg_h, None
    L_h = kg_h / rho_liq_kg_L
    return kg_h, L_h

def total_power_watts(I: float, V: float, n_units: int) -> float:
    return I * V * max(1, n_units)


def validate_fe_distribution(fe_map_pct: Dict[str, float]) -> None:
    """Reject invalid charge allocations instead of silently normalizing them."""
    unknown = set(fe_map_pct) - set(PRODUCT_LIST)
    if unknown:
        raise ValueError("Unknown product(s): " + ", ".join(sorted(unknown)))
    values = [float(value) for value in fe_map_pct.values()]
    if any(not np.isfinite(value) or value < 0.0 or value > 100.0 for value in values):
        raise ValueError("Every Faradaic efficiency must be finite and between 0 and 100%.")
    if sum(values) > 100.0 + 1e-9:
        raise ValueError(f"Faradaic efficiencies sum to {sum(values):.2f}%. Reduce the total to 100% or less.")


def product_rate_to_mol_s(product: str, rate: float, unit: str, molar_vol_L: float) -> float:
    """Convert a target product rate; liquid volumes are pure-product equivalents."""
    if product not in PRODUCT_MAP or not np.isfinite(rate) or rate < 0:
        raise ValueError("Choose a known product and a finite, nonnegative production rate.")
    props = PRODUCT_MAP[product]
    if unit == "mol/h":
        return rate / 3600.0
    if unit == "mmol/h":
        return rate / 3.6e6
    if unit in {"mg/h", "g/h", "kg/h"}:
        grams_per_hour = rate * {"mg/h": 1e-3, "g/h": 1.0, "kg/h": 1e3}[unit]
        return grams_per_hour / props["MW (g/mol)"] / 3600.0
    if unit in {"SCCM", "SLPM"} and props["Phase"] == "gas":
        if not np.isfinite(molar_vol_L) or molar_vol_L <= 0:
            raise ValueError("Gas molar volume must be positive.")
        return slpm_to_mol_s(rate / 1000.0 if unit == "SCCM" else rate, molar_vol_L)
    if unit in {"µL/min", "mL/h", "L/h"} and props["Phase"] == "liquid":
        liters_per_hour = rate * {"µL/min": 60e-6, "mL/h": 1e-3, "L/h": 1.0}[unit]
        density = props["ρ_liq (kg/L)"]
        if not np.isfinite(density) or density <= 0:
            raise ValueError("A positive pure-product density is required for volume-based sizing.")
        return liters_per_hour * density * 1000.0 / props["MW (g/mol)"] / 3600.0
    raise ValueError(f"Unsupported production-rate unit {unit!r} for {product}.")


def size_from_product_rate(product: str, target_mol_s: float, j_A_m2: float,
                           fe_map_pct: Dict[str, float], n_units: int) -> Dict[str, float]:
    """Invert Faraday's law for a target product rate at a prescribed FE and j."""
    validate_fe_distribution(fe_map_pct)
    if product not in PRODUCT_MAP:
        raise ValueError("Choose a known product.")
    if not np.isfinite(target_mol_s) or target_mol_s <= 0:
        raise ValueError("Target production must be positive.")
    if not np.isfinite(j_A_m2) or j_A_m2 <= 0:
        raise ValueError("Current density must be positive for electrode sizing.")
    if not np.isfinite(n_units) or n_units < 1 or int(n_units) != n_units:
        raise ValueError("The number of cells must be a positive integer.")
    fe = float(fe_map_pct.get(product, 0.0)) / 100.0
    if fe <= 0:
        raise ValueError("The selected product must have a positive Faradaic efficiency.")
    summed_current = target_mol_s * PRODUCT_MAP[product]["nₑ⁻ to product"] * F / fe
    area_total_m2 = summed_current / j_A_m2
    return {"I_total_A": summed_current, "I_unit_A": summed_current / n_units,
            "area_total_m2": area_total_m2, "area_per_cell_cm2": area_total_m2 * 1e4 / n_units}


def apply_co2_supply_cap(grid: pd.DataFrame, cap: float, co2_min_column: str,
                         selected_stoich: float) -> pd.DataFrame:
    """Screen every grid row against an upper gross-feed cap in matching flow units.

    For positive product carbon C, feed=C/U=C*S. Thus U>=C/cap and S<=cap/C.
    The calculation uses the ideal product-forming balance; carbon losses can
    increase feed demand and are handled separately in Carbon & Energy.
    """
    if not np.isfinite(cap) or cap < 0 or not np.isfinite(selected_stoich) or selected_stoich < 1:
        raise ValueError("Supply cap must be nonnegative and feed stoichiometry must be at least one.")
    out = grid.copy()
    demand = pd.to_numeric(out[co2_min_column], errors="raise").astype(float)
    if (demand < 0).any() or not np.isfinite(demand).all():
        raise ValueError("Product-forming CO₂ requirements must be finite and nonnegative.")
    positive = demand > EPS
    out["Required CO₂ inlet at selected S"] = demand * selected_stoich
    out["Feasible at selected S"] = out["Required CO₂ inlet at selected S"] <= cap + EPS
    out["Feasible at some utilization"] = demand <= cap + EPS
    out["Minimum required utilization (%)"] = np.nan
    out["Maximum allowed S"] = np.inf
    if cap > 0:
        out.loc[positive, "Minimum required utilization (%)"] = 100.0 * demand[positive] / cap
    else:
        out.loc[positive, "Minimum required utilization (%)"] = np.inf
    out.loc[positive, "Maximum allowed S"] = cap / demand[positive]
    return out

class TabValidationError(Exception):
    """Stop an invalid tab's calculations without stopping the dashboard."""


@contextmanager
def tab_validation_scope():
    """Leave validation feedback and inputs visible; render subsequent tabs."""
    try:
        yield
    except TabValidationError:
        pass


# ---------- UI helpers for synchronized FE inputs ----------
FE_SYNC_SECTIONS = ["calc", "cb", "sz", "u", "axs"]

def _global_fe_key(product: str) -> str:
    return f"shared_fe_{product}"

def _section_fe_key(section_key: str, product: str) -> str:
    return f"{section_key}_fe_{product}"

def initialize_shared_fe_state() -> None:
    """Initialize one system FE state and mirror it into each tab's widgets."""
    for product in PRODUCT_LIST:
        global_key = _global_fe_key(product)
        if global_key not in st.session_state:
            recovered_value = None
            for section in FE_SYNC_SECTIONS:
                candidate_key = _section_fe_key(section, product)
                if candidate_key in st.session_state:
                    recovered_value = float(st.session_state[candidate_key])
                    break
            st.session_state[global_key] = (90.0 if product == "CO" else 0.0) if recovered_value is None else recovered_value
        for section in FE_SYNC_SECTIONS:
            widget_key = _section_fe_key(section, product)
            st.session_state[widget_key] = float(st.session_state[global_key])

def sync_fe_from_tab(section_key: str, product: str) -> None:
    """Propagate an FE edit from any tab to every other FE grid."""
    source_key = _section_fe_key(section_key, product)
    value = float(st.session_state[source_key])
    st.session_state[_global_fe_key(product)] = value
    for section in FE_SYNC_SECTIONS:
        st.session_state[_section_fe_key(section, product)] = value
    if st.session_state.get("dur_product") == product:
        st.session_state["dur_FE0"] = value

def sync_durability_fe_to_system() -> None:
    product = st.session_state.get("dur_product", PRODUCT_LIST[0])
    value = float(st.session_state.get("dur_FE0", st.session_state[_global_fe_key(product)]))
    st.session_state[_global_fe_key(product)] = value
    for section in FE_SYNC_SECTIONS:
        st.session_state[_section_fe_key(section, product)] = value

def load_durability_fe_for_product() -> None:
    product = st.session_state.get("dur_product", PRODUCT_LIST[0])
    st.session_state["dur_FE0"] = float(st.session_state[_global_fe_key(product)])

initialize_shared_fe_state()

# ---------- Shared Advanced-mode operating point ----------
# Canonical values are independent of widget keys, which Streamlit may remove
# when a mode or conditional widget is hidden. All mutation runs before widgets
# are created: in initialization or in an on_change / on_click callback.
OPERATING_WIDGETS = {
    "area_m2": {
        "calc": ("calc_area", "calc_area_unit", "cm²"),
        "cb": ("cb_area", "cb_area_unit", "cm²"),
        "u": ("u_area", None, "cm²"),
        "dur": ("dur_area", None, "cm²"),
    },
    "j_A_m2": {
        "calc": ("calc_j", "calc_j_unit", "mA/cm²"),
        "cb": ("cb_j", "cb_j_unit", "mA/cm²"),
        "sz": ("sz_j", "sz_j_unit", "mA/cm²"),
        "u": ("u_j", None, "mA/cm²"),
        "axs": ("axs_j", "axs_j_unit", "mA/cm²"),
        "dur": ("dur_j", None, "mA/cm²"),
    },
    "V": {section: (f"{section}_V", None, "V")
          for section in ("calc", "cb", "sz", "u", "axs")},
    "S": {section: (f"{section}_S", None, "S")
          for section in ("calc", "cb", "sz", "axs")},
}
OPERATING_WIDGETS["V"]["dur"] = ("dur_V0", None, "V")
OPERATING_DEFAULTS = {"area_m2": 0.01, "j_A_m2": 2000.0, "V": 3.2, "S": 2.0}


def _operating_scale(quantity: str, unit: str) -> float:
    """Multiply a display value by this factor to obtain the canonical value."""
    if quantity == "area_m2":
        return {"cm²": 1e-4, "m²": 1.0}[unit]
    if quantity == "j_A_m2":
        return {"mA/cm²": 10.0, "A/cm²": 1e4, "A/m²": 1.0}[unit]
    return 1.0


def _mirror_operating_quantity(quantity: str) -> None:
    value = float(st.session_state[f"shared_op_{quantity}"])
    for section, (widget_key, unit_key, default_unit) in OPERATING_WIDGETS[quantity].items():
        unit = st.session_state.get(unit_key, default_unit) if unit_key else default_unit
        st.session_state[widget_key] = value / _operating_scale(quantity, unit)


def initialize_shared_operating_state() -> None:
    """Recover an existing Calculator setting first, then establish one baseline."""
    for quantity, sections in OPERATING_WIDGETS.items():
        for section, (_, unit_key, default_unit) in sections.items():
            if unit_key:
                saved_unit_key = f"shared_op_unit_{section}_{quantity}"
                if unit_key not in st.session_state:
                    st.session_state[unit_key] = st.session_state.get(saved_unit_key, default_unit)
                st.session_state[saved_unit_key] = st.session_state[unit_key]
        shared_key = f"shared_op_{quantity}"
        if shared_key not in st.session_state:
            value = OPERATING_DEFAULTS[quantity]
            for widget_key, unit_key, default_unit in sections.values():
                if widget_key in st.session_state:
                    unit = st.session_state.get(unit_key, default_unit) if unit_key else default_unit
                    value = float(st.session_state[widget_key]) * _operating_scale(quantity, unit)
                    break
            st.session_state[shared_key] = value
        _mirror_operating_quantity(quantity)


def sync_operating_from_tab(section: str, quantity: str) -> None:
    """A numerical edit changes the physical operating point in every linked tab."""
    widget_key, unit_key, default_unit = OPERATING_WIDGETS[quantity][section]
    unit = st.session_state.get(unit_key, default_unit) if unit_key else default_unit
    st.session_state[f"shared_op_{quantity}"] = (
        float(st.session_state[widget_key]) * _operating_scale(quantity, unit)
    )
    _mirror_operating_quantity(quantity)


def change_operating_unit(section: str, quantity: str) -> None:
    """A unit edit changes display values while preserving the physical point."""
    _, unit_key, _ = OPERATING_WIDGETS[quantity][section]
    st.session_state[f"shared_op_unit_{section}_{quantity}"] = st.session_state[unit_key]
    _mirror_operating_quantity(quantity)


def operating_input_step(section: str, quantity: str, default_step: float) -> float:
    _, unit_key, default_unit = OPERATING_WIDGETS[quantity][section]
    unit = st.session_state.get(unit_key, default_unit) if unit_key else default_unit
    return default_step * _operating_scale(quantity, default_unit) / _operating_scale(quantity, unit)


def copy_simple_to_advanced(molar_volume_L: float, n_cells: int) -> None:
    """Explicitly replace the Advanced baseline with the current Simple scenario.

    Switching modes alone never replaces a multi-product FE distribution.
    This is a button callback; do not call it after rendering Advanced widgets.
    """
    product = st.session_state.get("Simple_product", "CO")
    product_fe = float(st.session_state.get("Simple_product_fe", 90.0))
    h2_fe = float(st.session_state.get("Simple_h2_fe", 5.0))
    utilization = float(st.session_state.get("Simple_utilization", 50.0)) / 100.0
    j_A_m2 = float(st.session_state.get("Simple_j", 200.0)) * 10.0
    voltage = float(st.session_state.get("Simple_voltage", 3.2))
    if (product_fe + h2_fe > 100.0 + 1e-9 or product_fe <= 0.0
            or not 0.0 < utilization <= 1.0 or j_A_m2 <= 0.0):
        st.session_state["simple_copy_status"] = "Enter a valid FE split, positive current density, and utilization before copying."
        return
    if st.session_state.get("Simple_task", "production") == "sizing":
        inlet_slpm = display_to_slpm(float(st.session_state.get("Simple_co2_inlet", slpm_to_display(0.1))))
        prop = PRODUCT_MAP[product]
        carbon_per_electron = (product_fe / 100.0) * prop["co2_per_mol"] / prop["nₑ⁻ to product"]
        if inlet_slpm <= 0.0 or carbon_per_electron <= 0.0:
            st.session_state["simple_copy_status"] = "Enter a positive CO₂ inlet and carbon-product FE before copying."
            return
        total_current_A = slpm_to_mol_s(inlet_slpm * utilization, molar_volume_L) * F / carbon_per_electron
        area_m2 = total_current_A / j_A_m2 / max(int(n_cells), 1)
        st.session_state["sz_inlet"] = slpm_to_display(inlet_slpm)
    elif st.session_state.get("Simple_task") == "target":
        fe_map = {p: (product_fe if p == product else h2_fe if p == "H₂" else 0.0) for p in PRODUCT_LIST}
        try:
            mol_s = product_rate_to_mol_s(product, float(st.session_state.get("Simple_target_rate", 1.0)),
                                        st.session_state.get("Simple_target_unit", "kg/h"), molar_volume_L)
            sizing = size_from_product_rate(product, mol_s, j_A_m2, fe_map, int(n_cells))
        except ValueError as exc:
            st.session_state["simple_copy_status"] = str(exc)
            return
        area_m2 = sizing["area_per_cell_cm2"] * 1e-4
    else:
        area_m2 = float(st.session_state.get("Simple_area", 100.0)) * 1e-4
        if area_m2 <= 0.0:
            st.session_state["simple_copy_status"] = "Enter a positive electrode area before copying."
            return
    for quantity, value in {"area_m2": area_m2, "j_A_m2": j_A_m2,
                            "V": voltage, "S": 1.0 / utilization}.items():
        st.session_state[f"shared_op_{quantity}"] = value
        _mirror_operating_quantity(quantity)
    for p in PRODUCT_LIST:
        value = product_fe if p == product else h2_fe if p == "H₂" else 0.0
        st.session_state[_global_fe_key(p)] = value
        for section in FE_SYNC_SECTIONS:
            st.session_state[_section_fe_key(section, p)] = value
    if "dur_product" in st.session_state:
        st.session_state["dur_FE0"] = float(st.session_state[_global_fe_key(st.session_state["dur_product"])])
    st.session_state["gs_units"] = int(n_cells)
    st.session_state["gs_stack"] = int(n_cells) > 1
    st.session_state["calc_mode"] = "stoich"
    st.session_state["cb_feed_mode"] = "stoich"
    st.session_state["simple_copy_status"] = "Simple inputs copied to Advanced, including the selected carbon product and H₂ FE split."


initialize_shared_operating_state()

def fe_grid_inputs(
    section_key: str,
    products: List[str],
    default_map: Optional[Dict[str, float]] = None,
    title: str = "Faradaic Efficiencies (%, sum ≤ 100)",
    per_row: int = 3
) -> Dict[str, float]:
    st.markdown(f"#### {title}")
    # st.caption("Shared system FE: changing a value here updates the same product FE in every analysis tab.")
    fe_map: Dict[str, float] = {}
    for i in range(0, len(products), per_row):
        row = products[i:i+per_row]
        cols = st.columns(len(row), gap="small")
        st.markdown('<div class="fe-grid">', unsafe_allow_html=True)
        for c, product in enumerate(row):
            with cols[c]:
                widget_key = _section_fe_key(section_key, product)
                fe_map[product] = st.number_input(
                    f"{product_label(product)} FE (%)",
                    min_value=0.0, max_value=100.0,
                    step=1.0,
                    key=widget_key,
                    on_change=sync_fe_from_tab,
                    args=(section_key, product),
                )
        st.markdown("</div>", unsafe_allow_html=True)
    try:
        validate_fe_distribution(fe_map)
    except ValueError as exc:
        st.error(str(exc))
        raise TabValidationError()
    return fe_map

# -------------------- Core calculators (multi-product, gas vs liquid) --------------------
@dataclass
class ElectrolyzerInputs:
    area_value: float
    area_unit: str
    j_value: float
    j_unit: str
    V_cell: float
    fe_map_pct: Dict[str, float]
    n_units: int
    molar_vol_L: float

def compute_core_products(inp: ElectrolyzerInputs) -> Dict[str, float]:
    validate_fe_distribution(inp.fe_map_pct)
    if any(not np.isfinite(value) or value < 0 for value in (inp.area_value, inp.j_value, inp.V_cell)):
        raise ValueError("Area, current density, and voltage must be finite and nonnegative.")
    if not np.isfinite(inp.n_units) or inp.n_units < 1 or int(inp.n_units) != inp.n_units:
        raise ValueError("The number of cells must be a positive integer.")
    if not np.isfinite(inp.molar_vol_L) or inp.molar_vol_L <= 0:
        raise ValueError("Gas molar volume must be positive.")
    A_m2 = to_m2(inp.area_value, inp.area_unit)
    j_A_m2 = to_A_per_m2(inp.j_value, inp.j_unit)
    I_unit = amps(A_m2, j_A_m2)
    I_total = I_unit * max(1, inp.n_units)

    co2_min_mol_s = 0.0
    out: Dict[str, float] = {}
    gas_total_slpm = 0.0

    for p in PRODUCT_LIST:
        fe_frac = fe_to_frac(inp.fe_map_pct.get(p, 0.0))
        n_e = PRODUCT_MAP[p]["nₑ⁻ to product"]
        # I count carbon atoms here. one mol ethylene converts 2 mol CO2
        co2_per = PRODUCT_MAP[p]["co2_per_mol"]
        phase = PRODUCT_MAP[p]["Phase"].lower()

        n_p = prod_mol_s(I_total, fe_frac, n_e)  # mol/s
        out[f"{p}_mol_s"] = n_p

        if phase == "gas":
            slpm = mol_s_to_slpm(n_p, inp.molar_vol_L)
            out[f"{p}_slpm"] = slpm
            gas_total_slpm += slpm
        else:
            out[f"{p}_slpm"] = 0.0

        co2_min_mol_s += n_p * co2_per

    out["Gas_products_total_SLPM"] = gas_total_slpm
    out["CO2_min_slpm"] = mol_s_to_slpm(co2_min_mol_s, inp.molar_vol_L)
    out["I_unit_A"] = I_unit
    out["I_total_A"] = I_total
    return out

def build_sensitivity_table_S(core: Dict[str, float], S_min: float, S_max: float, S_step: float) -> pd.DataFrame:
    co2_min_slpm = core["CO2_min_slpm"]
    gas_prod_slpm = {p: core.get(f"{p}_slpm", 0.0) for p in GASES}
    gas_prod_total_slpm = sum(gas_prod_slpm.values())

    S_vals = np.arange(S_min, S_max + 1e-9, S_step)
    rows = []
    for S in S_vals:
        S = max(1.0, float(S))
        util = 1.0 / S
        co2_in_slpm = S * co2_min_slpm
        co2_out_slpm = co2_in_slpm - co2_min_slpm
        gas_total_out_slpm = co2_out_slpm + gas_prod_total_slpm
        divisor = gas_total_out_slpm if gas_total_out_slpm > EPS else np.nan

        row = {
            "Stoich S (inlet/min)": S,
            "CO2 Utilization (frac)": util,
            f"CO2 Inlet ({GAS_FLOW_UNIT})": slpm_to_display(co2_in_slpm),
            f"CO2 Outlet ({GAS_FLOW_UNIT})": slpm_to_display(co2_out_slpm),
            f"Gas Total Outlet ({GAS_FLOW_UNIT})": slpm_to_display(gas_total_out_slpm),
            "CO2 vol%": 100 * co2_out_slpm / divisor,
        }
        for p in GASES:
            row[f"{p} ({GAS_FLOW_UNIT})"] = slpm_to_display(gas_prod_slpm[p])
            row[f"{p} vol%"] = 100 * gas_prod_slpm[p] / divisor
        rows.append(row)
    return pd.DataFrame(rows)

def build_sensitivity_table_U(core: Dict[str, float], Umin_pct: float, Umax_pct: float, Ustep_pct: float) -> pd.DataFrame:
    co2_min_slpm = core["CO2_min_slpm"]
    gas_prod_slpm = {p: core.get(f"{p}_slpm", 0.0) for p in GASES}
    gas_prod_total_slpm = sum(gas_prod_slpm.values())

    U_vals_pct = np.arange(Umin_pct, Umax_pct + 1e-9, Ustep_pct)
    rows = []
    for U_pct in U_vals_pct:
        U = max(1e-6, min(1.0, U_pct / 100.0))
        S = 1.0 / U
        co2_in_slpm = S * co2_min_slpm
        co2_out_slpm = co2_in_slpm - co2_min_slpm
        gas_total_out_slpm = co2_out_slpm + gas_prod_total_slpm
        divisor = gas_total_out_slpm if gas_total_out_slpm > EPS else np.nan

        row = {
            "Utilization (%)": U_pct,
            "Stoich S (inlet/min)": S,
            f"CO2 Inlet ({GAS_FLOW_UNIT})": slpm_to_display(co2_in_slpm),
            f"CO2 Outlet ({GAS_FLOW_UNIT})": slpm_to_display(co2_out_slpm),
            f"Gas Total Outlet ({GAS_FLOW_UNIT})": slpm_to_display(gas_total_out_slpm),
            "CO2 vol%": 100 * co2_out_slpm / divisor,
        }
        for p in GASES:
            row[f"{p} ({GAS_FLOW_UNIT})"] = slpm_to_display(gas_prod_slpm[p])
            row[f"{p} vol%"] = 100 * gas_prod_slpm[p] / divisor
        rows.append(row)
    return pd.DataFrame(rows)


# -------------------- Materials cost per test --------------------
def cost_per_area_to_per_cm2(cost_value: float, cost_unit: str) -> float:
    """Convert a user-entered area-normalized material cost to $/cm²."""
    return float(cost_value) if cost_unit == "$/cm²" else float(cost_value) / 1e4


def make_cell_stack_figure(n_cells: int, active_area_cm2: float) -> go.Figure:
    """Create an exploded single-cell or stack-layer schematic with bipolar plates."""
    n_cells = max(1, int(n_cells))
    shown_cells = min(n_cells, 5)

    colors = {
        "End plate": "#B0BEC5",
        "Anode": "#F4A261",
        "Membrane": "#F6E58D",
        "Cathode": "#70A1D7",
        "Bipolar plate": "#7F8C8D",
    }

    fig = go.Figure()
    x = 0.25
    end_plate_w = 0.42
    bipolar_plate_w = 0.10
    layer_gap = 0.08
    layer_widths = {"Anode": 0.34, "Membrane": 0.18, "Cathode": 0.34}

    def add_layer(x0, width, color, text="", font_size=11):
        fig.add_shape(
            type="rect", x0=x0, x1=x0 + width, y0=1.05, y1=5.25,
            fillcolor=color, line=dict(color="#263238", width=1.2),
        )
        if text:
            fig.add_annotation(
                x=x0 + width / 2, y=3.15, text=text, showarrow=False,
                textangle=-90, font=dict(size=font_size, color="black"),
            )

    add_layer(x, end_plate_w, colors["End plate"], "End plate")
    x += end_plate_w + 0.15

    for cell_idx in range(shown_cells):
        for name in ("Anode", "Membrane", "Cathode"):
            width = layer_widths[name]
            add_layer(x, width, colors[name], name)
            x += width + layer_gap

        if cell_idx < shown_cells - 1:
            add_layer(x, bipolar_plate_w, colors["Bipolar plate"], "BP", font_size=10)
            x += bipolar_plate_w + layer_gap

    add_layer(x, end_plate_w, colors["End plate"], "End plate")
    x_end = x + end_plate_w

    if n_cells > shown_cells:
        subtitle = (
            f"Representative view: {shown_cells} of {n_cells} cells shown; "
            f"full stack contains {n_cells - 1} bipolar plates"
        )
    elif n_cells == 1:
        subtitle = "One anode + one membrane + one cathode; no bipolar plate required"
    else:
        subtitle = f"{n_cells} repeating cells with {n_cells - 1} thin bipolar plate(s) between cells"

    fig.add_annotation(
        x=(0.25 + x_end) / 2, y=5.72,
        text=f"{subtitle}<br>Active area per cell: {active_area_cm2:,.1f} cm²",
        showarrow=False, align="center",
        font=dict(size=13, color="black"),
    )

    legend_names = ["Anode", "Membrane", "Cathode"]
    if n_cells > 1:
        legend_names.append("Bipolar plate")
    legend_names.append("End plate")

    legend_x = 0.35
    for name in legend_names:
        fig.add_shape(
            type="rect", x0=legend_x, x1=legend_x + 0.22, y0=0.25, y1=0.55,
            fillcolor=colors[name], line=dict(color="#263238", width=0.8),
        )
        fig.add_annotation(
            x=legend_x + 0.28, y=0.40, text=name, showarrow=False, xanchor="left",
            font=dict(size=11, color="black"),
        )
        legend_x += 1.55 if name == "Bipolar plate" else 1.35

    fig.update_xaxes(visible=False, range=[0, max(x_end + 0.25, 6.8)], fixedrange=True)
    fig.update_yaxes(visible=False, range=[0, 6.15], fixedrange=True)
    fig.update_layout(
        title=dict(text="Exploded cell / stack material layers", x=0.02, xanchor="left", font=dict(size=17, color="black")),
        height=430,
        margin=dict(l=10, r=10, t=58, b=10),
        paper_bgcolor="white",
        plot_bgcolor="white",
        showlegend=False,
    )
    return fig

def render_cost_per_test() -> None:
    """Render a simple materials-cost allocation model in both UI modes."""
    st.subheader("Materials Cost per Electrolyzer Test")
    st.caption(
        "Estimate the anode, cathode, and membrane cost allocated to one test. "
        "The calculation is area-based and supports either a single cell or a repeated stack."
    )

    n_cells = int(n_units_global if use_stack_global else 1)

    st.markdown("### 1. Define the cell or stack")
    c1, c2, c3 = st.columns(3)
    with c1:
        tea_area_value = st.number_input(
            "Active area per cell",
            min_value=0.0,
            value=25.0,
            step=5.0,
            key="tea_area_value",
        )
        tea_area_unit = st.selectbox(
            "Area unit",
            options=["cm²", "m²"],
            index=0,
            key="tea_area_unit",
        )
    with c2:
        material_area_factor = st.number_input(
            "Purchased-area factor",
            min_value=1.0,
            value=1.0,
            step=0.05,
            key="tea_material_area_factor",
            help=(
                "Purchased or cut material area divided by active area. "
                "Use 1.00 when the priced area equals the active area; use a larger value for borders, seals, or cutting waste."
            ),
        )
    with c3:
        st.metric("Cells in test", f"{n_cells:,d}")
        st.metric("Bipolar plates", f"{max(n_cells - 1, 0):,d}")
        st.caption(
            "Change the cell/stack count in the sidebar. One anode, one cathode, and one membrane are counted per cell; bipolar plates are counted only between adjacent cells."
        )

    active_area_cm2 = tea_area_value if tea_area_unit == "cm²" else tea_area_value * 1e4
    purchased_area_cm2 = active_area_cm2 * material_area_factor
    total_active_area_cm2 = active_area_cm2 * n_cells

    st.plotly_chart(
        make_cell_stack_figure(n_cells, active_area_cm2),
        use_container_width=True,
        config={"displayModeBar": False, "responsive": True},
    )

    if n_cells > 1:
        st.caption(
            f"The full stack uses {n_cells - 1} bipolar plate(s). The schematic shows up to five cells."
        )
    else:
        st.caption("A single cell does not require an inter-cell bipolar plate.")

    st.markdown("### 2. Enter area-normalized material costs")
    anode_col, membrane_col, cathode_col = st.columns(3)

    with anode_col:
        st.markdown("#### Anode")
        anode_cost = st.number_input(
            "Anode cost",
            min_value=0.0,
            value=0.0,
            step=0.01,
            key="tea_anode_cost",
        )
        anode_cost_unit = st.selectbox(
            "Anode cost basis",
            options=["$/cm²", "$/m²"],
            index=0,
            key="tea_anode_cost_unit",
        )
        anode_reuse = st.number_input(
            "Tests per anode",
            min_value=1,
            value=1,
            step=1,
            key="tea_anode_reuse",
            help="Use 1 for a single-use anode. Larger values prorate the purchase cost across repeated tests.",
        )

    with membrane_col:
        st.markdown("#### Membrane")
        membrane_cost = st.number_input(
            "Membrane cost",
            min_value=0.0,
            value=0.0,
            step=0.01,
            key="tea_membrane_cost",
        )
        membrane_cost_unit = st.selectbox(
            "Membrane cost basis",
            options=["$/cm²", "$/m²"],
            index=1,
            key="tea_membrane_cost_unit",
        )
        membrane_reuse = st.number_input(
            "Tests per membrane",
            min_value=1,
            value=1,
            step=1,
            key="tea_membrane_reuse",
            help="Use 1 when a fresh membrane is installed for every test.",
        )

    with cathode_col:
        st.markdown("#### Cathode")
        cathode_cost = st.number_input(
            "Cathode cost",
            min_value=0.0,
            value=0.0,
            step=0.01,
            key="tea_cathode_cost",
        )
        cathode_cost_unit = st.selectbox(
            "Cathode cost basis",
            options=["$/cm²", "$/m²"],
            index=0,
            key="tea_cathode_cost_unit",
        )
        cathode_reuse = st.number_input(
            "Tests per cathode",
            min_value=1,
            value=1,
            step=1,
            key="tea_cathode_reuse",
            help="Use 1 for a single-use cathode. Larger values prorate the purchase cost across repeated tests.",
        )

    bipolar_count = max(n_cells - 1, 0)
    bipolar_cost = 0.0
    bipolar_cost_unit = "$/m²"
    bipolar_reuse = 1
    if bipolar_count > 0:
        st.markdown("#### Bipolar plates")
        bp1, bp2, bp3 = st.columns(3)
        with bp1:
            bipolar_cost = st.number_input(
                "Bipolar plate cost",
                min_value=0.0,
                value=0.0,
                step=0.01,
                key="tea_bipolar_cost",
            )
        with bp2:
            bipolar_cost_unit = st.selectbox(
                "Bipolar plate cost basis",
                options=["$/cm²", "$/m²"],
                index=1,
                key="tea_bipolar_cost_unit",
            )
        with bp3:
            bipolar_reuse = st.number_input(
                "Tests per bipolar plate",
                min_value=1,
                value=1,
                step=1,
                key="tea_bipolar_reuse",
                help="Enter the number of tests over which the bipolar-plate purchase cost should be allocated.",
            )
        st.caption(f"This {n_cells}-cell stack uses {bipolar_count} thin bipolar plate(s).")

    with st.expander("Other per-test material costs", expanded=False):
        other_consumables = st.number_input(
            "Gaskets, electrolyte, tubing, fittings, sample vials, and other consumables ($/test)",
            min_value=0.0,
            value=0.0,
            step=1.0,
            key="tea_other_consumables",
        )
        st.caption(
            "Enter only costs consumed by one test. Durable pumps, flow controllers, potentiostats, and cell hardware are not included in this simple model."
        )

    anode_per_cm2 = cost_per_area_to_per_cm2(anode_cost, anode_cost_unit)
    membrane_per_cm2 = cost_per_area_to_per_cm2(membrane_cost, membrane_cost_unit)
    cathode_per_cm2 = cost_per_area_to_per_cm2(cathode_cost, cathode_cost_unit)
    bipolar_per_cm2 = cost_per_area_to_per_cm2(bipolar_cost, bipolar_cost_unit) if bipolar_count > 0 else 0.0

    component_inputs = [
        ("Anode", anode_cost, anode_cost_unit, anode_per_cm2, int(anode_reuse), n_cells),
        ("Membrane", membrane_cost, membrane_cost_unit, membrane_per_cm2, int(membrane_reuse), n_cells),
        ("Cathode", cathode_cost, cathode_cost_unit, cathode_per_cm2, int(cathode_reuse), n_cells),
    ]
    if bipolar_count > 0:
        component_inputs.append(
            ("Bipolar plate", bipolar_cost, bipolar_cost_unit, bipolar_per_cm2, int(bipolar_reuse), bipolar_count)
        )

    rows = []
    for component, entered_cost, entered_unit, cost_per_cm2, reuse_count, item_count in component_inputs:
        purchase_cost_per_item = purchased_area_cm2 * cost_per_cm2
        full_stack_purchase_cost = purchase_cost_per_item * item_count
        allocated_cost = full_stack_purchase_cost / max(reuse_count, 1)
        rows.append({
            "Component": component,
            "Entered cost": entered_cost,
            "Entered basis": entered_unit,
            "Cost ($/cm²)": cost_per_cm2,
            "Purchased area per item (cm²)": purchased_area_cm2,
            "Items in test": item_count,
            "Full purchase cost ($)": full_stack_purchase_cost,
            "Tests per item": reuse_count,
            "Allocated cost per test ($)": allocated_cost,
        })

    rows.append({
        "Component": "Other consumables",
        "Entered cost": other_consumables,
        "Entered basis": "$/test",
        "Cost ($/cm²)": np.nan,
        "Purchased area per item (cm²)": np.nan,
        "Items in test": 1,
        "Full purchase cost ($)": other_consumables,
        "Tests per item": 1,
        "Allocated cost per test ($)": other_consumables,
    })

    cost_df = pd.DataFrame(rows)
    total_cost_per_test = float(cost_df["Allocated cost per test ($)"].sum())
    direct_stack_purchase = float(cost_df.loc[cost_df["Component"] != "Other consumables", "Full purchase cost ($)"].sum())
    cost_per_cell_test = total_cost_per_test / max(n_cells, 1)
    cost_per_active_cm2 = total_cost_per_test / total_active_area_cm2 if total_active_area_cm2 > EPS else np.nan
    cost_df["Share of test cost (%)"] = (
        100.0 * cost_df["Allocated cost per test ($)"] / total_cost_per_test
        if total_cost_per_test > EPS else np.nan
    )

    st.markdown("### 3. Materials-cost result")
    m1, m2, m3, m4 = st.columns(4)
    with m1:
        st.metric("Materials cost per test", f"${total_cost_per_test:,.2f}")
    with m2:
        st.metric("Cost per cell per test", f"${cost_per_cell_test:,.2f}")
    with m3:
        st.metric("Full new layer set", f"${direct_stack_purchase:,.2f}")
    with m4:
        st.metric("Cost / total active area",
                  f"${cost_per_active_cm2:,.4f}/cm²" if np.isfinite(cost_per_active_cm2) else "—")

    st.markdown(
        f"**Calculation basis:** {active_area_cm2:,.1f} cm² active area/cell · "
        f"{purchased_area_cm2:,.1f} cm² purchased area/component · {n_cells:,d} cell(s) · "
        f"{max(n_cells - 1, 0):,d} bipolar plate(s) · {total_active_area_cm2:,.1f} cm² total active area"
    )

    if total_cost_per_test > EPS:
        chart_df = cost_df.loc[cost_df["Allocated cost per test ($)"] > EPS].copy()
        cost_bar = alt.Chart(chart_df).mark_bar().encode(
            x=alt.X("Allocated cost per test ($):Q", title="Allocated cost per test ($)"),
            y=alt.Y("Component:N", sort="-x", title=None),
            tooltip=[
                "Component:N",
                alt.Tooltip("Allocated cost per test ($):Q", format="$,.2f"),
                alt.Tooltip("Share of test cost (%):Q", format=".1f"),
            ],
        ).properties(height=260, title="Per-test material cost breakdown")
        cost_text = alt.Chart(chart_df).mark_text(align="left", baseline="middle", dx=4).encode(
            x="Allocated cost per test ($):Q",
            y=alt.Y("Component:N", sort="-x"),
            text=alt.Text("Allocated cost per test ($):Q", format="$,.2f"),
        )
        st.altair_chart(cost_bar + cost_text, use_container_width=True)

        top_row = chart_df.loc[chart_df["Allocated cost per test ($)"].idxmax()]
        st.info(
            f"Largest current cost driver: **{top_row['Component']}** at "
            f"${top_row['Allocated cost per test ($)']:,.2f}/test "
            f"({top_row['Share of test cost (%)']:.1f}% of the modeled total)."
        )
    else:
        st.info("Enter at least one material or consumable cost to generate the cost breakdown.")

    with st.expander("View calculation table and equations", expanded=False):
        st.latex(r"A_{purchased}=A_{active}\,f_{area}")
        st.latex(r"C_{i,test}=\frac{N_i\,A_{purchased}\,p_i}{N_{reuse,i}}")
        st.latex(r"C_{test}=\sum_i C_{i,test}+C_{other}")
        st.dataframe(
            cost_df,
            hide_index=True,
            use_container_width=True,
            column_config={
                "Entered cost": st.column_config.NumberColumn(format="$%.4f"),
                "Cost ($/cm²)": st.column_config.NumberColumn(format="$%.6f"),
                "Purchased area per item (cm²)": st.column_config.NumberColumn(format="%.2f"),
                "Full purchase cost ($)": st.column_config.NumberColumn(format="$%.2f"),
                "Allocated cost per test ($)": st.column_config.NumberColumn(format="$%.2f"),
                "Share of test cost (%)": st.column_config.NumberColumn(format="%.1f%%"),
            },
        )
        st.download_button(
            "Download materials cost breakdown (CSV)",
            data=cost_df.to_csv(index=False).encode("utf-8"),
            file_name="cheese_materials_cost_per_test.csv",
            mime="text/csv",
            use_container_width=True,
            key="tea_download_cost_csv",
        )

    st.warning(
        "Scope: this is a screening-level materials cost, not a full techno-economic analysis. "
        "It excludes labor, electricity, gas supply, analytical charges, depreciation, maintenance, and durable test-stand hardware unless those items are manually included under other consumables."
    )


# -------------------- Simple-mode helpers and interface --------------------
def friendly_product_name(product: str) -> str:
    return product_label(product)


def build_Simple_fe_map(
    primary_product: str,
    primary_fe_pct: float,
    h2_fe_pct: float,
) -> Dict[str, float]:
    """Create a complete FE map from the two Simple Mode FE inputs."""
    fe_map = {product: 0.0 for product in PRODUCT_LIST}
    fe_map[primary_product] = float(primary_fe_pct)
    fe_map["H₂"] = float(h2_fe_pct)
    return fe_map


def auto_format_liquid_mass_rate(kg_h: float) -> Tuple[str, float, str]:
    """Choose a readable mass-rate unit for Simple Mode liquid products."""
    kg_h = max(0.0, float(kg_h))
    if kg_h >= 1.0:
        value, unit = kg_h, "kg/h"
    elif kg_h >= 1e-3:
        value, unit = kg_h * 1e3, "g/h"
    else:
        value, unit = kg_h * 1e6, "mg/h"

    if value == 0:
        formatted = "0"
    elif abs(value) >= 1000:
        formatted = f"{value:,.0f}"
    elif abs(value) >= 10:
        formatted = f"{value:,.2f}"
    else:
        formatted = f"{value:,.3f}"
    return formatted, value, unit


def Simple_product_rate(core: Dict[str, float], product: str) -> Tuple[str, str]:
    """Return a readable production-rate value and unit for Simple Mode."""
    props = PRODUCT_MAP[product]
    if props["Phase"].lower() == "gas":
        return format_gas_flow(core.get(f"{product}_slpm", 0.0)), GAS_FLOW_UNIT

    n_product = core.get(f"{product}_mol_s", 0.0)
    kg_h, _ = mflow_to_mass_and_vol(
        n_product,
        props["MW (g/mol)"],
        props["ρ_liq (kg/L)"],
    )
    formatted, _, unit = auto_format_liquid_mass_rate(kg_h)
    return formatted, unit


def Simple_fe_status(primary_fe_pct: float, h2_fe_pct: float) -> bool:
    """Display FE closure feedback and return whether the FE inputs are valid."""
    assigned_fe = float(primary_fe_pct) + float(h2_fe_pct)
    st.markdown("#### Faradaic-efficiency closure")
    st.progress(int(round(min(max(assigned_fe, 0.0), 100.0))))

    if assigned_fe > 100.0 + 1e-9:
        st.error(
            f"Assigned FE is {assigned_fe:.1f}%. The total cannot exceed 100%. "
            "Reduce the primary-product FE or H₂ FE."
        )
        return False

    unassigned_fe = max(0.0, 100.0 - assigned_fe)
    if unassigned_fe <= 1.0:
        st.success(f"Assigned FE: {assigned_fe:.1f}%. The current balance is essentially closed.")
    elif unassigned_fe <= 10.0:
        st.info(
            f"Assigned FE: {assigned_fe:.1f}%. Unassigned current: {unassigned_fe:.1f}%. "
            "CHEESE does not assign this remainder to another product."
        )
    else:
        st.warning(
            f"Assigned FE: {assigned_fe:.1f}%. Unassigned current: {unassigned_fe:.1f}%. "
            "Check whether another product should be included in Advanced Mode."
        )
    return True


def render_Simple_mode() -> None:
    """Render the novice-facing CHEESE workflow using the shared calculation engine."""
    st.markdown("## Simple Mode")
    st.caption(
        "A focused workflow for quick laboratory estimates. "
        "The numerical model is the same one used by Advanced Mode."
    )

    st.info(
        "Start by choosing the question you want CHEESE to answer. "
        "Only the essential assumptions are shown; specialist corrections and sensitivity tools remain available in Advanced Mode."
    )

    st.markdown("### Step 1 — Choose your calculation")
    Simple_task = st.radio(
        "What do you want to calculate?",
        options=["production", "sizing", "target"],
        horizontal=True,
        key="Simple_task",
        format_func=lambda choice: {
            "production": "Predict production from electrode area",
            "sizing": "Size an electrode from available CO₂ flow",
            "target": "Size an electrode for a production target",
        }[choice],
    )

    st.markdown("### Step 2 — Define the product and operating point")
    carbon_products = [
        product for product in PRODUCT_LIST
        if PRODUCT_MAP[product]["co2_per_mol"] > 0
    ]

    common1, common2, common3 = st.columns(3)
    with common1:
        Simple_product = st.selectbox(
            "Primary carbon product",
            options=carbon_products,
            index=0,
            key="Simple_product",
            format_func=friendly_product_name,
            help="Simple Mode tracks one carbon product plus hydrogen. Use Advanced Mode for a multi-product FE distribution.",
        )
        Simple_product_fe = st.number_input(
            f"{friendly_product_name(Simple_product)} FE (%)",
            min_value=0.0,
            max_value=100.0,
            value=90.0,
            step=1.0,
            key="Simple_product_fe",
        )
    with common2:
        Simple_h2_fe = st.number_input(
            "H₂ FE (%)",
            min_value=0.0,
            max_value=100.0,
            value=5.0,
            step=1.0,
            key="Simple_h2_fe",
        )
        Simple_utilization_pct = st.number_input(
            "Target CO₂ utilization (%)",
            min_value=1.0,
            max_value=100.0,
            value=50.0,
            step=5.0,
            key="Simple_utilization",
            help="The fraction of inlet CO₂ incorporated into the selected carbon product in this idealized balance.",
        )
    with common3:
        Simple_j = st.number_input(
            "Current density (mA/cm²)",
            min_value=0.0,
            value=200.0,
            step=10.0,
            key="Simple_j",
        )
        Simple_voltage = st.number_input(
            "Cell voltage (V)",
            min_value=0.0,
            value=3.2,
            step=0.1,
            key="Simple_voltage",
        )

    fe_valid = Simple_fe_status(Simple_product_fe, Simple_h2_fe)
    fe_map = build_Simple_fe_map(Simple_product, Simple_product_fe, Simple_h2_fe)
    utilization_fraction = Simple_utilization_pct / 100.0
    Simple_stoich = 1.0 / max(utilization_fraction, EPS)

    if Simple_task == "production":
        st.markdown("### Step 3 — Enter electrode area")
        area_col, context_col = st.columns([1, 2])
        with area_col:
            Simple_area_cm2 = st.number_input(
                "Active area per cell (cm²)",
                min_value=0.0,
                value=100.0,
                step=5.0,
                key="Simple_area",
            )
        with context_col:
            st.caption(
                f"CHEESE will evaluate {int(n_units_global)} identical cell(s) at "
                f"{Simple_j:,.1f} mA/cm². The utilization input corresponds to "
                f"a stoichiometric feed ratio S = {Simple_stoich:.2f}."
            )

        if not fe_valid:
            return
        if Simple_area_cm2 <= EPS or Simple_j <= EPS:
            st.warning("Enter a positive electrode area and current density to calculate production.")
            return
        if Simple_product_fe <= EPS:
            st.warning("Enter a nonzero FE for the selected carbon product.")
            return

        Simple_inputs = ElectrolyzerInputs(
            area_value=Simple_area_cm2,
            area_unit="cm²",
            j_value=Simple_j,
            j_unit="mA/cm²",
            V_cell=Simple_voltage,
            fe_map_pct=fe_map,
            n_units=int(n_units_global),
            molar_vol_L=mv_L_per_mol,
        )
        Simple_core = compute_core_products(Simple_inputs)
        co2_min_slpm = Simple_core["CO2_min_slpm"]
        co2_in_slpm = co2_min_slpm / max(utilization_fraction, EPS)
        unreacted_co2_slpm = max(0.0, co2_in_slpm - co2_min_slpm)
        gas_products_slpm = sum(Simple_core.get(f"{p}_slpm", 0.0) for p in GASES)
        gas_outlet_slpm = unreacted_co2_slpm + gas_products_slpm
        product_value, product_unit = Simple_product_rate(Simple_core, Simple_product)
        power_kW = Simple_core["I_total_A"] * Simple_voltage / 1000.0

        st.markdown("### Step 4 — Read the result")
        r1, r2, r3 = st.columns(3)
        with r1:
            st.metric(
                f"{friendly_product_name(Simple_product)} production",
                f"{product_value} {product_unit}",
            )
        with r2:
            st.metric(f"Required CO₂ inlet ({GAS_FLOW_UNIT})", format_gas_flow(co2_in_slpm))
        with r3:
            st.metric("CO₂ utilization", f"{Simple_utilization_pct:.1f}%")

        r4, r5, r6 = st.columns(3)
        with r4:
            st.metric("Summed cell current", f"{Simple_core['I_total_A']:,.2f} A")
        with r5:
            st.metric("Electrical power", f"{power_kW:,.3f} kW")
        with r6:
            st.metric(f"Estimated gas outlet ({GAS_FLOW_UNIT})", format_gas_flow(gas_outlet_slpm))

        st.success(
            f"At {Simple_area_cm2:,.1f} cm² per cell, {int(n_units_global)} cell(s), "
            f"{Simple_j:,.1f} mA/cm², and {Simple_product_fe:.1f}% "
            f"{friendly_product_name(Simple_product)} FE, the system produces approximately "
            f"{product_value} {product_unit} and requires {format_gas_flow(co2_in_slpm)} "
            f"{GAS_FLOW_UNIT} of CO₂ at {Simple_utilization_pct:.1f}% utilization."
        )

        st.markdown(
            f"**Calculation basis:** {Simple_area_cm2:,.1f} cm²/cell · "
            f"{int(n_units_global)} cell(s) · {Simple_j:,.1f} mA/cm² · "
            f"{Simple_voltage:.2f} V · {Simple_product_fe:.1f}% "
            f"{friendly_product_name(Simple_product)} FE · {Simple_h2_fe:.1f}% H₂ FE · "
            f"{basis_label.split('—')[0].strip()} dry gas"
        )

    elif Simple_task == "sizing":
        st.markdown("### Step 3 — Enter the available CO₂ flow")
        sizing1, sizing2 = st.columns([1, 2])
        with sizing1:
            Simple_co2_in_display = gas_flow_number_input(
                "Available CO₂ inlet",
                default_slpm=0.100,
                step_slpm=0.005,
                key="Simple_co2_inlet",
            )
            Simple_co2_in_slpm = display_to_slpm(Simple_co2_in_display)
        with sizing2:
            st.caption(
                f"At {Simple_utilization_pct:.1f}% utilization, the product-forming CO₂ rate is "
                f"{format_gas_flow(Simple_co2_in_slpm * utilization_fraction)} {GAS_FLOW_UNIT}. "
                f"CHEESE will divide the required total area across {int(n_units_global)} identical cell(s)."
            )

        if not fe_valid:
            return
        if Simple_co2_in_slpm <= EPS or Simple_j <= EPS:
            st.warning("Enter a positive CO₂ inlet and current density to size the electrode.")
            return
        if Simple_product_fe <= EPS:
            st.warning("Enter a nonzero FE for the selected carbon product.")
            return

        co2_min_slpm = Simple_co2_in_slpm * utilization_fraction
        co2_min_mol_s = slpm_to_mol_s(co2_min_slpm, mv_L_per_mol)
        carbon_per_amp_factor = sum(
            fe_to_frac(fe_map.get(product, 0.0))
            * PRODUCT_MAP[product]["co2_per_mol"]
            / max(PRODUCT_MAP[product]["nₑ⁻ to product"], EPS)
            for product in PRODUCT_LIST
        )

        if carbon_per_amp_factor <= EPS:
            st.error("The selected FE assumptions do not produce a carbon-containing product.")
            return

        total_current_A = co2_min_mol_s * F / carbon_per_amp_factor
        j_A_m2 = to_A_per_m2(Simple_j, "mA/cm²")
        total_area_m2 = total_current_A / max(j_A_m2, EPS)
        total_area_cm2 = total_area_m2 * 1e4
        area_per_cell_cm2 = total_area_cm2 / max(int(n_units_global), 1)

        Simple_inputs = ElectrolyzerInputs(
            area_value=area_per_cell_cm2,
            area_unit="cm²",
            j_value=Simple_j,
            j_unit="mA/cm²",
            V_cell=Simple_voltage,
            fe_map_pct=fe_map,
            n_units=int(n_units_global),
            molar_vol_L=mv_L_per_mol,
        )
        Simple_core = compute_core_products(Simple_inputs)
        product_value, product_unit = Simple_product_rate(Simple_core, Simple_product)
        power_kW = total_current_A * Simple_voltage / 1000.0

        st.markdown("### Step 4 — Read the result")
        r1, r2, r3 = st.columns(3)
        with r1:
            st.metric("Required area per cell", f"{area_per_cell_cm2:,.1f} cm²")
        with r2:
            st.metric("Total active area", f"{total_area_cm2:,.1f} cm²")
        with r3:
            st.metric(
                f"{friendly_product_name(Simple_product)} production",
                f"{product_value} {product_unit}",
            )

        r4, r5, r6 = st.columns(3)
        with r4:
            st.metric("Summed cell current", f"{total_current_A:,.2f} A")
        with r5:
            st.metric("Electrical power", f"{power_kW:,.3f} kW")
        with r6:
            st.metric(f"Product-forming CO₂ ({GAS_FLOW_UNIT})", format_gas_flow(co2_min_slpm))

        st.success(
            f"To process {format_gas_flow(Simple_co2_in_slpm)} {GAS_FLOW_UNIT} CO₂ at "
            f"{Simple_utilization_pct:.1f}% utilization and {Simple_j:,.1f} mA/cm², "
            f"the model requires approximately {area_per_cell_cm2:,.1f} cm² per cell "
            f"across {int(n_units_global)} cell(s)."
        )

        st.markdown(
            f"**Calculation basis:** {format_gas_flow(Simple_co2_in_slpm)} {GAS_FLOW_UNIT} CO₂ inlet · "
            f"{Simple_utilization_pct:.1f}% utilization · {int(n_units_global)} cell(s) · "
            f"{Simple_j:,.1f} mA/cm² · {Simple_voltage:.2f} V · "
            f"{Simple_product_fe:.1f}% {friendly_product_name(Simple_product)} FE · "
            f"{Simple_h2_fe:.1f}% H₂ FE · {basis_label.split('—')[0].strip()} dry gas"
        )

    else:
        st.markdown("### Step 3 — Enter the desired product rate")
        target_units = ["mg/h", "g/h", "kg/h", "mmol/h", "mol/h"]
        if PRODUCT_MAP[Simple_product]["Phase"] == "gas":
            target_units += ["SCCM", "SLPM"]
        else:
            target_units += ["µL/min", "mL/h", "L/h"]
        target_rate_col, target_unit_col = st.columns(2)
        with target_rate_col:
            target_rate = st.number_input("Target production rate", min_value=0.0, value=1.0,
                                          step=0.1, key="Simple_target_rate")
        with target_unit_col:
            if st.session_state.get("Simple_target_unit") not in target_units:
                st.session_state["Simple_target_unit"] = "kg/h"
            target_unit = st.selectbox("Target production unit", target_units, key="Simple_target_unit")
        st.caption("Target is the amount formed electrochemically before recovery or separation losses. "
                   "Liquid volumes are neat-product equivalents. Formate and acetate use the corresponding acid equivalents.")
        if not fe_valid:
            return
        try:
            target_mol_s = product_rate_to_mol_s(Simple_product, target_rate, target_unit, mv_L_per_mol)
            target_size = size_from_product_rate(Simple_product, target_mol_s,
                                                to_A_per_m2(Simple_j, "mA/cm²"), fe_map, int(n_units_global))
        except ValueError as exc:
            st.warning(str(exc))
            return
        Simple_inputs = ElectrolyzerInputs(
            target_size["area_per_cell_cm2"], "cm²", Simple_j, "mA/cm²",
            Simple_voltage, fe_map, int(n_units_global), mv_L_per_mol,
        )
        Simple_core = compute_core_products(Simple_inputs)
        product_value, product_unit = Simple_product_rate(Simple_core, Simple_product)
        co2_in_slpm = Simple_core["CO2_min_slpm"] / utilization_fraction
        outlet_slpm = co2_in_slpm - Simple_core["CO2_min_slpm"] + Simple_core["Gas_products_total_SLPM"]
        st.markdown("### Step 4 — Read the result")
        r1, r2, r3 = st.columns(3)
        with r1: st.metric("Required area per cell", f"{target_size['area_per_cell_cm2']:,.2f} cm²")
        with r2: st.metric("Total active area", f"{target_size['area_total_m2']*1e4:,.2f} cm²")
        with r3: st.metric(f"{friendly_product_name(Simple_product)} production", f"{product_value} {product_unit}")
        r4, r5, r6 = st.columns(3)
        with r4: st.metric(f"Required CO₂ inlet ({GAS_FLOW_UNIT})", format_gas_flow(co2_in_slpm))
        with r5: st.metric("Electrical power", f"{Simple_core['I_total_A']*Simple_voltage/1000:,.3f} kW")
        with r6: st.metric(f"Estimated gas outlet ({GAS_FLOW_UNIT})", format_gas_flow(outlet_slpm))
        st.caption(f"{int(n_units_global)} cells · {Simple_j:g} mA/cm² · {Simple_voltage:g} V/cell · "
                   f"{Simple_product_fe:g}% product FE · {Simple_utilization_pct:g}% utilization · "
                   f"{basis_label.split('—')[0].strip()} dry gas")

    st.caption(
        "Summed cell current is the sum across all cells. For a series-connected stack, "
        f"the terminal current is {Simple_core['I_unit_A']:,.3f} A and the stack voltage is "
        f"{int(n_units_global)*Simple_voltage:,.3f} V; the total power is unchanged. "
        "Total active electrode area does not include frames, manifolds, or balance-of-plant footprint."
    )

    with st.expander("How was this calculated?", expanded=False):
        st.markdown(
            "CHEESE first converts current into product molar flow using Faraday's law. "
            "It then applies the selected product stoichiometry and CO₂ utilization."
        )
        st.latex(r"\dot{n}_i=\frac{I\,FE_i}{n_{e,i}F}")
        st.latex(r"\dot{n}_{CO_2,product}=\sum_i \nu_{CO_2,i}\dot{n}_i")
        st.latex(r"U_{CO_2}=\frac{\dot{n}_{CO_2,product}}{\dot{n}_{CO_2,in}},\qquad S=\frac{1}{U_{CO_2}}")
        st.caption(
            "Simple Mode assumes one primary carbon product plus H₂, dry standard gas flow, "
            "identical cells, and no explicit carbonate crossover, recycle, humidity, or pressure correction."
        )

    with st.expander("Terms used in Simple Mode", expanded=False):
        st.markdown(
            "- **Faradaic efficiency (FE):** fraction of electrical current assigned to a product.\n"
            "- **Current density:** current divided by active electrode area.\n"
            "- **CO₂ utilization:** fraction of inlet CO₂ incorporated into carbon products in this balance.\n"
            "- **Stoichiometric ratio, S:** inlet CO₂ divided by the theoretical product-forming CO₂ requirement.\n"
            "- **Standard gas flow:** dry flow reported at the selected STP or SATP molar-volume basis."
        )

    st.caption(
        "Need multi-product FE inputs, experimental carbon balances, gas-condition conversions, "
        "energy sensitivity, stack heatmaps, or durability modeling? Select Advanced in the sidebar."
    )


# -------------------- Mode-specific guide above the tabs --------------------
with st.expander("How to Use the CHEESEboard", expanded=False):
    if IS_Simple:
        st.markdown("""
### Simple Mode: Quick Guide

**Purpose:**  
Translate laboratory CO₂ electrolysis performance into product output, CO₂ feed requirements, electrode area, energy demand, and experimental material costs.

Simple Mode tracks **one carbon-containing product plus H₂**. Use Advanced Mode for a multi-product FE distribution and more detailed carbon, energy, scaling, and durability analysis.

**Suggested workflow:**

1. **Choose your calculation.** Predict production from area or size the electrode from available CO₂ or a production target.
2. **Choose the carbon product.** Enter its FE and the H₂ FE. The total cannot exceed 100%. Any remainder is unassigned.
3. **Enter the operating conditions.** Set current density, voltage, utilization and cell count. Enter the area, CO₂ feed or production target.
4. **Review the results.** Check the product rate, CO₂ requirements, area and DC power.
5. **Estimate your experimental material cost.** Open **Materials Cost/Test** to estimate the anode, membrane, cathode, and other consumable costs allocated to one experiment.

**Calculation assumptions:**

- Gas inputs and outputs use the **SCCM or SLPM** unit selected in the sidebar.
- Gas flows are treated as **dry standard flows**.
- The **Calculation assumptions** sidebar section lets you select the STP or SATP molar-volume basis.
- Simple Mode selects **mg/h, g/h or kg/h** for liquid products based on the formation rate.
- A stack is treated as multiple identical cells.

**Moving to Advanced Mode:**

- Switch to **Advanced** for multiproduct operation, carbon balances and sensitivity calculations.
- **Copy Simple inputs to Advanced** replaces the shared operating point and FE split with the current Simple case.
- Switching modes alone retains the shared Advanced operating point. Recheck settings specific to each tab.

💡 **Tips:**

- Review the reporting basis shown with each result.
- Keep the total assigned FE at or below 100%.
- Use Advanced Mode when additional carbon pathways or operating assumptions are needed to interpret your experiment.
        """)
    else:
        st.markdown("""
### Advanced Mode: Quick Guide

**Purpose:**  
This dashboard translates gas-fed MEA operating conditions into material and electricity requirements.
        """)
        st.markdown(
            "- Gas products: " + ", ".join(GASES) + "\n"
            "- Liquid equivalents: " + ", ".join(product_label(p) for p in LIQUIDS)
        )
        st.markdown("""

**Suggested workflow:**  
Calculator → Carbon & Energy → Area Sizing → CO₂ Utilization → Area × Stack → Durability → Materials Cost/Test.

**Shared inputs:**  
Linked Advanced tabs share electrode area, current density, cell voltage, FE, and stoichiometric feed ratio S where applicable. Area Sizing calculates its own area; sweep ranges, measured feeds, and degradation assumptions are independent. The total assigned FE must not exceed 100%. Invalid inputs pause the affected tab's calculations while leaving the other tabs available.

**Tabs Overview:**
- **Calculator:**  
  Input area, current density, cell voltage, and Faradaic efficiencies (FEs).  
  Choose between `Stoich (S)` or `Inlet Flow` modes to compute:
    - Gas and liquid product rates  
    - CO₂ utilization (%)  
    - Power and summed cell current

Stoich is the "Stoichiometry". It is the ratio of actual CO₂ fed to the theoretical minimum CO₂ required to produce the observed products.

        • S = 1 means 100% CO₂ utilization (no excess feed).

        • S > 1 means excess CO₂ feed and lower utilization (e.g., S = 2 → 50% utilization).


- **Carbon & Energy:**  
  Choose **Plan from performance assumptions** to estimate gross and fresh CO₂ demand. Use **Decode an experiment** to quantify unaccounted carbon from measured streams. Investigate other losses before attributing a residual to crossover.

- **Area Sizing:**  
  Provides the **required electrode area** per unit and total area from available CO₂ feed or a target product rate.  
  Includes per-product outputs in the selected gas and liquid display units.

- **Sensitivity: CO₂ Utilization:**  
  Sweeps utilization (%) to show gas outlet composition and flowrate trends.

- **Sensitivity: Area × Stack:**  
  Visualizes scaling trade-offs between cell area and number of units in the stack using a heatmap.

- **Sensitivity: CO₂ Supply Cap:**  
  Screens every area–cell-count combination at the selected S and reports the minimum utilization needed to stay within the feed cap.

- **Durability:**  
  Converts voltage rise, FE loss, and carbon-efficiency loss into stack life, replacement frequency, lifetime production, and lifetime-average energy demand.

- **Materials Cost/Test:**  
  Estimate the anode, membrane, cathode, and other consumable cost allocated to one experiment. The visual schematic updates automatically for a single cell or a multi-cell stack, and area-normalized prices can be entered in `cm² or m²`.

- **Properties & References:**  
  Lists all physical constants, product properties, and data sources.

💡 **Tips:**  
- You can download any result table via the “Download CSV” buttons.  
- Hover over plots for tooltips showing precise data points.  
- Use the sidebar dropdowns to choose gas-flow and liquid-product display units.
- Adjust **molar volume basis (STP/SATP)** in the sidebar to update standard gas volumetric conversions.
- Open **Gas temperature, pressure, and humidity** to translate standard dry flow into actual wet flow using an ideal-gas approximation at your measured conditions.
        """)
    st.markdown("""
---

**Found a mistake or have feedback?**  
Please [reach out!](https://people.llnl.gov/prajapati3).
    """)


# Change container identity only on an experience-level switch.
# Ordinary input edits retain the same container and do not restart its animation.
if "_cheese_motion_mode" not in st.session_state:
    st.session_state["_cheese_motion_mode"] = UI_MODE
    st.session_state["_cheese_motion_epoch"] = 0
elif st.session_state["_cheese_motion_mode"] != UI_MODE:
    st.session_state["_cheese_motion_mode"] = UI_MODE
    st.session_state["_cheese_motion_epoch"] += 1

_motion_epoch = int(st.session_state["_cheese_motion_epoch"])
_motion_key = f"cheese_mode_{_motion_epoch}"
if _motion_epoch > 0:
    st.markdown(
        f"""<style>
        .st-key-{_motion_key} {{
            animation: cheeseModeFade 500ms ease-out;
        }}
        @media (prefers-reduced-motion: reduce) {{
            .st-key-{_motion_key} {{ animation: none !important; }}
        }}
        </style>""",
        unsafe_allow_html=True,
    )

with st.container(key=_motion_key):
    if IS_Simple:
        tab_simple_calc, tab_simple_cost = st.tabs([
            "Calculator",
            "Materials Cost/Test",
        ])
        with tab_simple_calc, tab_validation_scope():
            render_Simple_mode()
            st.caption("Copying replaces the Advanced operating point and FE distribution with "
                       "the selected carbon product plus H₂. Switching modes alone retains the shared Advanced operating point.")
            st.button("Copy Simple inputs to Advanced", key="simple_copy_advanced",
                      on_click=copy_simple_to_advanced, args=(mv_L_per_mol, int(n_units_global)))
            if st.session_state.get("simple_copy_status"):
                st.caption(st.session_state["simple_copy_status"])
        with tab_simple_cost, tab_validation_scope():
            render_cost_per_test()
    else:
        # -------------------- Tabs --------------------
        tab_calc, tab_carbon, tab_size, tab_s2, tab_s3, tab_durability, tab_cost, tab_instructions = st.tabs([
            "Calculator",
            "Carbon & Energy",
            "Area Sizing",
            "CO₂ Utilization",
            "Area × Stack",
            "Durability",
            "Materials Cost/Test",
            "Properties & References",
        ])

        # -------------------- Tab: Instructions --------------------
        with tab_instructions, tab_validation_scope():
            st.subheader("Constants & Properties")
            st.markdown(f"""
        - **Faraday constant (F):** `{F:.5f}` C·mol⁻¹ e⁻  
        - **Molar volume bases:**  
          • STP = `{MV_OPTIONS['STP (0°C, 1 atm) — 22.414 L/mol']:.3f}` L·mol⁻¹  
          • SATP = `{MV_OPTIONS['SATP (25°C, 1 atm) — 24.465 L/mol']:.3f}` L·mol⁻¹  
        - **Current basis:** `{basis_label}`  
        - **Gas flow display unit:** `{GAS_FLOW_UNIT}`  
        - **Liquid-product display unit:** `{LIQUID_FLOW_UNIT}`  
        - **Stacking:** `{'ON' if use_stack_global else 'OFF'}` — Units: `{n_units_global}`  
        - **Actual gas conditions (ideal-gas approximation):** `{gas_temperature_C:.1f} °C`, `{gas_relative_humidity_pct:.1f}% RH`, outlet `{gas_outlet_pressure_bar_abs:.4f} bar(a)`, gas ΔP `{gas_pressure_drop_bar:.4f} bar`  
        - **Liquid-side ΔP reference:** `{liquid_pressure_drop_bar:.4f} bar`  
        - **Gas products:** {", ".join(GASES) if GASES else "None"}  
        - **Liquid products (treated as condensed):** {", ".join(LIQUIDS) if LIQUIDS else "None"}  
        """)

            # Display name overrides for constants view
            def display_name(prod_key: str) -> str:
                return product_label(prod_key)

            c1, c2 = st.columns(2)
            with c1:
                gas_density_unit = st.selectbox(
                    "Gas density display unit",
                    options=["kg/m³", "g/L"],
                    index=0,
                    key="gas_density_unit",
                )
            with c2:
                liq_density_unit = st.selectbox(
                    "Liquid density display unit",
                    options=["kg/L", "g/mL"],
                    index=0,
                    key="liq_density_unit",
                )

            raw_df = pd.DataFrame.from_records(PRODUCTS)
            products_df = sanitize_numeric_columns(raw_df)

            mw_kg_per_mol = products_df["MW (g/mol)"] / 1000.0
            rho_gas_si = (mw_kg_per_mol / mv_m3_per_mol).where(products_df["Phase"].str.lower().eq("gas"), np.nan)

            # Build display dataframe with name override and units
            display_df = products_df[[
                "Product","Phase","MW (g/mol)","nₑ⁻ to product","co2_per_mol","LHV (MJ/kg)","HHV (MJ/kg)","E0 (V) [display]"
            ]].copy()
            display_df.insert(0, "Name", display_df["Product"].apply(display_name))
            display_df.drop(columns=["Product"], inplace=True)

            # Add densities with chosen units (1 kg/m³ = 1 g/L; 1 kg/L = 1 g/mL)
            display_df[f"ρ (gas @ {basis_label.split('—')[0].strip()}) [{gas_density_unit}]"] = rho_gas_si
            display_df[f"ρ (liquid) [{liq_density_unit}]"] = products_df["ρ_liq (kg/L)"]

            display_df.rename(columns={"E0 (V) [display]": "E°cell (V)"}, inplace=True)
            st.dataframe(
                display_df,
                use_container_width=True,
                column_config={
                    "MW (g/mol)": st.column_config.NumberColumn(format="%.4f"),
                    "nₑ⁻ to product": st.column_config.NumberColumn(format="%d"),
                    "co2_per_mol": st.column_config.NumberColumn("CO₂ per mol product", format="%.2f"),
                    "LHV (MJ/kg)": st.column_config.NumberColumn(format="%.3f"),
                    "HHV (MJ/kg)": st.column_config.NumberColumn(format="%.3f"),
                    "E°cell (V)": st.column_config.NumberColumn(format="%.2f"),
                    f"ρ (liquid) [{liq_density_unit}]": st.column_config.NumberColumn(format="%.4f"),
                },
            )
            st.caption(
                "Liquid volumes are neat-product equivalents calculated from mass and density; "
                "they exclude electrolyte and solvent. Formate mass, volume, and heating values "
                "are reported as formic-acid equivalents. Acetate mass, volume, and heating values "
                "use acetic-acid equivalents, excluding counterion mass and electrolyte volume; "
                "MGO density is an approximate "
                "screening input; its heating values and equilibrium potential are unavailable."
            )
            with st.expander("Property sources and reference states", expanded=False):
                st.markdown(
                    "The reversible cell voltage is 1.23 V minus the reduction potential "
                    "in [Nitopi et al., Table 2](https://doi.org/10.1021/acs.chemrev.8b00705). "
                    "It enters the thermodynamic efficiency calculation. Oxygenates use "
                    "aqueous reference states. The heating values below use liquid oxygenates. "
                    "Liquid densities are reference values for converting mass to equivalent volume. "
                    "For [n-propanol](https://pubchem.ncbi.nlm.nih.gov/compound/1031) and "
                    "[propanal](https://pubchem.ncbi.nlm.nih.gov/compound/527) the reference is 20 °C, "
                    "and for [acetaldehyde](https://pubchem.ncbi.nlm.nih.gov/compound/177) it is 18 °C."
                )
                st.markdown(
                    "HHV uses liquid water as a combustion product; LHV uses water vapor. "
                    "Both are referenced to approximately 25 °C. Corrected values use "
                    "[NIST CO](https://webbook.nist.gov/cgi/cbook.cgi?ID=C630080&Mask=1), "
                    "[CO₂](https://webbook.nist.gov/cgi/cbook.cgi?ID=C124389&Mask=1), "
                    "[ethylene](https://webbook.nist.gov/cgi/cbook.cgi?ID=C74851&Mask=1), "
                    "[formic acid](https://webbook.nist.gov/cgi/cbook.cgi?ID=C64186&Mask=2), "
                    "[acetic acid](https://webbook.nist.gov/cgi/cbook.cgi?ID=C64197&Mask=2), "
                    "and [water](https://webbook.nist.gov/cgi/cbook.cgi?ID=C7732185&Mask=3). "
                    "CO has equal LHV and HHV because its combustion forms no water. "
                    "Formic-acid values use Sinke (1959), as compiled by NIST. "
                    "Acetic-acid HHV uses 875.16 kJ/mol (Steele et al., 1997); LHV subtracts "
                    "the vaporization enthalpy of two moles of combustion water. "
                    "Acetic-acid density is from [NIOSH method 1603]"
                    "(https://www.cdc.gov/niosh/docs/2003-154/pdfs/1603.pdf). "
                    "Liquid combustion enthalpy magnitudes are 2021.31 kJ/mol for "
                    "[n-propanol](https://webbook.nist.gov/cgi/cbook.cgi?ID=C71238&Mask=3) and "
                    "1816.50 kJ/mol for [propanal](https://webbook.nist.gov/cgi/cbook.cgi?ID=C123386&Mask=7). "
                    "For [acetaldehyde](https://webbook.nist.gov/cgi/cbook.cgi?ID=C75070&Mask=3), "
                    "formation enthalpies give 1162.28 kJ/mol. LHV subtracts 44.004 kJ per mole "
                    "of water formed. Other heating values are rounded screening constants."
                )

            csv = display_df.to_csv(index=False).encode("utf-8")
            st.download_button(
                label="⬇️ Download constants table (CSV)",
                data=csv,
                file_name="cheese_constants.csv",
                mime="text/csv",
                use_container_width=True,
                key="download_constants_csv",
            )
            st.markdown("---")
            st.subheader("Cite CHEESE")
            st.markdown("""
            Prajapati, A. (2026). *CO₂ Handling & Electrolyzer Efficiency Scaling
            Evaluator*. Lawrence Livermore National Laboratory (LLNL), Livermore,
            CA, United States.
            [https://doi.org/10.11578/DC.20260909.3](https://doi.org/10.11578/DC.20260909.3).
            """)

            st.subheader("References")
            # st.caption(
            #     "Sources for the physical properties and calculations used in CHEESE, "
            #     "along with selected literature on experimental reporting, carbon "
            #     "accounting, technoeconomic analysis, and CO₂ electrolyzer scale-up."
            # )

            st.markdown("""
                1. Nitopi, S., et al. (2019).
                   Progress and perspectives of electrochemical CO₂ reduction on
                   copper in aqueous electrolyte.
                   *Chemical Reviews*, **119**, 7610–7672.
                   [https://doi.org/10.1021/acs.chemrev.8b00705](https://doi.org/10.1021/acs.chemrev.8b00705).

                2. Green, D. W., and Perry, R. H., eds. (2008).
                   *Perry’s Chemical Engineers’ Handbook*, 8th ed.,
                   Tables 2-3 and 2-5. For the ice-reference coefficients, see
                   [Buck Research Instruments, CR-1A User’s Manual, Appendix 1, p. 21](https://www.hygrometers.com/wp-content/uploads/CR-1A-users-manual-2009-12.pdf).

                3. NIST Chemistry WebBook.
                   *NIST Standard Reference Database Number 69*.
                   [https://webbook.nist.gov/chemistry/](https://webbook.nist.gov/chemistry/).

                4. Grim, R. G., Badgett, A., Braunecker, W. A., Guarnieri, M. T.,
                   Habas, S. E., Hahn, C., Neyerlin, K., Prajapati, A., Ruddy, D. A.,
                   and Walker, R. Z. (2026).
                   The chemistry of CO₂ conversion: A review.
                   *Chemical Reviews*, **126**, 5028–5082.
                   [https://doi.org/10.1021/acs.chemrev.5c00361](https://doi.org/10.1021/acs.chemrev.5c00361).

                5. Goldman, M., Prajapati, A., Duoss, E., Baker, S., and Hahn, C. (2023).
                   Bridging fundamental science and applied science to accelerate
                   CO₂ electrolyzer scale-up.
                   *Current Opinion in Electrochemistry*, **39**, 101248.
                   [https://doi.org/10.1016/j.coelec.2023.101248](https://doi.org/10.1016/j.coelec.2023.101248).

                6. Goldman, M. (2026).
                   A guide to performing CO₂ electrolysis in zero-gap electrolyzers.
                   *Chem Catalysis*, **6**, 101630.
                   [https://doi.org/10.1016/j.checat.2025.101630](https://doi.org/10.1016/j.checat.2025.101630).

                7. Rabinowitz, J. A., and Kanan, M. W. (2020).
                   The future of low-temperature carbon dioxide electrolysis depends
                   on solving one basic problem.
                   *Nature Communications*, **11**, 5231.
                   [https://doi.org/10.1038/s41467-020-19135-8](https://doi.org/10.1038/s41467-020-19135-8).

                8. Ma, M., Clark, E. L., Therkildsen, K. T., Dalsgaard, S.,
                   Chorkendorff, I., and Seger, B. (2020).
                   Insights into the carbon balance for CO₂ electroreduction on Cu
                   using gas diffusion electrode reactor designs.
                   *Energy & Environmental Science*, **13**, 977–985.
                   [https://doi.org/10.1039/D0EE00047G](https://doi.org/10.1039/D0EE00047G).

                9. Ozden, A., García de Arquer, F. P., Huang, J. E., Wicks, J.,
                   Sisler, J., Miao, R. K., O’Brien, C. P., Lee, G., Wang, X.,
                   Ip, A. H., et al. (2022).
                   Carbon-efficient carbon dioxide electrolysers.
                   *Nature Sustainability*, **5**, 563–573.
                   [https://doi.org/10.1038/s41893-022-00879-8](https://doi.org/10.1038/s41893-022-00879-8).

                10. Clark, E. L., Resasco, J., Landers, A., Lin, J., Chung, L.-T.,
                    Walton, A., Hahn, C., Jaramillo, T. F., and Bell, A. T. (2018).
                    Standards and protocols for data acquisition and reporting for
                    studies of the electrochemical reduction of carbon dioxide.
                    *ACS Catalysis*, **8**, 6560–6570.
                    [https://doi.org/10.1021/acscatal.8b01340](https://doi.org/10.1021/acscatal.8b01340).

                11. Jouny, M., Luc, W., and Jiao, F. (2018).
                    General techno-economic analysis of CO₂ electrolysis systems.
                    *Industrial & Engineering Chemistry Research*, **57**, 2165–2177.
                    [https://doi.org/10.1021/acs.iecr.7b03514](https://doi.org/10.1021/acs.iecr.7b03514).

                12. Belsa, B., Xia, L., and García de Arquer, F. P. (2024).
                    CO₂ electrolysis technologies: Bridging the gap toward
                    scale-up and commercialization.
                    *ACS Energy Letters*, **9**, 4293–4305.
                    [https://doi.org/10.1021/acsenergylett.4c00955](https://doi.org/10.1021/acsenergylett.4c00955).

                13. Hawks, S. A., Ehlinger, V. M., Moore, T., Duoss, E. B.,
                    Beck, V. A., Weber, A. Z., and Baker, S. E. (2022).
                    Analyzing production rate and carbon utilization trade-offs
                    in CO₂RR electrolyzers.
                    *ACS Energy Letters*, **7**, 2685–2693.
                    [https://doi.org/10.1021/acsenergylett.2c01106](https://doi.org/10.1021/acsenergylett.2c01106).

                # 14. Yang, K., Li, M., Subramanian, S., Blommaert, M. A.,
                #     Smith, W. A., and Burdyny, T. (2021).
                #     Cation-driven increases of CO₂ utilization in a bipolar
                #     membrane electrode assembly for CO₂ electrolysis.
                #     *ACS Energy Letters*, **6**, 4291–4298.
                #     [https://doi.org/10.1021/acsenergylett.1c02058](https://doi.org/10.1021/acsenergylett.1c02058).
            """)

        # -------------------- Tab: Calculator (Area/j with S or Inlet) --------------------
        with tab_calc, tab_validation_scope():
            st.subheader("Calculator: Provide Area, j, FE; choose Stoich S or Inlet")
            st.caption(
                "Enter each product’s total FE across all collection streams. "
                "Liquid products are reported as neat-product equivalents and excluded from "
                "the calculated dry gas outlet. CHEESE does not predict vapor–liquid partitioning."
            )

            colA, colB, colC = st.columns(3)
            with colA:
                area_value = st.number_input("Active area per unit", min_value=0.0, step=operating_input_step("calc", "area_m2", 1.0), key="calc_area", format="%.6g", on_change=sync_operating_from_tab, args=("calc", "area_m2"))
                area_unit  = st.selectbox("Area unit", ["cm²", "m²"], index=0, key="calc_area_unit", on_change=change_operating_unit, args=("calc", "area_m2"))
            with colB:
                j_value = st.number_input("Current density", min_value=0.0, step=operating_input_step("calc", "j_A_m2", 10.0), key="calc_j", format="%.6g", on_change=sync_operating_from_tab, args=("calc", "j_A_m2"))
                j_unit  = st.selectbox("j units", ["mA/cm²", "A/cm²", "A/m²"], index=0, key="calc_j_unit", on_change=change_operating_unit, args=("calc", "j_A_m2"))
            with colC:
                V_cell  = st.number_input("Cell voltage (V)", min_value=0.0, step=0.1, key="calc_V", on_change=sync_operating_from_tab, args=("calc", "V"))

            fe_map_pct: Dict[str, float] = fe_grid_inputs("calc", PRODUCT_LIST, title="FE split (%)")

            st.divider()

            # Migrate an older saved radio value if this app is hot-reloaded in an existing session.
            if st.session_state.get("calc_mode") in {"Stoich (S)", "Inlet flow (SLPM)", "Inlet flow (SCCM)"}:
                st.session_state["calc_mode"] = (
                    "stoich" if st.session_state["calc_mode"] == "Stoich (S)" else "inlet"
                )

            mode = st.radio(
                "CO₂ feed input mode",
                options=["stoich", "inlet"],
                index=0,
                horizontal=True,
                key="calc_mode",
                format_func=lambda choice: "Stoich (S)" if choice == "stoich" else f"Inlet flow ({GAS_FLOW_UNIT})",
            )
            if mode == "stoich":
                S = st.number_input("CO₂ Stoich S (inlet/min)", min_value=1.0, step=0.1, key="calc_S", on_change=sync_operating_from_tab, args=("calc", "S"))
                co2_in_slpm_input = None
            else:
                co2_in_display_input = gas_flow_number_input(
                    "CO₂ Inlet flow",
                    default_slpm=10.0,
                    step_slpm=0.5,
                    key="calc_inlet",
                )
                co2_in_slpm_input = display_to_slpm(co2_in_display_input)
                S = None

            n_units_effective = n_units_global if use_stack_global else 1
            inp = ElectrolyzerInputs(
                area_value=area_value, area_unit=area_unit,
                j_value=j_value, j_unit=j_unit,
                V_cell=V_cell, fe_map_pct=fe_map_pct,
                n_units=n_units_effective, molar_vol_L=mv_L_per_mol,
            )
            core = compute_core_products(inp)

            # Determine inlet, S, utilization
            if core["CO2_min_slpm"] <= EPS:
                co2_in_slpm = 0.0 if (mode == "stoich") else float(co2_in_slpm_input or 0.0)
                Stoich_S = np.nan
                util = 0.0 if co2_in_slpm > EPS else np.nan
                warn = ("No carbon product is formed, so S is undefined. "
                        "Use inlet-flow mode to specify a nonzero CO₂ feed.")
            else:
                if mode == "stoich":
                    Stoich_S = max(1.0, float(S or 1.0))
                    co2_in_slpm = Stoich_S * core["CO2_min_slpm"]
                    util = 1.0 / Stoich_S
                    warn = None
                else:
                    co2_in_slpm = max(0.0, float(co2_in_slpm_input or 0.0))
                    Stoich_S = co2_in_slpm / max(core["CO2_min_slpm"], EPS)
                    util = min(1.0, 1.0 / max(Stoich_S, EPS))
                    warn = None if co2_in_slpm >= core["CO2_min_slpm"] else (
                        f"Inlet ({format_gas_flow(co2_in_slpm)} {GAS_FLOW_UNIT}) < "
                        f"minimum ({format_gas_flow(core['CO2_min_slpm'])} {GAS_FLOW_UNIT})."
                    )

            if core["CO2_min_slpm"] > co2_in_slpm + EPS:
                st.error(f"The specified feed cannot support the requested product formation. {warn} "
                         "Increase CO₂ feed or reduce current, area, cell count, or carbon-product FE.")
                raise TabValidationError()

            # GAS metrics
            st.subheader("Gas-side Results (product-forming balance)")
            g1, g2, g3, g4 = st.columns(4)
            with g1: st.metric(f"CO₂ Minimum ({GAS_FLOW_UNIT})", format_gas_flow(core["CO2_min_slpm"]))
            with g2: st.metric(f"CO₂ Inlet ({GAS_FLOW_UNIT})", format_gas_flow(co2_in_slpm))
            with g3:
                st.metric("Stoich S (inlet/min)", f"{Stoich_S:.3f}" if np.isfinite(Stoich_S) else "Not defined")
            with g4: st.metric("Utilization (%)", f"{util*100:.1f}" if np.isfinite(util) else "Not defined")

            g5, g6, g7 = st.columns(3)
            with g5: st.metric("Per-Unit Current (A)", f"{core['I_unit_A']:.2f}")
            with g6: st.metric("Summed cell current (A)", f"{core['I_total_A']:.2f}")
            with g7:
                calc_power_kw = core["I_total_A"] * V_cell / 1000.0
                power_text = f"{calc_power_kw:.4g}" if 0 < calc_power_kw < 0.01 else f"{calc_power_kw:.2f}"
                st.metric("Power (kW)", power_text)
            st.caption(
                f"For series-connected cells: terminal current = {core['I_unit_A']:,.3f} A; "
                f"stack voltage = {n_units_effective*V_cell:,.3f} V. Summed cell current is an accounting quantity. "
                "Utilization here is inlet CO₂ incorporated into the specified products; carbonate and other carbon losses "
                "are included separately in Carbon & Energy."
            )

            st.markdown(f"#### Gas product flowrates ({GAS_FLOW_UNIT})")
            gas_cols = st.columns(max(1, len(GASES)))
            for i, p in enumerate(GASES):
                with gas_cols[i]:
                    st.metric(p, format_gas_flow(core.get(f"{p}_slpm", 0.0)))
            gas_total_out_slpm = sum(core.get(f"{p}_slpm", 0.0) for p in GASES) + max(co2_in_slpm - core["CO2_min_slpm"], 0.0)
            st.metric(f"Gas Total Outlet ({GAS_FLOW_UNIT})", format_gas_flow(gas_total_out_slpm))

            with st.expander("Actual wet flow at measured gas conditions", expanded=False):
                actual_in_L_min, water_in_pct, actual_warn_in = standard_dry_to_actual_wet_lpm(
                    co2_in_slpm, gas_temperature_C, gas_inlet_pressure_bar_abs, gas_relative_humidity_pct
                )
                actual_out_L_min, water_out_pct, actual_warn_out = standard_dry_to_actual_wet_lpm(
                    gas_total_out_slpm, gas_temperature_C, gas_outlet_pressure_bar_abs, gas_relative_humidity_pct
                )
                rg1, rg2, rg3, rg4 = st.columns(4)
                with rg1: st.metric("Inlet pressure", f"{gas_inlet_pressure_bar_abs:.3f} bar(a)")
                with rg2: st.metric("Gas ΔP", f"{gas_pressure_drop_bar:.3f} bar")
                with rg3: st.metric("Actual wet inlet", f"{actual_in_L_min:,.3f} L/min")
                with rg4: st.metric("Actual wet outlet", f"{actual_out_L_min:,.3f} L/min")
                st.caption(
                    f"At {gas_temperature_C:.1f} °C and {gas_relative_humidity_pct:.1f}% RH, water vapor is approximately "
                    f"{water_in_pct:.2f} vol% at the inlet and {water_out_pct:.2f} vol% at the outlet. "
                    f"The electrochemical balance still uses dry standard flow in {GAS_FLOW_UNIT}."
                )
                if liquid_pressure_drop_bar > 0:
                    st.info(
                        f"Liquid-side ΔP is recorded as {liquid_pressure_drop_bar:.3f} bar. It is not interpreted as transmembrane pressure because absolute liquid and gas pressures are not both specified."
                    )
                if actual_warn_in or actual_warn_out:
                    st.warning(actual_warn_in or actual_warn_out)

            # LIQUID metrics
            st.subheader(f"Liquid production ({LIQUID_FLOW_UNIT})")
            liq_rows = []
            for p in LIQUIDS:
                n_p = core.get(f"{p}_mol_s", 0.0)
                MW = PRODUCT_MAP[p]["MW (g/mol)"]
                rho = PRODUCT_MAP[p]["ρ_liq (kg/L)"]
                kg_h, L_h = mflow_to_mass_and_vol(n_p, MW, rho)
                L_h_value = L_h if L_h is not None else 0.0
                liq_rows.append({
                    "Product": product_label(p),
                    f"Production rate ({LIQUID_FLOW_UNIT})": liquid_rate_to_display(kg_h, L_h_value),
                    "mol/s": n_p,
                    "ρ (kg/L)": (rho if rho else 0.0),
                    "MW (g/mol)": MW,
                })
            if liq_rows:
                df_liq = pd.DataFrame(liq_rows)
                st.dataframe(
                    df_liq, hide_index=True, use_container_width=True,
                    column_config={f"Production rate ({LIQUID_FLOW_UNIT})": st.column_config.NumberColumn(format="%.5g")},
                )

            if warn:
                st.warning(warn)

        # -------------------- Tab: Materials cost per test --------------------
        with tab_cost, tab_validation_scope():
            render_cost_per_test()

        # -------------------- Tab: Carbon balance and product-specific energy --------------------
        with tab_carbon, tab_validation_scope():
            st.subheader("Carbon Balance & Product-Specific Energy")
            st.caption(
                "Plan CO₂ supply and recovery or use measured streams to calculate a carbon balance. "
                "An unexplained residual alone does not establish crossover."
            )

            carbon_workflow = st.radio(
                "Choose a carbon-balance workflow",
                options=["planning", "experiment"],
                horizontal=True,
                key="cb_workflow",
                format_func=lambda x: "Plan from performance assumptions" if x == "planning" else "Decode an experiment",
            )

            with st.expander("How the two workflows differ", expanded=False):
                st.markdown(
                    r"""
        **Planning mode** starts from the applied current and the shared
        Faradaic-efficiency distribution. The molar production rate of product
        $i$ is
                    """
                )

                st.latex(
                    r"""
                    \dot{n}_i
                    =
                    \frac{I\,FE_i}{n_{e,i}F}
                    """
                )

                st.markdown(
                    r"""
        The total rate of CO₂ incorporated into all carbon-containing products is:
                    """
                )

                st.latex(
                    r"""
                    \dot{n}_{\mathrm{CO_2,product}}
                    =
                    \sum_i
                    \nu_{\mathrm{CO_2},i}\,
                    \dot{n}_i
                    """
                )

                st.markdown(
                    r"""
        where:

        - $I$ is the sum of the cell currents.
        - $FE_i$ is the fraction of current assigned to product $i$.
        - $n_{e,i}$ is the number of electrons transferred per product molecule.
        - $F$ is Faraday’s constant.
        - $\nu_{\mathrm{CO_2},i}$ is the number of CO₂ molecules incorporated per product molecule.

        You then specify carbonate/bicarbonate formation, product recovery,
        anode-side carbon recovery, and CO₂ recycle. CHEESE uses these assumptions
        to estimate carbon efficiency, fresh-feed demand, and the distribution of
        carbon among the different pathways.

        ---

        **Experimental mode** starts from the measured CO₂ inlet flow
        $V_1$, measured dry cathode outlet flow $V_2$, and the outlet
        composition measured by GC.

        For an outlet containing only CO₂, CO, and H₂, the leftover CO₂ flow is:
                    """
                )

                st.latex(
                    r"""
                    V_{\mathrm{CO_2,leftover}}
                    =
                    V_2
                    \left(
                    1-c_{\mathrm{CO}}-c_{\mathrm{H_2}}
                    \right)
                    """
                )

                st.markdown(
                    r"""
        The CO₂-equivalent carbon converted to CO is:
                    """
                )

                st.latex(
                    r"""
                    V_{\mathrm{CO_2,converted}}
                    =
                    V_2c_{\mathrm{CO}}
                    """
                )

                st.markdown(
                    r"""
        The residual CO₂ loss obtained from the carbon balance is:
                    """
                )

                st.latex(
                    r"""
                    V_{\mathrm{CO_2,loss}}
                    =
                    V_1
                    -
                    V_{\mathrm{CO_2,leftover}}
                    -
                    V_{\mathrm{CO_2,converted}}
                    """
                )

                st.markdown(
                    r"""
        Substituting the expressions for leftover CO₂ and converted CO₂ gives:
                    """
                )

                st.latex(
                    r"""
                    V_{\mathrm{CO_2,loss}}
                    =
                    V_1-V_2+V_2c_{\mathrm{H_2}}
                    """
                )

                st.markdown(
                    r"""
        Include measured CH₄, C₂H₄ and liquid-product carbon where applicable.
        Correct the residual for salt formation, dissolved-carbon accumulation,
        product crossover and other identified losses. Count each pathway once.
        Use measured anode CO₂ as an independent check on the inferred crossover.

        The experimentally calculated residual should initially be interpreted as
        **unaccounted CO₂-equivalent carbon loss**. It represents inorganic-carbon
        crossover only after other possible carbon-loss pathways have been ruled
        out or explicitly corrected.
                    """
                )

            st.markdown("### 1. Electrochemical operating point")
            c1, c2, c3, c4 = st.columns(4)
            with c1:
                cb_area = st.number_input("Active area per unit", min_value=0.0, step=operating_input_step("cb", "area_m2", 5.0), key="cb_area", format="%.6g", on_change=sync_operating_from_tab, args=("cb", "area_m2"))
                cb_area_unit = st.selectbox("Area unit", ["cm²", "m²"], index=0, key="cb_area_unit", on_change=change_operating_unit, args=("cb", "area_m2"))
            with c2:
                cb_j = st.number_input("Current density", min_value=0.0, step=operating_input_step("cb", "j_A_m2", 10.0), key="cb_j", format="%.6g", on_change=sync_operating_from_tab, args=("cb", "j_A_m2"))
                cb_j_unit = st.selectbox("j units", ["mA/cm²", "A/cm²", "A/m²"], index=0, key="cb_j_unit", on_change=change_operating_unit, args=("cb", "j_A_m2"))
            with c3:
                cb_V = st.number_input("Cell voltage (V)", min_value=0.0, step=0.1, key="cb_V", on_change=sync_operating_from_tab, args=("cb", "V"))
            with c4:
                cb_units = n_units_global if use_stack_global else 1
                st.info(f"Using global stack setting: **{cb_units} unit(s)**")

            cb_fe_map = fe_grid_inputs("cb", PRODUCT_LIST, title="Shared Faradaic-efficiency split (%)", per_row=4)

            cb_inp = ElectrolyzerInputs(
                area_value=cb_area,
                area_unit=cb_area_unit,
                j_value=cb_j,
                j_unit=cb_j_unit,
                V_cell=cb_V,
                fe_map_pct=cb_fe_map,
                n_units=cb_units,
                molar_vol_L=mv_L_per_mol,
            )
            cb_core = compute_core_products(cb_inp)
            product_carbon_slpm = cb_core["CO2_min_slpm"]

            if carbon_workflow == "planning":
                st.markdown("### 2. Feed and assumed carbon pathways")
                feed_left, feed_right = st.columns([1, 2])
                with feed_left:
                    if st.session_state.get("cb_feed_mode") in {"Stoich (S)", "Inlet flow (SLPM)", "Inlet flow (SCCM)"}:
                        st.session_state["cb_feed_mode"] = "stoich" if st.session_state["cb_feed_mode"] == "Stoich (S)" else "inlet"
                    cb_feed_mode = st.radio(
                        "CO₂ feed input mode",
                        options=["stoich", "inlet"],
                        horizontal=True,
                        key="cb_feed_mode",
                        format_func=lambda x: "Stoich (S)" if x == "stoich" else f"Inlet flow ({GAS_FLOW_UNIT})",
                    )
                    if cb_feed_mode == "stoich":
                        cb_S = st.number_input("Stoich S based on product carbon", min_value=1.0, step=0.1, key="cb_S", on_change=sync_operating_from_tab, args=("cb", "S"))
                        cb_feed_slpm = cb_S * product_carbon_slpm
                    else:
                        cb_feed_display = gas_flow_number_input("Gross CO₂ inlet", default_slpm=10.0, step_slpm=0.5, key="cb_inlet")
                        cb_feed_slpm = display_to_slpm(cb_feed_display)
                        cb_S = cb_feed_slpm / max(product_carbon_slpm, EPS) if product_carbon_slpm > EPS else np.inf

                with feed_right:
                    p1, p2, p3 = st.columns(3)
                    with p1:
                        carbonate_ratio_pct = st.number_input(
                            "Carbonate/bicarbonate loss (% of product-bound carbon)",
                            min_value=0.0, value=50.0, step=5.0, key="cb_carbonate_ratio",
                            help="100% means one additional mole of CO₂ is diverted to carbonate/bicarbonate per mole of CO₂ incorporated into products. This is numerically equivalent to R₁ = 1 in the CO-only experimental model.",
                        )
                        dissolved_feed_pct = st.number_input(
                            "Dissolved/unaccounted carbon (% of gross feed)",
                            min_value=0.0, max_value=100.0, value=0.0, step=1.0, key="cb_dissolved_pct",
                        )
                    with p2:
                        product_recovery_pct = st.number_input(
                            "Carbonaceous-product recovery (%)",
                            min_value=0.0, max_value=100.0, value=100.0, step=1.0, key="cb_product_recovery",
                            help="Accounts for product crossover, incomplete capture, or downstream product loss.",
                        )
                        anode_recovery_pct = st.number_input(
                            "Anode CO₂ recovery from carbonate (%)",
                            min_value=0.0, max_value=100.0, value=0.0, step=5.0, key="cb_anode_recovery",
                        )
                    with p3:
                        unreacted_recycle_pct = st.number_input(
                            "Unreacted CO₂ recovered for recycle (%)",
                            min_value=0.0, max_value=100.0, value=0.0, step=5.0, key="cb_recycle_recovery",
                        )
                        st.caption("Recycle and anode recovery reduce fresh-feed demand; they do not change the gross single-pass balance.")

                carbonate_slpm = product_carbon_slpm * carbonate_ratio_pct / 100.0
                dissolved_slpm = cb_feed_slpm * dissolved_feed_pct / 100.0
                required_before_unreacted_slpm = product_carbon_slpm + carbonate_slpm + dissolved_slpm
                feasible_carbon_balance = cb_feed_slpm + EPS >= required_before_unreacted_slpm

                required_minimum_feed_slpm = minimum_gross_feed_slpm(
                    product_carbon_slpm, carbonate_ratio_pct / 100.0, dissolved_feed_pct / 100.0
                )
                if product_carbon_slpm <= EPS:
                    st.info("A product-based carbon balance requires positive carbon-product formation.")
                elif not np.isfinite(required_minimum_feed_slpm):
                    st.error("A 100% dissolved/unaccounted loss leaves no carbon for products.")
                elif not feasible_carbon_balance:
                    st.error(
                        f"Minimum feasible feed = {format_gas_flow(required_minimum_feed_slpm)} "
                        f"{GAS_FLOW_UNIT}. Maximum product-forming utilization = "
                        f"{100 * product_carbon_slpm / required_minimum_feed_slpm:.1f}%."
                    )
                else:
                    unreacted_slpm = max(0.0, cb_feed_slpm - required_before_unreacted_slpm)
                    recovered_product_slpm = product_carbon_slpm * product_recovery_pct / 100.0
                    product_loss_slpm = product_carbon_slpm - recovered_product_slpm
                    anode_recovered_slpm = carbonate_slpm * anode_recovery_pct / 100.0
                    net_carbonate_loss_slpm = carbonate_slpm - anode_recovered_slpm
                    recycle_slpm = unreacted_slpm * unreacted_recycle_pct / 100.0
                    purge_slpm = unreacted_slpm - recycle_slpm
                    net_fresh_feed_slpm = max(cb_feed_slpm - anode_recovered_slpm - recycle_slpm, EPS)

                    single_pass_recovered_ce = recovered_product_slpm / max(cb_feed_slpm, EPS)
                    cathodic_carbon_selectivity = product_carbon_slpm / max(product_carbon_slpm + carbonate_slpm, EPS)
                    overall_fresh_ce = recovered_product_slpm / max(net_fresh_feed_slpm, EPS)
                    gross_co2_consumption = (product_carbon_slpm + carbonate_slpm + dissolved_slpm) / max(cb_feed_slpm, EPS)

                    carbon_product_mass_kg_h = 0.0
                    for p in PRODUCT_LIST:
                        if PRODUCT_MAP[p]["co2_per_mol"] > 0:
                            n_p = cb_core.get(f"{p}_mol_s", 0.0)
                            carbon_product_mass_kg_h += n_p * PRODUCT_MAP[p]["MW (g/mol)"] * 3600.0 / 1000.0
                    recovered_product_mass_kg_h = carbon_product_mass_kg_h * product_recovery_pct / 100.0
                    fresh_co2_mol_s = slpm_to_mol_s(net_fresh_feed_slpm, mv_L_per_mol)
                    fresh_co2_kg_h = fresh_co2_mol_s * MW_CO2_G_MOL * 3600.0 / 1000.0
                    kg_co2_per_kg_product = fresh_co2_kg_h / recovered_product_mass_kg_h if recovered_product_mass_kg_h > EPS else np.nan

                    st.markdown("### 3. Carbon-efficiency results")
                    m1, m2, m3, m4 = st.columns(4)
                    with m1: st.metric("Recovered single-pass CE", f"{100*single_pass_recovered_ce:.1f}%")
                    with m2: st.metric("Cathodic carbon selectivity", f"{100*cathodic_carbon_selectivity:.1f}%")
                    with m3: st.metric("Overall fresh-feed CE", f"{100*overall_fresh_ce:.1f}%")
                    with m4: st.metric("Gross CO₂ consumption", f"{100*gross_co2_consumption:.1f}%")

                    m5, m6, m7, m8 = st.columns(4)
                    with m5: st.metric(f"Gross CO₂ feed ({GAS_FLOW_UNIT})", format_gas_flow(cb_feed_slpm))
                    with m6: st.metric(f"Net fresh CO₂ ({GAS_FLOW_UNIT})", format_gas_flow(net_fresh_feed_slpm))
                    with m7: st.metric("Recovered carbon products", f"{recovered_product_mass_kg_h:,.4f} kg/h")
                    with m8: st.metric("Fresh CO₂ / recovered product", "—" if np.isnan(kg_co2_per_kg_product) else f"{kg_co2_per_kg_product:,.3f} kg/kg")
                    st.caption(
                        f"Product-forming utilization = {100 * product_carbon_slpm / cb_feed_slpm:.1f}%. "
                        f"Minimum feasible feed = {format_gas_flow(required_minimum_feed_slpm)} "
                        f"{GAS_FLOW_UNIT}. Maximum product-forming utilization = "
                        f"{100 * product_carbon_slpm / required_minimum_feed_slpm:.1f}%. "
                        "Both CE values use recovered products. Cathodic selectivity uses "
                        "formed product carbon divided by product plus carbonate/bicarbonate carbon."
                    )

                    sankey_labels = [
                        "Gross CO₂ feed", "Product-bound carbon", "Carbonate / bicarbonate",
                        "Dissolved / unaccounted", "Unreacted CO₂", "Recovered product",
                        "Product crossover / loss", "Recovered anode CO₂", "Net carbonate loss",
                        "Recycle CO₂", "Purge CO₂",
                    ]
                    sankey_source = [0, 1, 1, 0, 2, 2, 0, 0, 4, 4]
                    sankey_target = [1, 5, 6, 2, 7, 8, 3, 4, 9, 10]
                    sankey_values_slpm = [
                        product_carbon_slpm, recovered_product_slpm, product_loss_slpm,
                        carbonate_slpm, anode_recovered_slpm, net_carbonate_loss_slpm,
                        dissolved_slpm, unreacted_slpm, recycle_slpm, purge_slpm,
                    ]
                    sankey_fig = make_sankey_figure(
                        labels=sankey_labels,
                        source=sankey_source,
                        target=sankey_target,
                        values_slpm=sankey_values_slpm,
                        node_colors=[
                            "#176B68", "#4C78A8", "#E3A33B", "#8D6E63", "#90A4AE",
                            "#2E8B57", "#D95F59", "#59A14F", "#C17C00", "#3B8EA5", "#7F8C8D",
                        ],
                        link_colors=[
                            "rgba(76,120,168,0.48)", "rgba(46,139,87,0.52)", "rgba(217,95,89,0.48)",
                            "rgba(227,163,59,0.52)", "rgba(89,161,79,0.50)", "rgba(193,124,0,0.48)",
                            "rgba(141,110,99,0.45)", "rgba(144,164,174,0.45)", "rgba(59,142,165,0.50)",
                            "rgba(127,140,141,0.45)",
                        ],
                        title="Planned carbon pathways on a CO₂-equivalent molar-flow basis",
                    )
                    st.plotly_chart(sankey_fig, use_container_width=True, config={"displayModeBar": False, "responsive": True})

                    carbon_rows = [
                        ("Gross CO₂ feed", cb_feed_slpm),
                        ("Product-bound carbon", product_carbon_slpm),
                        ("Recovered product carbon", recovered_product_slpm),
                        ("Product crossover / recovery loss", product_loss_slpm),
                        ("Carbonate / bicarbonate carbon", carbonate_slpm),
                        ("Recovered anode CO₂", anode_recovered_slpm),
                        ("Net carbonate loss", net_carbonate_loss_slpm),
                        ("Dissolved / unaccounted carbon", dissolved_slpm),
                        ("Unreacted CO₂", unreacted_slpm),
                        ("Recycle CO₂", recycle_slpm),
                        ("Purge CO₂", purge_slpm),
                        ("Net fresh CO₂ requirement", net_fresh_feed_slpm),
                    ]
                    carbon_df = pd.DataFrame({
                        "Carbon pathway": [r[0] for r in carbon_rows],
                        f"CO₂-equivalent flow ({GAS_FLOW_UNIT})": [slpm_to_display(r[1]) for r in carbon_rows],
                        "mol CO₂-eq/s": [slpm_to_mol_s(r[1], mv_L_per_mol) for r in carbon_rows],
                    })
                    with st.expander("View and download carbon-flow table", expanded=False):
                        st.dataframe(carbon_df, hide_index=True, use_container_width=True)
                        st.download_button(
                            "Download carbon balance (CSV)",
                            data=carbon_df.to_csv(index=False).encode("utf-8"),
                            file_name="cheese_carbon_balance_planning.csv",
                            mime="text/csv",
                            key="cb_download",
                        )

                    with st.expander("Actual wet-flow interpretation for this carbon case", expanded=False):
                        actual_cb_in, cb_water_pct, cb_actual_warn = standard_dry_to_actual_wet_lpm(
                            cb_feed_slpm, gas_temperature_C, gas_inlet_pressure_bar_abs, gas_relative_humidity_pct
                        )
                        ac1, ac2, ac3 = st.columns(3)
                        with ac1: st.metric("Actual wet gross inlet", f"{actual_cb_in:,.3f} L/min")
                        with ac2: st.metric("Inlet pressure", f"{gas_inlet_pressure_bar_abs:.3f} bar(a)")
                        with ac3: st.metric("Water vapor", f"{cb_water_pct:.2f} vol%")
                        if cb_actual_warn:
                            st.warning(cb_actual_warn)

            else:
                st.markdown("### 2. Measured cathode gas balance")
                st.caption("Use dry, standard-basis inlet and outlet flows referenced to the same STP/SATP basis. GC composition should correspond to the outlet-flow measurement interval.")

                ex1, ex2, ex3 = st.columns(3)
                with ex1:
                    exp_v1_display = gas_flow_number_input("V₁ — CO₂ inlet", default_slpm=0.100, step_slpm=0.005, key="exp_v1")
                    exp_v1_slpm = display_to_slpm(exp_v1_display)
                    exp_v2_display = gas_flow_number_input("V₂ — total cathode outlet", default_slpm=0.090, step_slpm=0.005, key="exp_v2")
                    exp_v2_slpm = display_to_slpm(exp_v2_display)
                with ex2:
                    exp_co_pct = st.number_input("CO in cathode outlet (mol%)", min_value=0.0, max_value=100.0, value=10.0, step=0.5, key="exp_co_pct")
                    exp_h2_pct = st.number_input("H₂ in cathode outlet (mol%)", min_value=0.0, max_value=100.0, value=2.0, step=0.5, key="exp_h2_pct")
                with ex3:
                    st.metric("Summed cell current used", f"{cb_core['I_total_A']:,.3f} A")
                    st.metric("Current density", f"{cb_j:,.2f} {cb_j_unit}")
                    st.caption("GC-derived FE values below use this summed cell current.")

                with st.expander("Advanced products and corrections", expanded=False):
                    st.markdown("**Additional measured outlet species**")
                    a1, a2, a3 = st.columns(3)
                    with a1:
                        exp_ch4_pct = st.number_input("CH₄ in cathode outlet (mol%)", min_value=0.0, max_value=100.0, value=0.0, step=0.1, key="exp_ch4_pct")
                    with a2:
                        exp_c2h4_pct = st.number_input("C₂H₄ in cathode outlet (mol%)", min_value=0.0, max_value=100.0, value=0.0, step=0.1, key="exp_c2h4_pct")
                    with a3:
                        exp_other_gas_pct = st.number_input(
                            "Other carbon-free gases (mol%)", min_value=0.0, max_value=100.0,
                            value=0.0, step=0.1, key="exp_other_gas_pct",
                            help="For example, N₂ or O₂. These gases displace CO₂ but add no product carbon."
                        )

                    st.markdown("**CO₂-equivalent carbon corrections**")
                    st.caption(
                        f"Enter carbon flows in {GAS_FLOW_UNIT} of CO₂ equivalent. "
                        "For a separately quantified product vapor absent from the gas list, "
                        "subtract its dry flow from V₂ and renormalize all remaining mole fractions "
                        "to that reduced flow. Include its carbon once with liquid-product carbon. "
                        "Exclude any carbon already entered as a crossover correction. "
                        "If a gas remains unidentified, resolve it before interpreting the residual."
                    )
                    b1, b2, b3 = st.columns(3)
                    with b1:
                        exp_liquid_carbon_display = gas_flow_number_input("Liquid-product carbon", default_slpm=0.0, step_slpm=0.001, key="exp_liquid_carbon")
                        exp_salt_display = gas_flow_number_input("Carbon retained as salt", default_slpm=0.0, step_slpm=0.001, key="exp_salt_carbon")
                    with b2:
                        exp_dissolved_display = gas_flow_number_input("Dissolved-carbon accumulation", default_slpm=0.0, step_slpm=0.001, key="exp_dissolved_carbon")
                        exp_product_xover_display = gas_flow_number_input("Measured product crossover", default_slpm=0.0, step_slpm=0.001, key="exp_product_crossover")
                    with b3:
                        exp_other_loss_display = gas_flow_number_input("Other identified carbon loss", default_slpm=0.0, step_slpm=0.001, key="exp_other_loss")
                        exp_anode_co2_display = gas_flow_number_input("Directly measured anode CO₂", default_slpm=0.0, step_slpm=0.001, key="exp_anode_co2")

                # Defaults are required because Streamlit only instantiates advanced widgets after the expander content executes.
                exp_ch4_pct = float(st.session_state.get("exp_ch4_pct", 0.0))
                exp_c2h4_pct = float(st.session_state.get("exp_c2h4_pct", 0.0))
                exp_other_gas_pct = float(st.session_state.get("exp_other_gas_pct", 0.0))
                exp_liquid_carbon_slpm = display_to_slpm(float(st.session_state.get("exp_liquid_carbon", 0.0)))
                exp_salt_slpm = display_to_slpm(float(st.session_state.get("exp_salt_carbon", 0.0)))
                exp_dissolved_slpm = display_to_slpm(float(st.session_state.get("exp_dissolved_carbon", 0.0)))
                exp_product_xover_slpm = display_to_slpm(float(st.session_state.get("exp_product_crossover", 0.0)))
                exp_other_loss_slpm = display_to_slpm(float(st.session_state.get("exp_other_loss", 0.0)))
                exp_anode_co2_slpm = display_to_slpm(float(st.session_state.get("exp_anode_co2", 0.0)))

                c_co = exp_co_pct / 100.0
                c_h2 = exp_h2_pct / 100.0
                c_ch4 = exp_ch4_pct / 100.0
                c_c2h4 = exp_c2h4_pct / 100.0
                c_other = exp_other_gas_pct / 100.0
                measured_nonco2_fraction = c_co + c_h2 + c_ch4 + c_c2h4 + c_other

                if measured_nonco2_fraction > 1.0 + 1e-9:
                    st.error(f"Measured non-CO₂ outlet composition sums to {100*measured_nonco2_fraction:.1f}%. It must be ≤100%.")
                elif exp_v1_slpm <= EPS or exp_v2_slpm <= EPS:
                    st.error("Both V₁ and V₂ must be greater than zero.")
                else:
                    co2_leftover_slpm = exp_v2_slpm * max(0.0, 1.0 - measured_nonco2_fraction)
                    co_slpm = exp_v2_slpm * c_co
                    h2_slpm = exp_v2_slpm * c_h2
                    ch4_slpm = exp_v2_slpm * c_ch4
                    c2h4_slpm = exp_v2_slpm * c_c2h4
                    gas_product_carbon_slpm = co_slpm + ch4_slpm + 2.0 * c2h4_slpm
                    total_product_carbon_slpm = gas_product_carbon_slpm + exp_liquid_carbon_slpm
                    residual_loss_slpm = exp_v1_slpm - co2_leftover_slpm - total_product_carbon_slpm
                    identified_non_xover_slpm = exp_salt_slpm + exp_dissolved_slpm + exp_product_xover_slpm + exp_other_loss_slpm
                    corrected_inorganic_xover_slpm = residual_loss_slpm - identified_non_xover_slpm

                    productive_conversion = total_product_carbon_slpm / max(exp_v1_slpm, EPS)
                    gross_co2_consumption_exp = (total_product_carbon_slpm + residual_loss_slpm) / max(exp_v1_slpm, EPS)
                    def decoder_ratio(numerator, denominator, percent=False):
                        if denominator <= EPS:
                            return "—"
                        value = numerator / denominator
                        return f"{100 * value:.1f}%" if percent else f"{value:.3f}"

                    product_C = total_product_carbon_slpm
                    consumed_C = product_C + residual_loss_slpm
                    residual_carbon_selectivity = decoder_ratio(product_C, consumed_C, percent=True)
                    r1 = decoder_ratio(residual_loss_slpm, product_C)
                    r2 = decoder_ratio(residual_loss_slpm, product_C + h2_slpm)
                    r1_corrected = decoder_ratio(corrected_inorganic_xover_slpm, product_C)
                    stoi_actual = decoder_ratio(exp_v1_slpm - residual_loss_slpm, product_C)
                    stoi_gross = decoder_ratio(exp_v1_slpm, product_C)

                    if residual_loss_slpm < -1e-9:
                        st.error("The inferred carbon loss is negative. Check inlet/outlet flow calibration, wet-versus-dry basis, GC normalization, leakage, and time alignment.")
                    if corrected_inorganic_xover_slpm < -1e-9:
                        st.warning("Entered corrections exceed the inferred residual loss. The corrected inorganic-carbon crossover is negative, indicating inconsistent measurements or double counting.")

                    st.markdown("### 3. Experimental carbon balance")
                    st.caption(
                        "A dash indicates an undefined ratio. The corrected residual estimates "
                        "inorganic crossover only if other losses have been accounted for."
                    )
                    x1, x2, x3, x4 = st.columns(4)
                    x1.metric(f"CO₂ leftover ({GAS_FLOW_UNIT})", format_gas_flow(co2_leftover_slpm))
                    x2.metric(f"Product carbon ({GAS_FLOW_UNIT} CO₂-eq)", format_gas_flow(product_C))
                    x3.metric(f"Residual CO₂ loss ({GAS_FLOW_UNIT} CO₂-eq)", format_gas_flow(residual_loss_slpm))
                    x4.metric(f"Corrected residual ({GAS_FLOW_UNIT} CO₂-eq)", format_gas_flow(corrected_inorganic_xover_slpm))

                    x5, x6, x7, x8 = st.columns(4)
                    x5.metric("R₁ = loss / product carbon", r1)
                    x6.metric("R₂ = loss / (product + H₂)", r2)
                    x7.metric("Actual stoichiometry", stoi_actual)
                    x8.metric("Gross CO₂ consumption", f"{100*gross_co2_consumption_exp:.1f}%")

                    x9, x10, x11, x12 = st.columns(4)
                    x9.metric("Productive CO₂ conversion", f"{100*productive_conversion:.1f}%")
                    x10.metric("Residual carbon selectivity", residual_carbon_selectivity)
                    x11.metric("Gross stoichiometry", stoi_gross)
                    x12.metric("Corrected residual / product", r1_corrected)

                    if exp_anode_co2_slpm > EPS:
                        if corrected_inorganic_xover_slpm > EPS:
                            fraction = exp_anode_co2_slpm / corrected_inorganic_xover_slpm
                            st.info(
                                f"Measured anode CO₂ is {100*fraction:.1f}% of the corrected residual. "
                                "Check dissolved carbon, gas holdup and timing before interpreting this ratio."
                            )
                        else:
                            st.info("The anode CO₂ ratio requires a positive corrected residual.")

                    # GC-derived FE check for measured gas products.
                    measured_product_flows = {"CO": co_slpm, "H₂": h2_slpm, "CH₄": ch4_slpm, "C₂H₄": c2h4_slpm}
                    fe_check_rows = []
                    for product, flow_slpm in measured_product_flows.items():
                        n_dot = slpm_to_mol_s(flow_slpm, mv_L_per_mol)
                        fe_gc = (
                            100.0 * n_dot * PRODUCT_MAP[product]["nₑ⁻ to product"] * F / cb_core["I_total_A"]
                            if cb_core["I_total_A"] > EPS else np.nan
                        )
                        fe_check_rows.append({
                            "Product": product,
                            "FE (%)": cb_fe_map.get(product, 0.0),
                            "GC-derived FE (%)": fe_gc,
                            "Difference (points)": fe_gc - cb_fe_map.get(product, 0.0),
                            f"Measured flow ({GAS_FLOW_UNIT})": slpm_to_display(flow_slpm),
                        })
                    fe_check_df = pd.DataFrame(fe_check_rows)
                    with st.expander("Compare GC-derived FE with the FE", expanded=False):
                        st.dataframe(
                            fe_check_df,
                            hide_index=True,
                            use_container_width=True,
                            column_config={
                                "FE (%)": st.column_config.NumberColumn(format="%.2f"),
                                "GC-derived FE (%)": st.column_config.NumberColumn(format="%.2f"),
                                "Difference (points)": st.column_config.NumberColumn(format="%+.2f"),
                                f"Measured flow ({GAS_FLOW_UNIT})": st.column_config.NumberColumn(format="%.4f"),
                            },
                        )
                        st.caption(
                            "GC-derived FE requires positive current. Check outlet-flow calibration, "
                            "GC normalization, reference conditions, leakage and timing. Missing liquid "
                            "products affect closure but do not by themselves change an individual gas FE."
                        )

                    if residual_loss_slpm >= -1e-9 and corrected_inorganic_xover_slpm >= -1e-9:
                        corrected_for_plot = max(0.0, corrected_inorganic_xover_slpm)
                        sankey_labels_exp = [
                            "CO₂ inlet", "Product carbon", "CO₂ leftover", "Residual carbon loss",
                            "Corrected residual", "Salt carbon", "Dissolved accumulation",
                            "Product crossover", "Other identified loss",
                        ]
                        sankey_source_exp = [0, 0, 0, 3, 3, 3, 3, 3]
                        sankey_target_exp = [1, 2, 3, 4, 5, 6, 7, 8]
                        sankey_values_exp = [
                            total_product_carbon_slpm, co2_leftover_slpm, max(0.0, residual_loss_slpm),
                            corrected_for_plot, exp_salt_slpm, exp_dissolved_slpm,
                            exp_product_xover_slpm, exp_other_loss_slpm,
                        ]
                        sankey_exp = make_sankey_figure(
                            labels=sankey_labels_exp,
                            source=sankey_source_exp,
                            target=sankey_target_exp,
                            values_slpm=sankey_values_exp,
                            node_colors=[
                                "#176B68", "#2E8B57", "#90A4AE", "#E3A33B", "#C17C00",
                                "#8D6E63", "#7E57C2", "#D95F59", "#7F8C8D",
                            ],
                            link_colors=[
                                "rgba(46,139,87,0.52)", "rgba(144,164,174,0.48)", "rgba(227,163,59,0.52)",
                                "rgba(193,124,0,0.52)", "rgba(141,110,99,0.48)", "rgba(126,87,194,0.45)",
                                "rgba(217,95,89,0.48)", "rgba(127,140,141,0.45)",
                            ],
                            title="Experimentally decoded cathode carbon balance",
                        )
                        st.plotly_chart(sankey_exp, use_container_width=True, config={"displayModeBar": False, "responsive": True})

                    experimental_rows = [
                        ("CO₂ inlet V₁", exp_v1_slpm),
                        ("Cathode outlet V₂ used in balance", np.nan),
                        ("CO₂ leftover", co2_leftover_slpm),
                        ("Listed gas-product carbon", gas_product_carbon_slpm),
                        ("Liquid and separately quantified product carbon", exp_liquid_carbon_slpm),
                        ("Total product carbon", total_product_carbon_slpm),
                        ("Residual CO₂ loss", residual_loss_slpm),
                        ("Salt carbon", exp_salt_slpm),
                        ("Dissolved-carbon accumulation", exp_dissolved_slpm),
                        ("Product crossover", exp_product_xover_slpm),
                        ("Other identified carbon loss", exp_other_loss_slpm),
                        ("Corrected residual", corrected_inorganic_xover_slpm),
                        ("Directly measured anode CO₂", exp_anode_co2_slpm),
                    ]
                    experimental_df = pd.DataFrame({
                        "Measured or inferred pathway": [r[0] for r in experimental_rows],
                        f"CO₂-equivalent flow ({GAS_FLOW_UNIT})": [slpm_to_display(r[1]) for r in experimental_rows],
                        "mol CO₂-eq/s": [slpm_to_mol_s(r[1], mv_L_per_mol) for r in experimental_rows],
                    })
                    experimental_df[f"Physical gas flow ({GAS_FLOW_UNIT})"] = np.nan
                    experimental_df.loc[1, f"Physical gas flow ({GAS_FLOW_UNIT})"] = slpm_to_display(exp_v2_slpm)
                    with st.expander("View equations, table, and download", expanded=False):
                        st.latex(r"V_{\mathrm{CO_2,left}}=V_2(1-c_{CO}-c_{H_2}-c_{CH_4}-c_{C_2H_4}-c_{other})")
                        st.latex(r"V_P=V_2(c_{CO}+c_{CH_4}+2c_{C_2H_4})+V_{P,\ell}")
                        st.latex(r"V_L=V_1-V_{\mathrm{CO_2,left}}-V_P")
                        st.latex(r"V_{\mathrm{corr}}=V_L-V_{salt}-V_{dissolved}-V_{product\ xover}-V_{other\ loss}")
                        st.dataframe(experimental_df, hide_index=True, use_container_width=True)
                        st.download_button(
                            "Download experimental crossover balance (CSV)",
                            data=experimental_df.to_csv(index=False).encode("utf-8"),
                            file_name="cheese_experimental_crossover_decoder.csv",
                            mime="text/csv",
                            key="exp_download",
                        )

            st.markdown("---")
            st.markdown("### Product-specific energy")
            st.caption(
                "Energy metrics use the entered FE split, current, and cell voltage above. "
                "In the experimental decoder, measured GC composition and inferred FEs are "
                "reported separately and do not replace these energy assumptions."
            )
            energy_df = product_specific_energy_rows(cb_core, cb_fe_map, cb_V)
            if energy_df.empty:
                st.info("Enter a nonzero FE to calculate product-specific energy metrics.")
            else:
                total_lhv_eff = energy_df["LHV efficiency contribution (%)"].sum(skipna=False)
                total_hhv_eff = energy_df["HHV efficiency contribution (%)"].sum(skipna=False)
                e1, e2, e3 = st.columns(3)
                with e1: st.metric("Stack power", f"{cb_core['I_total_A']*cb_V/1000.0:,.3f} kW")
                with e2: st.metric("Total LHV efficiency", "Unavailable" if pd.isna(total_lhv_eff) else f"{total_lhv_eff:.1f}%")
                with e3: st.metric("Total HHV efficiency", "Unavailable" if pd.isna(total_hhv_eff) else f"{total_hhv_eff:.1f}%")
                if pd.isna(total_lhv_eff) or pd.isna(total_hhv_eff):
                    st.info("Total heating-value efficiency requires positive stack power and heating values for every selected product. Missing contributions are not treated as zero.")
                st.dataframe(
                    energy_df,
                    hide_index=True,
                    use_container_width=True,
                    column_config={
                        "FE (%)": st.column_config.NumberColumn(format="%.1f"),
                        "Production (kg/h)": st.column_config.NumberColumn(format="%.5f"),
                        "Specific electricity (kWh/kg)": st.column_config.NumberColumn(format="%.2f"),
                        "Thermodynamic efficiency contribution (%)": st.column_config.NumberColumn(format="%.1f"),
                        "LHV efficiency contribution (%)": st.column_config.NumberColumn(format="%.1f"),
                        "HHV efficiency contribution (%)": st.column_config.NumberColumn(format="%.1f"),
                    },
                )
                st.caption(
                    "Specific electricity is total stack electricity divided by the production of each "
                    "product separately; it is not an allocation among coproducts and those values "
                    "must not be added. LHV/HHV contributions sum to stack efficiency when all "
                    "heating values are known. Formate uses formic-acid equivalents; acetate uses "
                    "acetic-acid equivalents. "
                    "Auxiliary power, separations, and product recovery are excluded."
                )

                with st.expander("Explore voltage × FE energy sensitivity", expanded=False):
                    energy_product = st.selectbox(
                        "Product", PRODUCT_LIST, index=0, key="cb_energy_product", format_func=product_label
                    )
                    st.caption(
                        "Each point assigns all stack DC electricity to the selected product before recovery. "
                        "The sweep varies its FE independently of the other product FEs."
                    )
                    es1, es2, es3, es4 = st.columns(4)
                    with es1:
                        V_min_s = st.number_input("Voltage min (V)", min_value=0.1, value=2.0, step=0.1, key="cb_Vmin")
                        V_max_s = st.number_input("Voltage max (V)", min_value=0.1, value=4.0, step=0.1, key="cb_Vmax")
                    with es2:
                        V_step_s = st.number_input("Voltage step (V)", min_value=0.01, value=0.1, step=0.05, key="cb_Vstep")
                    with es3:
                        FE_min_s = st.number_input("FE min (%)", min_value=1.0, max_value=100.0, value=20.0, step=5.0, key="cb_FEmin")
                        FE_max_s = st.number_input("FE max (%)", min_value=1.0, max_value=100.0, value=100.0, step=5.0, key="cb_FEmax")
                    with es4:
                        FE_step_s = st.number_input("FE step (%)", min_value=1.0, value=10.0, step=1.0, key="cb_FEstep")

                    if V_max_s < V_min_s or FE_max_s < FE_min_s:
                        st.warning("Maximum sensitivity values must be greater than or equal to minimum values.")
                    else:
                        props = PRODUCT_MAP[energy_product]
                        n_e = props["nₑ⁻ to product"]
                        MW_kg_mol = props["MW (g/mol)"] / 1000.0
                        rows_energy_sens = []
                        for V_s in np.arange(V_min_s, V_max_s + 1e-9, V_step_s):
                            for FE_s in np.arange(FE_min_s, FE_max_s + 1e-9, FE_step_s):
                                sec = n_e * F * V_s / ((FE_s / 100.0) * MW_kg_mol * 3.6e6)
                                rows_energy_sens.append({
                                    "Cell voltage (V)": round(float(V_s), 10),
                                    "FE (%)": round(float(FE_s), 10), "kWh/kg": sec
                                })
                        df_energy_sens = pd.DataFrame(rows_energy_sens)
                        energy_heat = alt.Chart(df_energy_sens).mark_rect().encode(
                            x=alt.X("Cell voltage (V):O", title="Cell voltage (V)"),
                            y=alt.Y("FE (%):O", title=f"{energy_product} FE (%)"),
                            color=alt.Color("kWh/kg:Q", title="kWh/kg"),
                            tooltip=["Cell voltage (V)", "FE (%)", alt.Tooltip("kWh/kg:Q", format=".2f")],
                        ).properties(height=390, title=f"{energy_product} specific electricity — lower is better")
                        st.altair_chart(energy_heat, use_container_width=True)

        # -------------------- Tab: Calc — Size Active Area from CO₂ Inlet & Stoich --------------------
        with tab_size, tab_validation_scope():
            st.subheader("Size Active Area from CO₂ Feed or a Production Target")

            units_used = n_units_global if use_stack_global else 1
            col1, col2, col3 = st.columns(3)
            with col1:
                sizing_basis = st.radio("Sizing basis", ["CO₂ inlet", "Product target"], key="sz_basis")
                if sizing_basis == "CO₂ inlet":
                    co2_in_display_sz = gas_flow_number_input(
                        "CO₂ Inlet", default_slpm=50.0, step_slpm=1.0, key="sz_inlet",
                    )
                    co2_in_slpm_sz = display_to_slpm(co2_in_display_sz)
                    if co2_in_slpm_sz <= EPS:
                        st.warning("Enter a positive CO₂ inlet to size from available feed.")
                        raise TabValidationError()
                else:
                    target_product_sz = st.selectbox("Target product", PRODUCT_LIST, key="sz_product",
                                                    format_func=friendly_product_name)
                    target_rate_sz = st.number_input("Target production rate", min_value=0.0,
                                                    value=1.0, step=0.1, key="sz_target_rate")
                    target_units_sz = ["mg/h", "g/h", "kg/h", "mmol/h", "mol/h"]
                    target_units_sz += (["SCCM", "SLPM"] if PRODUCT_MAP[target_product_sz]["Phase"] == "gas"
                                        else ["µL/min", "mL/h", "L/h"])
                    if st.session_state.get("sz_target_unit") not in target_units_sz:
                        st.session_state["sz_target_unit"] = "kg/h"
                    target_unit_sz = st.selectbox("Target rate unit", target_units_sz, key="sz_target_unit")
                    st.caption("Target is electrochemical production before recovery losses. "
                               "Liquid volumes are neat-product equivalents. Formate and acetate use the corresponding acid equivalents.")
                S_sz = st.number_input("Stoich S (inlet/min)", min_value=1.0, step=0.1, key="sz_S", on_change=sync_operating_from_tab, args=("sz", "S"))
            with col2:
                j_val_sz = st.number_input("Current density", min_value=0.0, step=operating_input_step("sz", "j_A_m2", 10.0), key="sz_j", format="%.6g", on_change=sync_operating_from_tab, args=("sz", "j_A_m2"))
                j_unit_sz = st.selectbox("j units", ["mA/cm²", "A/cm²", "A/m²"], index=0, key="sz_j_unit", on_change=change_operating_unit, args=("sz", "j_A_m2"))
                V_cell_sz = st.number_input("Cell voltage (V)", min_value=0.0, step=0.1, key="sz_V", on_change=sync_operating_from_tab, args=("sz", "V"))
            with col3:
                fe_map_sz = fe_grid_inputs("sz", PRODUCT_LIST, title="FE split (%)", per_row=3)

            j_A_m2_sz = to_A_per_m2(j_val_sz, j_unit_sz)
            if sizing_basis == "Product target":
                try:
                    target_mol_s_sz = product_rate_to_mol_s(target_product_sz, target_rate_sz,
                                                           target_unit_sz, mv_L_per_mol)
                    target_size_sz = size_from_product_rate(target_product_sz, target_mol_s_sz,
                                                            j_A_m2_sz, fe_map_sz, units_used)
                    target_core_sz = compute_core_products(ElectrolyzerInputs(
                        target_size_sz["area_per_cell_cm2"], "cm²", j_A_m2_sz, "A/m²",
                        V_cell_sz, fe_map_sz, units_used, mv_L_per_mol,
                    ))
                    co2_in_slpm_sz = target_core_sz["CO2_min_slpm"] * S_sz
                except ValueError as exc:
                    st.warning(str(exc))
                    raise TabValidationError()
            co2_min_slpm_sz = co2_in_slpm_sz / max(S_sz, EPS)
            co2_min_mol_s_sz = slpm_to_mol_s(co2_min_slpm_sz, mv_L_per_mol)

            denom = 0.0  # Σ FE_i * (CO2_per_i / n_e_i)
            for p in PRODUCT_LIST:
                fe_frac = fe_to_frac(fe_map_sz.get(p, 0.0))
                denom += fe_frac * PRODUCT_MAP[p]["co2_per_mol"] / max(PRODUCT_MAP[p]["nₑ⁻ to product"], EPS)

            if j_A_m2_sz <= EPS:
                st.error("Enter a positive current density to size an electrode.")
            elif sizing_basis == "Product target" and denom <= EPS:
                st.info("For a hydrogen-only target, use the target area below; CO₂ feed is zero.")
                st.metric("Required area per cell", f"{target_size_sz['area_per_cell_cm2']:,.2f} cm²")
                st.metric("Total active area", f"{target_size_sz['area_total_m2']*1e4:,.2f} cm²")
                st.metric("Electrical power", f"{target_size_sz['I_total_A']*V_cell_sz/1000:,.3f} kW")
            elif denom <= EPS:
                st.error("FE split yields zero carbon products (Σ FE_i·CO₂_per_i/n_e_i = 0). Increase FEs.")
            else:
                I_total_sz = co2_min_mol_s_sz * F / denom
                A_total_m2 = I_total_sz / max(j_A_m2_sz, EPS)
                A_total_cm2 = A_total_m2 * 1e4
                A_per_unit_m2 = A_total_m2 / max(units_used, 1)
                A_per_unit_cm2 = A_per_unit_m2 * 1e4

                # Product rates at this size (gas/liquid separated)
                gas_rows, liq_rows = [], []
                gas_total_slpm = 0.0
                for p in PRODUCT_LIST:
                    fe_frac = fe_to_frac(fe_map_sz.get(p, 0.0))
                    n_e = PRODUCT_MAP[p]["nₑ⁻ to product"]
                    n_p = prod_mol_s(I_total_sz, fe_frac, n_e)
                    if PRODUCT_MAP[p]["Phase"].lower() == "gas":
                        slpm_p = mol_s_to_slpm(n_p, mv_L_per_mol)
                        gas_rows.append((p, slpm_p))
                        gas_total_slpm += slpm_p
                    else:
                        kg_h, L_h = mflow_to_mass_and_vol(n_p, PRODUCT_MAP[p]["MW (g/mol)"], PRODUCT_MAP[p]["ρ_liq (kg/L)"])
                        liq_rows.append((p, n_p, kg_h, L_h if L_h else 0.0))

                P_total_kW_sz = (I_total_sz * V_cell_sz) / 1000.0
                util_sz = 1.0 / max(S_sz, EPS)

                show_cm2 = st.toggle("Display resultant area in cm²", value=False, key="sz_area_toggle")
                if show_cm2:
                    area_unit_label = "cm²"; total_area_display = A_total_cm2; per_unit_area_display = A_per_unit_cm2
                    fmt_total, fmt_per_unit = "{:,.0f}", "{:,.0f}"
                else:
                    area_unit_label = "m²"; total_area_display = A_total_m2; per_unit_area_display = A_per_unit_m2
                    fmt_total, fmt_per_unit = "{:.3f}", "{:.4f}"

                if 0 < total_area_display < (100 if show_cm2 else 0.1):
                    fmt_total = "{:.4g}"
                if 0 < per_unit_area_display < (100 if show_cm2 else 0.01):
                    fmt_per_unit = "{:.4g}"

                st.subheader("Sizing Results")
                c1, c2, c3 = st.columns(3)
                with c1:
                    st.metric(f"Total active area ({area_unit_label})", fmt_total.format(total_area_display))
                    current_text = f"{I_total_sz:.4g}" if 0 < I_total_sz < 1.0 else f"{I_total_sz:.1f}"
                    st.metric("Summed cell current (A)", current_text)
                with c2:
                    st.metric(f"Per-unit area ({area_unit_label})", fmt_per_unit.format(per_unit_area_display))
                    power_text = f"{P_total_kW_sz:.4g}" if 0 < P_total_kW_sz < 1.0 else f"{P_total_kW_sz:.2f}"
                    st.metric("Power (kW)", power_text)
                with c3:
                    st.metric(f"CO₂ Minimum ({GAS_FLOW_UNIT})", format_gas_flow(co2_min_slpm_sz))
                    st.metric("Utilization (%)", f"{util_sz*100:.1f}")
                if sizing_basis == "Product target":
                    area_text = f"{A_per_unit_cm2:.3f}" if A_per_unit_cm2 >= 0.001 else f"{A_per_unit_cm2:.4g}"
                    st.caption(f"For Durability, enter {area_text} cm² per unit at the same cell count.")

                st.subheader(f"Resulting Gas Products ({GAS_FLOW_UNIT})")
                if gas_rows:
                    colsG = st.columns(len(gas_rows))
                    for i, (p, slpm_p) in enumerate(gas_rows):
                        with colsG[i]: st.metric(p, format_gas_flow(slpm_p))
                    st.write(f"**Gas products total ({GAS_FLOW_UNIT})**: {format_gas_flow(gas_total_slpm)}")

                with st.expander("Actual wet inlet at measured gas conditions", expanded=False):
                    actual_sz_in, water_sz_pct, actual_sz_warn = standard_dry_to_actual_wet_lpm(
                        co2_in_slpm_sz, gas_temperature_C, gas_inlet_pressure_bar_abs, gas_relative_humidity_pct
                    )
                    as1, as2, as3 = st.columns(3)
                    with as1: st.metric("Actual wet inlet", f"{actual_sz_in:,.3f} L/min")
                    with as2: st.metric("Inlet pressure", f"{gas_inlet_pressure_bar_abs:.3f} bar(a)")
                    with as3: st.metric("Water vapor", f"{water_sz_pct:.2f} vol%")
                    if actual_sz_warn:
                        st.warning(actual_sz_warn)

                st.subheader(f"Resulting Liquid Products ({LIQUID_FLOW_UNIT})")
                if liq_rows:
                    df_liq_sz = pd.DataFrame([
                        {
                            "Product": product_label(p),
                            f"Production rate ({LIQUID_FLOW_UNIT})": liquid_rate_to_display(kg, Lh),
                            "mol/s": n,
                        }
                        for (p, n, kg, Lh) in liq_rows
                    ])
                    st.dataframe(
                        df_liq_sz, hide_index=True, use_container_width=True,
                        column_config={f"Production rate ({LIQUID_FLOW_UNIT})": st.column_config.NumberColumn(format="%.5g")},
                    )

        # -------------------- Tab: Sensitivity — CO₂ Utilization (Gas Only) --------------------
        with tab_s2, tab_validation_scope():
            st.subheader("Sensitivity: CO₂ Utilization (Gas flows & composition only)")

            col1, col2, col3 = st.columns(3)
            with col1:
                area_u = st.number_input("Area per unit (cm²)", min_value=0.0, step=operating_input_step("u", "area_m2", 5.0), key="u_area", format="%.6g", on_change=sync_operating_from_tab, args=("u", "area_m2"))
                j_u    = st.number_input("Current density (mA/cm²)", min_value=0.0, step=operating_input_step("u", "j_A_m2", 10.0), key="u_j", format="%.6g", on_change=sync_operating_from_tab, args=("u", "j_A_m2"))
                V_u    = st.number_input("Cell voltage (V)", min_value=0.0, step=0.1, key="u_V", on_change=sync_operating_from_tab, args=("u", "V"))
            with col2:
                fe_map_u = fe_grid_inputs("u", PRODUCT_LIST, title="FE split (%)", per_row=3)
                units_u = n_units_global if use_stack_global else 1
                st.info(f"Using global stack setting: {units_u} unit(s).")
            with col3:
                st.write(f"**Gas basis:** {mv_L_per_mol:.3f} L/mol")

            Umin = st.number_input("Utilization min (%)", min_value=1.0, max_value=100.0,
                                   value=20.0, step=1.0, key="u_min")
            Umax = st.number_input("Utilization max (%)", min_value=1.0, max_value=100.0,
                                   value=100.0, step=1.0, key="u_max")
            Ustep = st.number_input("Utilization step (%)", min_value=1.0, value=5.0, step=1.0, key="u_step")
            if not 1.0 <= Umin <= Umax <= 100.0:
                st.warning("Use 1% ≤ minimum utilization ≤ maximum utilization ≤ 100%.")
                raise TabValidationError()

            inp_u = ElectrolyzerInputs(
                area_value=area_u, area_unit="cm²", j_value=j_u, j_unit="mA/cm²",
                V_cell=V_u, fe_map_pct=fe_map_u,
                n_units=units_u, molar_vol_L=mv_L_per_mol,
            )
            core_u = compute_core_products(inp_u)
            if core_u["CO2_min_slpm"] <= EPS:
                st.info("A utilization sweep requires positive carbon-product formation.")
                raise TabValidationError()

            df_util = build_sensitivity_table_U(core_u, Umin, Umax, Ustep)

            value_vars_flows = [f"CO2 Outlet ({GAS_FLOW_UNIT})"] + [f"{p} ({GAS_FLOW_UNIT})" for p in GASES]
            df_flows = df_util.melt(
                id_vars=["Utilization (%)"],
                value_vars=value_vars_flows,
                var_name="Stream",
                value_name=GAS_FLOW_UNIT,
            )
            chart_flows = alt.Chart(df_flows).mark_line(point=True).encode(
                x=alt.X("Utilization (%):Q"),
                y=alt.Y(f"{GAS_FLOW_UNIT}:Q", title=f"Gas flow ({GAS_FLOW_UNIT})"),
                color="Stream:N",
                tooltip=["Utilization (%)", "Stream", GAS_FLOW_UNIT],
            ).properties(title=f"Outlet gas flows vs Utilization (%) [{GAS_FLOW_UNIT}]", height=320)

            df_sens_S = build_sensitivity_table_S(core_u, S_min=1.0, S_max=max(1.0, 1.0/(Umin/100.0)), S_step=0.5)
            value_vars_comp = ["CO2 vol%"] + [f"{p} vol%" for p in GASES]
            df_comp = df_sens_S.melt(id_vars=["Stoich S (inlet/min)"], value_vars=value_vars_comp, var_name="Species", value_name="vol%")
            chart_comp = alt.Chart(df_comp).mark_line(point=True).encode(
                x=alt.X("Stoich S (inlet/min):Q"),
                y=alt.Y("vol%:Q"),
                color="Species:N",
                tooltip=["Stoich S (inlet/min)","Species","vol%"]
            ).properties(title="Gas composition vs Stoich S", height=320)

            left, right = st.columns(2)
            with left:  st.altair_chart(chart_flows, use_container_width=True)
            with right: st.altair_chart(chart_comp,  use_container_width=True)

            st.download_button(
                "Download utilization sweep (CSV)",
                data=df_util.to_csv(index=False).encode("utf-8"),
                file_name="utilization_sweep_gas.csv",
                mime="text/csv",
                key="u_dl"
            )

        # -------------------- Tab: Sensitivity — Area × Stack / CO₂ Cap --------------------
        with tab_s3, tab_validation_scope():
            st.subheader(f"Sensitivity: Area × Stack (gas {GAS_FLOW_UNIT} + liquid {LIQUID_FLOW_UNIT}) + CO₂ Cap")

            col1, col2, col3 = st.columns(3)
            with col1:
                j_value1 = st.number_input("Current density", min_value=0.0, step=operating_input_step("axs", "j_A_m2", 10.0), key="axs_j", format="%.6g", on_change=sync_operating_from_tab, args=("axs", "j_A_m2"))
                j_unit1  = st.selectbox("j units", ["mA/cm²","A/cm²","A/m²"], index=0, key="axs_j_unit", on_change=change_operating_unit, args=("axs", "j_A_m2"))
                V_cell1  = st.number_input("Cell voltage (V)", min_value=0.0, step=0.1, key="axs_V", on_change=sync_operating_from_tab, args=("axs", "V"))
            with col2:
                fe_map1 = fe_grid_inputs("axs", PRODUCT_LIST, title="FE split (%)", per_row=3)
                S1 = st.number_input("Stoich S for sweep", min_value=1.0, step=0.1, key="axs_S", on_change=sync_operating_from_tab, args=("axs", "S"))
            with col3:
                area_min = st.number_input("Area per unit - min (cm²)", min_value=0.0, value=25.0, step=5.0, key="axs_area_min")
                area_max = st.number_input("Area per unit - max (cm²)", min_value=0.0, value=400.0, step=10.0, key="axs_area_max")
                area_step = st.number_input("Area step (cm²)", min_value=1.0, value=25.0, step=1.0, key="axs_area_step")
                n_min = st.number_input("# Units - min", min_value=1, value=1, step=1, key="axs_n_min")
                n_max = st.number_input("# Units - max", min_value=1, value=50, step=1, key="axs_n_max")
                n_step = st.number_input("# Units step", min_value=1, value=5, step=1, key="axs_n_step")

            if area_max < area_min or n_max < n_min:
                st.warning("Maximum area and cell count must be at least their corresponding minimum values.")
                raise TabValidationError()
            area_vals_cm2 = np.arange(area_min, area_max + 1e-9, area_step)
            n_vals = np.arange(n_min, n_max + 1, n_step)

            rows = []
            for area_cm2 in area_vals_cm2:
                area_m2 = area_cm2 * 1e-4
                j_A_m2 = to_A_per_m2(j_value1, j_unit1)
                I_unit = amps(area_m2, j_A_m2)
                for n_units1 in n_vals:
                    I_total = I_unit * n_units1

                    gas_slpm_map = {}
                    liq_rate_map = {}
                    co2_min_mol_s = 0.0

                    for p in PRODUCT_LIST:
                        fe_frac = fe_to_frac(fe_map1.get(p, 0.0))
                        n_e = PRODUCT_MAP[p]["nₑ⁻ to product"]
                        n_p = prod_mol_s(I_total, fe_frac, n_e)

                        if PRODUCT_MAP[p]["Phase"].lower() == "gas":
                            gas_slpm_map[p] = mol_s_to_slpm(n_p, mv_L_per_mol)
                        else:
                            kg_h, L_h = mflow_to_mass_and_vol(
                                n_p, PRODUCT_MAP[p]["MW (g/mol)"], PRODUCT_MAP[p]["ρ_liq (kg/L)"]
                            )
                            liq_rate_map[p] = liquid_rate_to_display(kg_h, L_h if L_h is not None else 0.0)

                        co2_min_mol_s += n_p * PRODUCT_MAP[p]["co2_per_mol"]

                    co2_min_slpm = mol_s_to_slpm(co2_min_mol_s, mv_L_per_mol)
                    co2_in_slpm = S1 * co2_min_slpm
                    P_total_kW = (I_total * V_cell1) / 1000.0

                    row = {
                        "Area_cm2": area_cm2,
                        "Units": int(n_units1),
                        f"CO2_min_{GAS_FLOW_UNIT}": slpm_to_display(co2_min_slpm),
                        f"CO2_in_{GAS_FLOW_UNIT}": slpm_to_display(co2_in_slpm),
                        "Power_kW": P_total_kW,
                    }
                    for p in GASES:
                        row[f"{p}_{GAS_FLOW_UNIT}"] = slpm_to_display(gas_slpm_map.get(p, 0.0))
                    for p in LIQUIDS:
                        row[f"{p}_liquid_rate"] = liq_rate_map.get(p, 0.0)
                    rows.append(row)

            df_grid = pd.DataFrame(rows)
            df_grid["Liquid rate unit"] = LIQUID_FLOW_UNIT
            df_grid["Dry gas unit"] = GAS_FLOW_UNIT
            df_grid["Dry gas reference"] = basis_label
            df_grid["Feed stoichiometry S"] = S1

            co2_min_grid_col = f"CO2_min_{GAS_FLOW_UNIT}"
            co2_in_grid_col = f"CO2_in_{GAS_FLOW_UNIT}"
            metric_choices = (
                [f"{p}_{GAS_FLOW_UNIT}" for p in GASES]
                + [f"{p}_liquid_rate" for p in LIQUIDS]
                + [co2_in_grid_col, co2_min_grid_col, "Power_kW"]
            )
            metric_labels = {f"{p}_{GAS_FLOW_UNIT}": f"{p} ({GAS_FLOW_UNIT})" for p in GASES}
            metric_labels.update({
                f"{p}_liquid_rate": f"{product_label(p)} ({LIQUID_FLOW_UNIT})" for p in LIQUIDS
            })
            metric_labels.update({
                co2_in_grid_col: f"CO₂ inlet ({GAS_FLOW_UNIT})",
                co2_min_grid_col: f"CO₂ minimum ({GAS_FLOW_UNIT})",
                "Power_kW": "Power (kW)",
            })
            if st.session_state.get("axs_metric") not in metric_choices:
                st.session_state["axs_metric"] = metric_choices[0]
            metric = st.selectbox(
                "Heatmap metric", metric_choices, index=0, key="axs_metric",
                format_func=lambda key: metric_labels.get(key, key),
            )
            heat = alt.Chart(df_grid).mark_rect().encode(
                x=alt.X("Area_cm2:O", title="Area per unit (cm²)"),
                y=alt.Y("Units:O", title="# of Units"),
                color=alt.Color(f"{metric}:Q", title=metric_labels.get(metric, metric)),
                tooltip=["Area_cm2","Units"] + metric_choices
            ).properties(height=420)
            st.altair_chart(heat, use_container_width=True)

            st.download_button(
                "Download Area×Stack grid (CSV)",
                data=df_grid.to_csv(index=False).encode("utf-8"),
                file_name="area_stack_grid.csv",
                mime="text/csv",
                key="axs_dl"
            )

            st.markdown("---")
            st.subheader("CO₂ Supply Cap (quick check)")
            co2_cap = gas_flow_number_input(
                "CO₂ supply cap",
                default_slpm=50.0,
                step_slpm=1.0,
                key="cap_cap",
            )

            if df_grid.empty:
                st.info("Enter a valid area and cell-count range to evaluate a supply cap.")
            else:
                cap_grid = apply_co2_supply_cap(df_grid, co2_cap, co2_min_grid_col, S1)
                feasible_now = int(cap_grid["Feasible at selected S"].sum())
                feasible_any = int(cap_grid["Feasible at some utilization"].sum())
                c1, c2, c3 = st.columns(3)
                with c1: st.metric(f"CO₂ supply cap ({GAS_FLOW_UNIT})", f"{co2_cap:,.3f}")
                with c2: st.metric("Feasible at selected S", f"{feasible_now:,} / {len(cap_grid):,}")
                with c3: st.metric("Feasible at some utilization", f"{feasible_any:,} / {len(cap_grid):,}")
                st.caption(
                    "An upper feed cap imposes a minimum utilization for each design: U ≥ product-forming CO₂ / cap. "
                    "A minimum above 100% is infeasible. Feasibility here uses the product-forming balance; "
                    "carbonate and other losses can increase the actual feed requirement."
                )
                cap_heat = alt.Chart(cap_grid).mark_rect().encode(
                    x=alt.X("Area_cm2:O", title="Area per cell (cm²)"),
                    y=alt.Y("Units:O", title="Number of cells"),
                    color=alt.Color("Feasible at selected S:N", title="Within supply cap",
                                    scale=alt.Scale(domain=[False, True], range=["#d97777", "#49a078"])),
                    tooltip=["Area_cm2", "Units", co2_min_grid_col, "Required CO₂ inlet at selected S",
                             "Minimum required utilization (%)", "Maximum allowed S", "Feasible at selected S"],
                ).properties(height=360, title="Supply-cap feasibility at the selected feed stoichiometry")
                st.altair_chart(cap_heat, use_container_width=True)
                with st.expander("Supply-cap results for every design", expanded=False):
                    st.dataframe(cap_grid, hide_index=True, use_container_width=True)
                    st.download_button("Download supply-cap screening (CSV)",
                                       cap_grid.to_csv(index=False).encode("utf-8"),
                                       file_name="cheese_supply_cap_screening.csv", mime="text/csv", key="cap_download")

        # -------------------- Tab: Durability, degradation, and stack replacement --------------------
        with tab_durability, tab_validation_scope():
            st.subheader("Durability, Degradation & Stack Replacement")
            st.caption("Use measured or assumed degradation rates to screen replacement intervals, lifetime production, and lifetime-average energy demand.")

            with st.expander("How to use this model", expanded=False):
                st.markdown("""
                1. Choose the product whose FE will be tracked.
                2. Enter beginning-of-life voltage, FE, and carbon efficiency.
                3. Enter linear degradation rates per 1,000 operating hours.
                4. Define replacement thresholds. The earliest threshold sets the scenario stack life.
                5. Set plant life and availability to estimate replacements and cumulative production.

                This is a **screening model**. It assumes constant current density and linear degradation within each stack cycle, followed by full performance reset after replacement. It does not independently predict aging mechanisms or validate extrapolation beyond measured data.
                """)

            st.markdown("### 1. Beginning-of-life operating point")
            if "dur_product" not in st.session_state:
                st.session_state["dur_product"] = PRODUCT_LIST[0]
            if "dur_FE0" not in st.session_state:
                st.session_state["dur_FE0"] = float(st.session_state[_global_fe_key(st.session_state["dur_product"])])

            d1, d2, d3, d4 = st.columns(4)
            with d1:
                dur_product = st.selectbox(
                    "Tracked product", PRODUCT_LIST, index=0, key="dur_product",
                    on_change=load_durability_fe_for_product,
                    format_func=product_label,
                )
                dur_area = st.number_input("Active area per unit (cm²)", min_value=0.0, step=operating_input_step("dur", "area_m2", 5.0), key="dur_area", format="%.9g", on_change=sync_operating_from_tab, args=("dur", "area_m2"))
            with d2:
                dur_j = st.number_input("Current density (mA/cm²)", min_value=0.0, step=operating_input_step("dur", "j_A_m2", 10.0), key="dur_j", format="%.6g", on_change=sync_operating_from_tab, args=("dur", "j_A_m2"))
                dur_units = n_units_global if use_stack_global else 1
                st.info(f"Using **{dur_units} unit(s)** from Global Settings")
            with d3:
                dur_V0 = st.number_input("Initial cell voltage (V)", min_value=0.0, step=0.05, key="dur_V0", on_change=sync_operating_from_tab, args=("dur", "V"))
                dur_FE0 = st.number_input(
                    "Initial product FE (%)", min_value=0.0, max_value=100.0, step=1.0, key="dur_FE0",
                    on_change=sync_durability_fe_to_system,
                    help="Shared with the selected product FE in every other analysis tab.",
                )
            with d4:
                dur_CE0 = st.number_input(
                    "Initial selected-product carbon efficiency (%)",
                    min_value=0.0, max_value=100.0,
                    value=80.0 if PRODUCT_MAP[dur_product]["co2_per_mol"] > 0 else 100.0,
                    step=1.0,
                    key="dur_CE0",
                    disabled=PRODUCT_MAP[dur_product]["co2_per_mol"] <= 0,
                )
                st.caption(
                    "Here carbon efficiency means carbon in the selected product divided by fresh "
                    "CO₂ supplied. Use the same selected-product basis for its decay rate and limit. "
                    "It excludes other carbon products and is not applied to H₂."
                )

            st.markdown("### 2. Degradation rates and replacement limits")
            rate1, rate2, rate3, limit1 = st.columns(4)
            with rate1:
                voltage_rise_mV_1000h = st.number_input("Voltage rise (mV / 1,000 h)", min_value=0.0, value=50.0, step=5.0, key="dur_dV")
                max_voltage = st.number_input("Maximum cell voltage (V)", min_value=0.0, value=3.5, step=0.05, key="dur_Vmax")
            with rate2:
                fe_loss_pp_1000h = st.number_input("FE loss (percentage points / 1,000 h)", min_value=0.0, value=2.0, step=0.5, key="dur_dFE")
                min_FE = st.number_input("Minimum acceptable FE (%)", min_value=0.0, max_value=100.0, value=70.0, step=1.0, key="dur_FEmin")
            with rate3:
                ce_loss_pp_1000h = st.number_input(
                    "Carbon-efficiency loss (points / 1,000 h)", min_value=0.0, value=2.0, step=0.5, key="dur_dCE",
                    disabled=PRODUCT_MAP[dur_product]["co2_per_mol"] <= 0,
                )
                min_CE = st.number_input(
                    "Minimum selected-product carbon efficiency (%)", min_value=0.0, max_value=100.0, value=60.0, step=1.0, key="dur_CEmin",
                    disabled=PRODUCT_MAP[dur_product]["co2_per_mol"] <= 0,
                )
            with limit1:
                scheduled_stack_hours = st.number_input("Scheduled maximum stack hours", min_value=1.0, value=10000.0, step=500.0, key="dur_sched_hours")
                replacement_downtime_h = st.number_input("Downtime per replacement (h)", min_value=0.0, value=24.0, step=4.0, key="dur_downtime")

            st.markdown("### 3. Deployment horizon")
            h1, h2, h3, h4 = st.columns(4)
            with h1:
                plant_life_years = st.number_input("Plant life (years)", min_value=0.1, value=10.0, step=1.0, key="dur_years")
            with h2:
                base_capacity_factor_pct = st.number_input("Base capacity factor (%)", min_value=0.0, max_value=100.0, value=90.0, step=1.0, key="dur_cf")
            with h3:
                replacement_stack_cost = st.number_input("Replacement stack cost ($, optional)", min_value=0.0, value=0.0, step=1000.0, key="dur_repl_cost")
            with h4:
                st.caption("Base capacity factor excludes the additional replacement downtime entered above.")

            voltage_rate_V_h = voltage_rise_mV_1000h / 1e6
            fe_rate_pp_h = fe_loss_pp_1000h / 1000.0
            ce_rate_pp_h = ce_loss_pp_1000h / 1000.0

            t_voltage = (max_voltage - dur_V0) / voltage_rate_V_h if voltage_rate_V_h > EPS and max_voltage > dur_V0 else np.inf
            t_fe = (dur_FE0 - min_FE) / fe_rate_pp_h if fe_rate_pp_h > EPS and dur_FE0 > min_FE else np.inf
            if PRODUCT_MAP[dur_product]["co2_per_mol"] > 0:
                t_ce = (dur_CE0 - min_CE) / ce_rate_pp_h if ce_rate_pp_h > EPS and dur_CE0 > min_CE else np.inf
            else:
                t_ce = np.inf

            initial_split = {p: float(st.session_state[_global_fe_key(p)]) for p in PRODUCT_LIST}
            initial_split[dur_product] = float(dur_FE0)
            try:
                validate_fe_distribution(initial_split)
            except ValueError as exc:
                st.error(str(exc))
                raise TabValidationError()

            limits = {
                "Voltage limit": t_voltage,
                "FE limit": t_fe,
                "Carbon-efficiency limit": t_ce,
                "Scheduled stack-hour limit": scheduled_stack_hours,
            }
            trigger_name, cycle_life_h = first_positive_minimum(limits)
            simultaneous = [
                name for name, hours in limits.items()
                if np.isfinite(hours) and hours > EPS
                and np.isclose(hours, cycle_life_h, rtol=1e-10, atol=1e-9)
            ]

            if not np.isfinite(cycle_life_h) or cycle_life_h <= EPS:
                st.error("No valid positive stack-life limit was found. Check degradation rates and thresholds.")
            elif PRODUCT_MAP[dur_product]["co2_per_mol"] > 0 and (dur_CE0 <= 0.0 or min_CE <= 0.0):
                st.error("Initial and minimum selected-product carbon efficiencies must be above zero; finite production at zero carbon efficiency would require infinite fresh feed.")
            elif max_voltage <= dur_V0 or min_FE >= dur_FE0 or (PRODUCT_MAP[dur_product]["co2_per_mol"] > 0 and min_CE >= dur_CE0):
                st.error("At least one replacement threshold is already reached or exceeded at beginning of life.")
            else:
                total_calendar_h = plant_life_years * 8760.0
                planned_operating_h = total_calendar_h * base_capacity_factor_pct / 100.0

                # Treat the capacity-factor-adjusted time as the available deployment window.
                # A replacement is counted only when the next stack actually operates.
                actual_operating_h, replacements = deployment_operating_hours(
                    planned_operating_h, cycle_life_h, replacement_downtime_h,
                )

                area_m2_dur = dur_area * 1e-4
                j_A_m2_dur = dur_j * 10.0
                I_total_dur = area_m2_dur * j_A_m2_dur * dur_units
                props_dur = PRODUCT_MAP[dur_product]
                n_e_dur = props_dur["nₑ⁻ to product"]
                MW_kg_mol_dur = props_dur["MW (g/mol)"] / 1000.0
                carbon_per_product = props_dur["co2_per_mol"]

                # Lifetime totals are evaluated from a representative degradation cycle and
                # scaled analytically, so very short stack lives cannot create enormous tables.
                mass_rate_per_FE_point = I_total_dur * MW_kg_mol_dur * 3600.0 / (n_e_dur * F * 100.0)

                def product_integral_kg(duration_h: float) -> float:
                    d = max(0.0, min(float(duration_h), cycle_life_h))
                    return mass_rate_per_FE_point * max(0.0, dur_FE0 * d - 0.5 * fe_rate_pp_h * d * d)

                def energy_integral_kWh(duration_h: float) -> float:
                    d = max(0.0, min(float(duration_h), cycle_life_h))
                    return I_total_dur / 1000.0 * (dur_V0 * d + 0.5 * voltage_rate_V_h * d * d)

                def fresh_co2_integral_kg(duration_h: float) -> float:
                    if carbon_per_product <= 0:
                        return 0.0
                    d = max(0.0, min(float(duration_h), cycle_life_h))
                    if d <= EPS:
                        return 0.0
                    age = np.linspace(0.0, d, 300)
                    fe_pct_local = np.maximum(0.0, dur_FE0 - fe_rate_pp_h * age)
                    ce_pct_local = np.maximum(EPS, dur_CE0 - ce_rate_pp_h * age)
                    n_product_local = I_total_dur * (fe_pct_local / 100.0) / (n_e_dur * F)
                    fresh_co2_kg_h_local = (
                        n_product_local * carbon_per_product / np.maximum(ce_pct_local / 100.0, EPS)
                        * MW_CO2_G_MOL * 3600.0 / 1000.0
                    )
                    return trapezoid_integral(fresh_co2_kg_h_local, age)

                full_cycles = int(np.floor(actual_operating_h / cycle_life_h + 1e-12))
                partial_cycle_h = max(0.0, actual_operating_h - full_cycles * cycle_life_h)
                if partial_cycle_h < 1e-8:
                    partial_cycle_h = 0.0

                full_cycle_product_kg = product_integral_kg(cycle_life_h)
                full_cycle_energy_kWh = energy_integral_kWh(cycle_life_h)
                full_cycle_fresh_co2_kg = fresh_co2_integral_kg(cycle_life_h)

                total_product_kg = full_cycles * full_cycle_product_kg + product_integral_kg(partial_cycle_h)
                total_energy_kWh = full_cycles * full_cycle_energy_kWh + energy_integral_kWh(partial_cycle_h)
                total_fresh_co2_kg = full_cycles * full_cycle_fresh_co2_kg + fresh_co2_integral_kg(partial_cycle_h)

                initial_n_product_mol_s = I_total_dur * (dur_FE0 / 100.0) / (n_e_dur * F)
                initial_mass_rate_kg_h = initial_n_product_mol_s * MW_kg_mol_dur * 3600.0
                ideal_product_kg = initial_mass_rate_kg_h * actual_operating_h
                production_loss_pct = 100.0 * (1.0 - total_product_kg / ideal_product_kg) if ideal_product_kg > EPS else 0.0
                lifetime_sec = total_energy_kWh / total_product_kg if total_product_kg > EPS else np.nan
                kg_co2_per_kg = total_fresh_co2_kg / total_product_kg if total_product_kg > EPS and carbon_per_product > 0 else np.nan
                total_replacement_cost = replacements * replacement_stack_cost

                # Keep the browser responsive: plot at most the first 20 stack cycles.
                total_cycles_operated = full_cycles + (1 if partial_cycle_h > EPS else 0)
                cycles_to_plot = min(total_cycles_operated, 20)
                profile_truncated = total_cycles_operated > cycles_to_plot
                segments = []
                cycle_starts = []
                for cycle_zero_based in range(cycles_to_plot):
                    cycle_start = cycle_zero_based * cycle_life_h
                    if cycle_zero_based < full_cycles:
                        duration = cycle_life_h
                    else:
                        duration = partial_cycle_h
                    if duration <= EPS:
                        continue
                    ages = np.linspace(0.0, duration, 80)
                    cumulative_h = cycle_start + ages
                    voltage = dur_V0 + voltage_rate_V_h * ages
                    fe_pct = np.maximum(0.0, dur_FE0 - fe_rate_pp_h * ages)
                    if carbon_per_product > 0:
                        ce_pct = np.maximum(EPS, dur_CE0 - ce_rate_pp_h * ages)
                    else:
                        ce_pct = np.full_like(ages, np.nan)

                    fe_frac = fe_pct / 100.0
                    n_product_mol_s = I_total_dur * fe_frac / (n_e_dur * F)
                    mass_rate_kg_h = n_product_mol_s * MW_kg_mol_dur * 3600.0
                    power_kW = I_total_dur * voltage / 1000.0
                    if carbon_per_product > 0:
                        product_carbon_mol_s = n_product_mol_s * carbon_per_product
                        fresh_co2_mol_s = product_carbon_mol_s / np.maximum(ce_pct / 100.0, EPS)
                        fresh_co2_kg_h = fresh_co2_mol_s * MW_CO2_G_MOL * 3600.0 / 1000.0
                    else:
                        fresh_co2_kg_h = np.zeros_like(ages)

                    cumulative_product_kg = cycle_zero_based * full_cycle_product_kg + (
                        mass_rate_per_FE_point * np.maximum(0.0, dur_FE0 * ages - 0.5 * fe_rate_pp_h * ages * ages)
                    )
                    segments.append(pd.DataFrame({
                        "Operating hour": cumulative_h,
                        "Cycle": cycle_zero_based + 1,
                        "Cycle age (h)": ages,
                        "Cell voltage (V)": voltage,
                        "Product FE (%)": fe_pct,
                        "Selected-product carbon efficiency (%)": ce_pct,
                        "Product rate (kg/h)": mass_rate_kg_h,
                        "Power (kW)": power_kW,
                        "Fresh CO2 rate (kg/h)": fresh_co2_kg_h,
                        "Cumulative product (kg)": cumulative_product_kg,
                    }))
                    cycle_starts.append(cycle_start)

                dur_df = pd.concat(segments, ignore_index=True) if segments else pd.DataFrame(columns=[
                    "Operating hour", "Cycle", "Cycle age (h)", "Cell voltage (V)",
                    "Product FE (%)", "Selected-product carbon efficiency (%)", "Product rate (kg/h)",
                    "Power (kW)", "Fresh CO2 rate (kg/h)", "Cumulative product (kg)",
                ])

                r1, r2, r3, r4 = st.columns(4)
                with r1: st.metric("Scenario stack life", f"{cycle_life_h:,.0f} h")
                with r2:
                    st.metric("Limiting trigger", trigger_name if len(simultaneous) <= 1 else f"{len(simultaneous)} limits")
                with r3: st.metric("Stack replacements", f"{replacements:,d}")
                with r4: st.metric("Actual operating hours", f"{actual_operating_h:,.0f} h")
                if len(simultaneous) > 1:
                    st.caption("Limits reached together at the end of each full cycle — " + ", ".join(simultaneous) + ".")

                r5, r6, r7, r8 = st.columns(4)
                with r5: st.metric(f"Lifetime {product_label(dur_product)}", f"{total_product_kg:,.1f} kg")
                with r6: st.metric("Lifetime-average electricity", "—" if np.isnan(lifetime_sec) else f"{lifetime_sec:,.2f} kWh/kg")
                with r7: st.metric("Production lost to FE decay", f"{production_loss_pct:.1f}%")
                with r8: st.metric("Replacement-stack cost", f"${total_replacement_cost:,.0f}")

                if carbon_per_product > 0:
                    cc1, cc2 = st.columns(2)
                    with cc1: st.metric("Lifetime fresh CO₂", f"{total_fresh_co2_kg:,.1f} kg")
                    with cc2: st.metric("Fresh CO₂ / product", "—" if np.isnan(kg_co2_per_kg) else f"{kg_co2_per_kg:,.3f} kg/kg")

                replacement_df = pd.DataFrame({"Operating hour": cycle_starts[1:]})
                voltage_line = alt.Chart(dur_df).mark_line().encode(
                    x=alt.X("Operating hour:Q", title="Cumulative operating hours"),
                    y=alt.Y("Cell voltage (V):Q", title="Cell voltage (V)"),
                    tooltip=[alt.Tooltip("Operating hour:Q", format=",.0f"), "Cycle:Q", alt.Tooltip("Cell voltage (V):Q", format=".3f")],
                ).properties(height=330, title="Voltage degradation and reset after replacement")
                if not replacement_df.empty:
                    voltage_line = voltage_line + alt.Chart(replacement_df).mark_rule(strokeDash=[5, 5]).encode(x="Operating hour:Q")

                perf_long_vars = ["Product FE (%)"] + (["Selected-product carbon efficiency (%)"] if carbon_per_product > 0 else [])
                perf_long = dur_df.melt(
                    id_vars=["Operating hour", "Cycle"],
                    value_vars=perf_long_vars,
                    var_name="Performance metric",
                    value_name="Percent",
                )
                performance_line = alt.Chart(perf_long).mark_line().encode(
                    x=alt.X("Operating hour:Q", title="Cumulative operating hours"),
                    y=alt.Y("Percent:Q", title="Performance (%)", scale=alt.Scale(domain=[0, 100])),
                    color="Performance metric:N",
                    tooltip=[alt.Tooltip("Operating hour:Q", format=",.0f"), "Cycle:Q", "Performance metric:N", alt.Tooltip("Percent:Q", format=".1f")],
                ).properties(height=330, title="FE and carbon-efficiency degradation")

                pc1, pc2 = st.columns(2)
                with pc1: st.altair_chart(voltage_line, use_container_width=True)
                with pc2: st.altair_chart(performance_line, use_container_width=True)

                if profile_truncated:
                    st.caption(
                        f"Plots show the first {cycles_to_plot} of {total_cycles_operated:,} operating cycles to keep the dashboard responsive. Lifetime metrics above include the full deployment horizon."
                    )

                with st.expander("Cumulative production and downloadable displayed profile", expanded=False):
                    dur_df_download = dur_df.copy()
                    cumulative_chart = alt.Chart(dur_df_download).mark_line().encode(
                        x=alt.X("Operating hour:Q", title="Cumulative operating hours"),
                        y=alt.Y("Cumulative product (kg):Q", title=f"Cumulative {product_label(dur_product)} (kg)"),
                        tooltip=[alt.Tooltip("Operating hour:Q", format=",.0f"), alt.Tooltip("Cumulative product (kg):Q", format=",.1f")],
                    ).properties(height=330)
                    st.altair_chart(cumulative_chart, use_container_width=True)
                    st.dataframe(dur_df_download, hide_index=True, use_container_width=True)
                    st.download_button(
                        "Download displayed durability profile (CSV)",
                        data=dur_df_download.to_csv(index=False).encode("utf-8"),
                        file_name="cheese_durability_profile.csv",
                        mime="text/csv",
                        key="dur_download",
                    )

                st.info("Interpretation: the replacement interval is controlled by the first threshold reached. Tightening any threshold can increase replacements and downtime even when beginning-of-life performance is unchanged.")


# -------------------- Footer --------------------
# -------------------- Footer --------------------
st.markdown("---")
st.markdown(
    """
    <div style="text-align: center; color: #6b7280; font-size: 0.9rem;">
        © 2026 Lawrence Livermore National Security, LLC · CHEESE v1.0<br>
        <a href="https://doi.org/10.11578/dc.20260909.3"
           target="_blank" rel="noopener noreferrer">
            DOI: 10.11578/dc.20260909.3
        </a>
        · LLNL-CODE-2023675 · BSD-3-Clause
    </div>
    """,
    unsafe_allow_html=True,
)
