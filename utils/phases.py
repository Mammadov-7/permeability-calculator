"""
Phase library and phase-picker UI for CoreFlood Lab.

- Built-in phases loaded from data/phases.json
- Custom phases stored in st.session_state (persist for the session)
- Optional JSON download/upload to persist across sessions
- phase_picker() — reusable widget for picking one phase

Each returned phase dict includes: name, type, density_kg_m3, viscosity_cP,
eos_model, compressibility_1_per_Pa (may be None for gases), and the fluid
data real-gas EOS models and the viscosity check need: molar_mass_g_mol,
Tc_K, Pc_Pa, omega, gerg_component, coolprop_name (each may be None).
"""

import json
from pathlib import Path

import streamlit as st

from utils.eos import coolprop_constants, coolprop_fluids
from utils.units import DENSITY_TO_KGM3, VISCOSITY_TO_CP, convert
from utils.ui import input_row


# Fluid-data fields a phase can carry beyond density and viscosity. They
# unlock Peng-Robinson (Tc, Pc, omega, M), GERG-2008 (gerg_component) and
# the reference EOS plus the viscosity check (coolprop_name).
FLUID_DATA_KEYS = ("molar_mass_g_mol", "Tc_K", "Pc_Pa", "omega",
                   "gerg_component", "coolprop_name")


# ── Data access ─────────────────────────────────────────────────────────────
_BUILTIN_PATH = Path(__file__).resolve().parent.parent / "data" / "phases.json"


def load_builtin_phases():
    with open(_BUILTIN_PATH, "r", encoding="utf-8") as f:
        return json.load(f)


def _session_customs():
    return st.session_state.setdefault("custom_phases", {})


def get_all_phases():
    phases = load_builtin_phases()
    phases.update(_session_customs())
    return phases


def add_custom_phase(name, type_, density_kg_m3, viscosity_cP,
                     eos_model="incompressible",
                     compressibility_1_per_Pa=None, fluid_data=None):
    entry = {
        "type": type_,
        "density_kg_m3": float(density_kg_m3),
        "viscosity_cP": float(viscosity_cP),
        "eos_model": eos_model,
        "compressibility_1_per_Pa": (
            float(compressibility_1_per_Pa)
            if compressibility_1_per_Pa is not None else None
        ),
        "_custom": True,
    }
    for k in FLUID_DATA_KEYS:
        entry[k] = (fluid_data or {}).get(k)
    _session_customs()[name] = entry


# ── Main reusable widget ────────────────────────────────────────────────────
def phase_picker(key_prefix, default=None):
    """
    Render dropdown + editable density/viscosity for one phase.

    The density and viscosity widgets are keyed by (key_prefix, phase-name)
    so that switching phases forces Streamlit to instantiate FRESH widgets
    pre-filled with the newly-selected phase's defaults, instead of
    silently reusing the previous phase's numbers.

    Returns dict: name, type, density_kg_m3, viscosity_cP, eos_model,
    compressibility_1_per_Pa (may be None for gases with no user override).
    """
    all_phases = get_all_phases()
    options = list(all_phases.keys()) + ["+ Other..."]
    idx = options.index(default) if default in options else 0

    choice = st.selectbox(
        "phase", options, index=idx, key=f"{key_prefix}_choice",
        label_visibility="collapsed",
    )

    if choice == "+ Other...":
        return _custom_phase_form(key_prefix)

    base = all_phases[choice]

    # Sanitise phase-name for use as part of a Streamlit widget key
    # (spaces, parentheses, punctuation are all fine for Streamlit keys
    # but replacing them keeps the keys legible in error messages).
    safe = "".join(ch if ch.isalnum() else "_" for ch in choice)

    rho, rho_u = input_row(
        "Density", base["density_kg_m3"], DENSITY_TO_KGM3,
        f"{key_prefix}_rho_{safe}", default_unit="kg/m³",
    )
    mu, mu_u = input_row(
        "Viscosity", base["viscosity_cP"], VISCOSITY_TO_CP,
        f"{key_prefix}_mu_{safe}", default_unit="cP",
    )

    return {
        "name": choice,
        "type": base["type"],
        "density_kg_m3": convert(rho, rho_u, DENSITY_TO_KGM3),
        "viscosity_cP":  convert(mu,  mu_u,  VISCOSITY_TO_CP),
        "eos_model":     base.get("eos_model", "incompressible"),
        "compressibility_1_per_Pa": base.get(
            "compressibility_1_per_Pa", None
        ),
        "molar_mass_g_mol": base.get("molar_mass_g_mol", None),
        "Tc_K":             base.get("Tc_K", None),
        "Pc_Pa":            base.get("Pc_Pa", None),
        "omega":            base.get("omega", None),
        "gerg_component":   base.get("gerg_component", None),
        "coolprop_name":    base.get("coolprop_name", None),
    }


# Options at the top of the fluid-data dropdown; CoolProp names follow.
_FD_NONE = "None (constant properties only)"
_FD_MANUAL = "Not in the list — enter by hand"


def _fluid_data_inputs(key_prefix):
    """
    Collect the fluid data for a custom phase, the way process
    simulators do: pick the component from a database (CoolProp's 136
    pure fluids) and the constants are filled in; type them by hand only
    for a fluid the database lacks. Returns (fluid_data dict, looked-up
    CoolProp name or None).
    """
    options = [_FD_NONE, _FD_MANUAL] + coolprop_fluids()
    choice = st.selectbox(
        "Fluid data (for real-gas EOS and the viscosity check)", options,
        index=0, key=f"{key_prefix}_custom_fd",
        help="Pick the fluid from CoolProp's list and its critical "
             "constants are filled in, which makes Peng-Robinson, the "
             "reference EOS (CoolProp) and the viscosity check available; "
             "GERG-2008 too when the fluid is one of its 21 components. "
             "Choose 'enter by hand' for a fluid not in the list.",
    )
    data = {k: None for k in FLUID_DATA_KEYS}

    if choice == _FD_NONE:
        return data, None

    if choice == _FD_MANUAL:
        c1, c2 = st.columns(2)
        with c1:
            tc = st.number_input("Critical temperature Tc [K]", value=0.0,
                                 min_value=0.0, format="%.3f",
                                 key=f"{key_prefix}_custom_tc")
            pc_bar = st.number_input("Critical pressure Pc [bar]",
                                     value=0.0, min_value=0.0,
                                     format="%.4f",
                                     key=f"{key_prefix}_custom_pc")
        with c2:
            om = st.number_input("Acentric factor ω [-]", value=0.0,
                                 format="%.4f",
                                 key=f"{key_prefix}_custom_omega")
            mm = st.number_input("Molar mass [g/mol]", value=0.0,
                                 min_value=0.0, format="%.4f",
                                 key=f"{key_prefix}_custom_mm")
        # No GERG-2008 choice here. GERG does not use Tc and Pc: it loads
        # its own fitted constants for one of its 21 named components,
        # so naming a component beside hand-typed constants could give
        # one phase two different fluids (PR on the typed one, GERG on
        # the named one). All 21 are in the CoolProp list, where the
        # lookup sets the GERG name from the same fluid.
        st.caption("GERG-2008 is only available for its 21 components, "
                   "which are all in the CoolProp list above — pick the "
                   "fluid there to use it.")
        if tc > 0 and pc_bar > 0:
            data.update({"Tc_K": tc, "Pc_Pa": pc_bar * 1e5, "omega": om})
        else:
            st.caption("Enter Tc and Pc (both > 0) to make Peng-Robinson "
                       "available.")
        data["molar_mass_g_mol"] = mm if mm > 0 else None
        return data, None

    looked_up = coolprop_constants(choice)
    if looked_up is None:
        st.warning(f"CoolProp could not return constants for {choice}.")
        return data, None
    data.update(looked_up)
    st.caption(
        f"From CoolProp: Tc = {looked_up['Tc_K']:.2f} K, "
        f"Pc = {looked_up['Pc_Pa'] / 1e5:.3f} bar, "
        f"ω = {looked_up['omega']:.4f}, "
        f"M = {looked_up['molar_mass_g_mol']:.3f} g/mol · GERG-2008: "
        + (looked_up["gerg_component"] or "not a GERG component")
    )
    return data, choice


def _custom_phase_form(key_prefix):
    name = st.text_input(
        "Phase name", value="", placeholder="e.g. Argon",
        key=f"{key_prefix}_custom_name",
    )
    type_ = st.radio(
        "Type", ["gas", "liquid"], horizontal=True,
        key=f"{key_prefix}_custom_type",
    )
    rho, rho_u = input_row(
        "Density", 1.0, DENSITY_TO_KGM3,
        f"{key_prefix}_custom_rho", default_unit="kg/m³",
    )
    mu, mu_u = input_row(
        "Viscosity", 0.01, VISCOSITY_TO_CP,
        f"{key_prefix}_custom_mu", default_unit="cP",
    )
    rho_kgm3 = convert(rho, rho_u, DENSITY_TO_KGM3)
    mu_cP    = convert(mu,  mu_u,  VISCOSITY_TO_CP)

    fluid_data, looked_up_name = _fluid_data_inputs(key_prefix)
    # An empty name takes the looked-up fluid's name.
    final_name = name.strip() or looked_up_name or "Custom"

    # The type decides the compressibility treatment: a gas gets c from an
    # EOS (chosen in the page's own EOS dropdown, which lists every model
    # the fluid data allows); a liquid gets a constant c entered here. A
    # gas with a measured constant c is covered by the page's override.
    eos_model = "ideal_gas" if type_ == "gas" else "incompressible"

    # Compressibility field only needed for a liquid (constant c).
    c_val = None
    if eos_model == "incompressible":
        c_val = st.number_input(
            "Compressibility [1/Pa]", value=4.5e-10, format="%.2e",
            key=f"{key_prefix}_custom_c",
        )

    save = st.checkbox(
        "Save this phase for this session",
        key=f"{key_prefix}_save",
    )
    if save and final_name != "Custom":
        add_custom_phase(final_name, type_, rho_kgm3, mu_cP,
                         eos_model=eos_model,
                         compressibility_1_per_Pa=c_val,
                         fluid_data=fluid_data)

    out = {
        "name": final_name,
        "type": type_,
        "density_kg_m3": rho_kgm3,
        "viscosity_cP": mu_cP,
        "eos_model": eos_model,
        "compressibility_1_per_Pa": c_val,
    }
    out.update(fluid_data)
    return out


# ── Download / upload custom library ────────────────────────────────────────
def io_buttons():
    customs = _session_customs()
    c1, c2 = st.columns(2)
    with c1:
        st.download_button(
            "⬇  Download my phases (.json)",
            data=json.dumps(customs, indent=2) if customs else "{}",
            file_name="my_phases.json",
            mime="application/json",
            key="phases_download",
            disabled=not customs,
        )
    with c2:
        up = st.file_uploader(
            "Upload phases (.json)", type=["json"],
            key="phases_upload", label_visibility="collapsed",
        )
        if up is not None:
            try:
                loaded = json.load(up)
                for nm, d in loaded.items():
                    add_custom_phase(
                        nm, d.get("type", "liquid"),
                        d["density_kg_m3"], d["viscosity_cP"],
                        eos_model=d.get("eos_model", "incompressible"),
                        compressibility_1_per_Pa=d.get(
                            "compressibility_1_per_Pa"),
                        fluid_data={k: d.get(k) for k in FLUID_DATA_KEYS},
                    )
                st.success(f"Loaded {len(loaded)} custom phase(s).")
            except Exception as e:
                st.error(f"Couldn't read file: {e}")