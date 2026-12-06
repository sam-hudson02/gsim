"""gsim in the browser. Launch with `gsim gui`.

Every widget writes to st.session_state under a key named after the config
value it sets (e.g. "hamiltonian.n"), so loading a config file is just a
matter of writing those keys. The widgets are gathered into the same TOML
data a config file holds and validated by the same loader, so the GUI and
the CLI cannot disagree about what a setting means.
"""

import streamlit as st

from gsim.config import Config, ConfigError, dumps, parse_config
from gsim.gui import model

st.set_page_config(page_title="gsim", layout="wide")


def on_upload() -> None:
    upload = st.session_state.get("upload")
    if upload is None:
        return
    try:
        cfg = parse_config(upload.getvalue().decode())
    except (ConfigError, UnicodeDecodeError) as e:
        st.session_state["upload_error"] = str(e)
        return
    st.session_state.pop("upload_error", None)
    st.session_state.update(model.state_from_config(cfg))


if "hamiltonian.n" not in st.session_state:
    st.session_state.update(model.state_from_config(model.defaults()))


def build(names=()) -> Config:
    return model.config_from_state(st.session_state, names)


@st.cache_data(max_entries=32, show_spinner=False)
def render_cached(toml: str, name: str) -> model.Rendered:
    return model.render(parse_config(toml), name)


def render(cfg: Config, name: str) -> model.Rendered:
    # Random disorder without a fixed seed should differ on every click, so
    # only deterministic runs are cached.
    if cfg.disorder.type == "none" or cfg.disorder.seed is not None:
        return render_cached(dumps(cfg), name)
    return model.render(cfg, name)


# --- Sidebar: the system ----------------------------------------------------------

side = st.sidebar
side.title("gsim")
side.caption("Rhombohedral multilayer graphene in an in-plane field")

side.subheader("Stack")
side.number_input("Layers $N$", min_value=1, max_value=200, step=1, key="hamiltonian.n")
side.checkbox("Bernal stacking fault", key="hamiltonian.fault")
if st.session_state["hamiltonian.fault"]:
    # Keep the fault inside the stack when N shrinks; the widget refuses a
    # stored value above its maximum.
    top = max(0, st.session_state["hamiltonian.n"] - 2)
    st.session_state["hamiltonian.bernal_layer"] = min(
        st.session_state["hamiltonian.bernal_layer"], top
    )
    side.number_input(
        "Fault between layers $m$ and $m+1$, $m$ =",
        min_value=0,
        max_value=top,
        step=1,
        key="hamiltonian.bernal_layer",
    )

side.subheader("Field")
side.number_input("$B_x$ (T)", step=5.0, format="%.2f", key="hamiltonian.bx")
side.number_input("$B_y$ (T)", step=5.0, format="%.2f", key="hamiltonian.by")

side.subheader("Disorder")
side.selectbox("Type", ["none", "onsite", "hopping", "both"], key="disorder.type")
side.number_input(
    "Strength (eV)", min_value=0.0, step=0.001, format="%.4f", key="disorder.strength"
)
side.checkbox("Fixed random seed", key="disorder.fixed_seed")
if st.session_state["disorder.fixed_seed"]:
    side.number_input("Seed", min_value=0, step=1, key="disorder.seed")

with side.expander("Model parameters"):
    st.number_input(r"$\gamma_0$ (eV)", step=0.01, format="%.3f", key="hamiltonian.gamma_0")
    st.number_input(r"$\gamma_1$ (eV)", step=0.001, format="%.3f", key="hamiltonian.gamma_1")
    st.number_input("On-site energy (eV)", step=0.001, format="%.4f", key="hamiltonian.onsite")
    st.number_input(
        "Interlayer distance (nm)", min_value=0.001, step=0.001, format="%.3f",
        key="hamiltonian.d_nm",
    )
    st.checkbox("Extra hoppings", key="hamiltonian.extra_hop")
    st.checkbox("Field-dependent hopping", key="hamiltonian.mag_dep")

side.subheader("Config file")
side.file_uploader("Load", type="toml", key="upload", on_change=on_upload)
if "upload_error" in st.session_state:
    side.error(st.session_state["upload_error"])


# --- Main area --------------------------------------------------------------------

try:
    system = build()
except ConfigError as e:
    st.error(f"Invalid settings: {e}")
    st.stop()

NOT_APPLICABLE = {
    "soliton_threshold": "Needs at least 2 layers.",
    "zero_energy_threshold": "Needs at least 2 layers.",
    "soliton_collision_threshold": (
        "Needs a stacking fault away from the centre of the stack, and at least 2 layers."
    ),
}

# Characteristic fields, each a button that sets B_x to it.
thresholds = model.thresholds(system)
cols = st.columns(len(thresholds))
for col, (key, value) in zip(cols, thresholds.items()):
    label = model.THRESHOLD_LABELS[key]
    if value is None:
        col.metric(label, "n/a", help=NOT_APPLICABLE[key])
        continue
    col.metric(label, f"{value:.2f} T")
    col.button(
        "Use as $B_x$",
        key=f"use.{key}",
        on_click=lambda v=value: st.session_state.update({"hamiltonian.bx": round(v, 2)}),
    )

try:
    side.download_button(
        "Save config",
        dumps(build(model.TABS)),
        file_name="gsim.toml",
        mime="application/toml",
    )
except ConfigError:
    pass  # the tab with the bad value says so


def number(label, key, **kwargs):
    return st.number_input(label, key=key, **kwargs)


def tab_controls(name: str) -> None:
    c = st.columns(3)
    if name == "band_structure":
        with c[0]:
            number("$q$ samples", "band_structure.samples", min_value=2, step=50)
        with c[1]:
            number("Max $q_x/q_c$", "band_structure.max_qx_qc", min_value=0.01, step=0.1)
        with c[2]:
            number("Show every $k$-th band pair", "band_structure.hitrate", min_value=1, step=1)
        st.text_input(
            "Highlight band pairs (comma separated, blank for the default)",
            key="band_structure.band_index",
        )
    elif name == "prob_edge":
        with c[0]:
            number("First state pair", "prob_edge.start", min_value=0, step=1)
        with c[1]:
            number("Last state pair", "prob_edge.end", min_value=0, step=1)
    elif name == "dos":
        with c[0]:
            number(r"Energy range ($\gamma_1$)", "dos.energy_range", min_value=0.01, step=0.1)
            number(r"Broadening ($\gamma_1$)", "dos.broadening", min_value=0.001, step=0.005,
                   format="%.3f")
        with c[1]:
            number("Energy points", "dos.steps", min_value=2, step=50)
            number("$q$ grid points per axis", "dos.q_steps", min_value=2, step=50)
        with c[2]:
            number("Sublattice $r$", "dos.r", min_value=1, step=1)
            st.checkbox("Automatic q range", key="dos.auto_q")
            if not st.session_state["dos.auto_q"]:
                number("Max $q/q_c$", "dos.max_q_qc", min_value=0.01, step=0.5)
    elif name == "energy_gap":
        with c[0]:
            number("Max disorder (eV)", "energy_gap.max_disorder_strength", min_value=0.0,
                   step=0.001, format="%.4f")
        with c[1]:
            number("Samples per strength", "energy_gap.samples", min_value=1, step=50)
    elif name == "evals_comparison":
        with c[0]:
            number("Max disorder (eV)", "evals_comparison.max_disorder_strength",
                   min_value=0.0, step=0.01, format="%.3f")
        with c[1]:
            number("Disorder strengths", "evals_comparison.samples", min_value=1, step=10)
        with c[2]:
            number("Draws per strength", "evals_comparison.passes", min_value=1, step=10)
        st.caption("Uses the disorder type from the sidebar.")


for tab, (name, title) in zip(st.tabs(list(model.TABS.values())), model.TABS.items()):
    with tab:
        tab_controls(name)
        try:
            cfg = build([name])
        except ConfigError as e:
            st.error(str(e))
            continue
        toml = dumps(cfg)
        if st.button("Compute", key=f"run.{name}", type="primary"):
            with st.spinner(f"Computing {title.lower()}..."):
                st.session_state[f"result.{name}"] = (render(cfg, name), toml)

        result = st.session_state.get(f"result.{name}")
        if result is None:
            st.info("Set the parameters, then press Compute.")
            continue
        rendered, used = result
        if used != toml:
            st.warning("Settings changed since this plot was computed.")
        st.image(rendered.png, width=600)
        d = st.columns([1, 1, 1, 9], gap="small")
        d[0].download_button("PNG", rendered.png, f"{rendered.stem}.png", "image/png",
                             key=f"png.{name}")
        d[1].download_button("PDF", rendered.pdf, f"{rendered.stem}.pdf",
                             "application/pdf", key=f"pdf.{name}")
        d[2].download_button("Config", used, f"{rendered.stem}.toml", "application/toml",
                             key=f"toml.{name}")
