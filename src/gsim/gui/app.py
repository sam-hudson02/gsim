"""gsim in the browser. Launch with `gsim gui`.

Every widget writes to st.session_state under a key named after the config
value it sets (e.g. "hamiltonian.n"), so loading a config file is just a
matter of writing those keys. The widgets are gathered into the same TOML
data a config file holds and validated by the same loader, so the GUI and
the CLI cannot disagree about what a setting means.
"""

import copy

import numpy as np
import streamlit as st

from gsim import runner
from gsim.config import Config, ConfigError, dumps, parse_config
from gsim.gui import charts, frames, model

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


# Streamlit deletes a widget's key on any run where the widget is not drawn,
# e.g. the fault layer while the fault is off, or B_x while sweeping. Writing
# every key back at the top of each run keeps those values, so switching a
# section back on restores what was there, and missing keys get defaults.
for _key, _default in model.state_from_config(model.defaults()).items():
    st.session_state[_key] = st.session_state.get(_key, _default)


def build(names=()) -> Config:
    return model.config_from_state(st.session_state, names)


@st.cache_resource
def frame_cache() -> frames.FrameCache:
    """Computed results, shared by every session: one per (field, settings)."""
    return frames.FrameCache(max_entries=512)


@st.cache_resource
def workers() -> frames.Workers:
    """The worker pool, started on the first sweep and reused after."""
    return frames.Workers()


def compute(cfg: Config, name: str, bar) -> list[model.Frame]:
    """Every frame of cfg for one calculation, updating the progress bar."""
    cache = frame_cache()
    if cfg.disorder.type != "none" and cfg.disorder.seed is None:
        # Random disorder without a fixed seed: draw one seed for this click,
        # so a sweep shows one disorder realisation at every field rather
        # than a new one per frame. Not cached, so each click differs.
        cfg = copy.deepcopy(cfg)
        cfg.disorder.seed = int(np.random.default_rng().integers(2**31))
        cache = None

    def progress(done: int, total: int, text: str) -> None:
        bar.progress(done / total, text=text)

    pool = workers()
    result = frames.compute_frames(cfg, name, pool, cache, progress)
    if pool.broken:  # a worker died; start a fresh pool next time
        pool.shutdown()
        workers.clear()
    return result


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
side.segmented_control(
    "$B_x$",
    ["single", "sweep"],
    format_func={"single": "Single value", "sweep": "Sweep"}.get,
    required=True,
    key="field.mode",
)
sweeping = st.session_state["field.mode"] == "sweep"
if sweeping:
    side.number_input("From $B_x$ (T)", step=5.0, format="%.2f", key="sweep.start")
    side.number_input("To $B_x$ (T)", step=5.0, format="%.2f", key="sweep.stop")
    side.number_input(
        "Values", min_value=1, max_value=model.MAX_FRAMES, step=5, key="sweep.steps",
        help="Evenly spaced values from the first field to the last, inclusive.",
    )
    side.checkbox(
        "Include characteristic fields",
        key="sweep.thresholds",
        help="Add the soliton, collision and zero-energy fields that fall in the range.",
    )
else:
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
    if not sweeping:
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
    elif name in ("ldos_field", "ldos_fault"):
        with c[0]:
            number("Energy range (meV)", f"{name}.energy_range", min_value=1.0, step=10.0,
                   help="Energies from minus this to plus this, around zero.")
            number("Energy points", f"{name}.steps", min_value=2, step=50)
        with c[1]:
            number("Broadening (meV)", f"{name}.broadening", min_value=0.05, step=0.5,
                   format="%.2f", help="Gaussian width: disorder and instrument resolution.")
            number("Temperature (K)", f"{name}.temperature", min_value=0.0, step=1.0,
                   format="%.2f", help="Thermal smearing of the tunnelling spectrum.")
        with c[2]:
            top = max(0, st.session_state["hamiltonian.n"] - 1)
            st.session_state[f"{name}.layer"] = min(st.session_state[f"{name}.layer"], top)
            number("Layer under the tip", f"{name}.layer", min_value=0, max_value=top, step=1,
                   help="0 is the outer layer on one side, N - 1 on the other.")
            number("Disorder realisations", f"{name}.r", min_value=1, step=1)
        if name == "ldos_field":
            f = st.columns(3)
            with f[0]:
                number("From $B_x$ (T)", "ldos_field.bx_min", step=10.0, format="%.1f")
            with f[1]:
                number("To $B_x$ (T)", "ldos_field.bx_max", step=10.0, format="%.1f")
            with f[2]:
                number("Fields", "ldos_field.bx_steps", min_value=2, step=5)
            st.caption(
                "Sweeps its own $B_x$ range, with the sidebar's $B_y$ and stacking fault. "
                "The sidebar's $B_x$ sweep does not apply."
            )
        else:
            st.text_input(
                "Fault positions $m$ (comma separated, blank for every position)",
                key="ldos_fault.layers",
            )
            st.checkbox("Include a column with no fault", key="ldos_fault.include_pristine")
            st.caption(
                "Each column moves the fault; the sidebar's stacking fault does not apply. "
                "Uses the sidebar's field, or each field of a sweep."
            )
    elif name in ("tunnelling_field", "tunnelling_fault"):
        with c[0]:
            number("Bias range (mV)", f"{name}.bias_range", min_value=1.0, step=10.0,
                   help="Biases from minus this to plus this.")
            number("Bias points", f"{name}.steps", min_value=3, step=50)
        with c[1]:
            number("Electrode to layer 0 (nm)", f"{name}.separation", min_value=0.1,
                   step=0.33, format="%.2f",
                   help="Through the hBN barrier: about 1.34 nm for three hBN layers.")
            number("Electrode Fermi energy (meV)", f"{name}.electrode_fermi", step=10.0,
                   format="%.1f", help="From the electrode's Dirac point; positive is n-doped.")
        with c[2]:
            number("Broadening (meV)", f"{name}.broadening", min_value=0.05, step=0.5,
                   format="%.2f", help="Width of each resonance: disorder, lifetime, twist.")
            number("Temperature (K)", f"{name}.temperature", min_value=0.0, step=1.0,
                   format="%.2f")
        number("Disorder realisations", f"{name}.r", min_value=1, step=1)
        if name == "tunnelling_field":
            f = st.columns(3)
            with f[0]:
                number("From $B_x$ (T)", "tunnelling_field.bx_min", step=5.0, format="%.1f")
            with f[1]:
                number("To $B_x$ (T)", "tunnelling_field.bx_max", step=5.0, format="%.1f")
            with f[2]:
                number("Fields", "tunnelling_field.bx_steps", min_value=2, step=5)
            st.caption(
                "Conductance for tunnelling from a graphene electrode across hBN into layer 0, "
                "momentum conserved. Sweeps its own $B_x$ range; the sidebar sweep does not apply."
            )
        else:
            st.text_input(
                "Fault positions $m$ (comma separated, blank for every position)",
                key="tunnelling_fault.layers",
            )
            st.checkbox("Include a column with no fault", key="tunnelling_fault.include_pristine")
            st.caption(
                "Conductance for tunnelling into layer 0 with the fault moved through the stack. "
                "Uses the sidebar's field, or each field of a sweep."
            )


# Plotly toolbar: keep zoom, pan, reset and the image export; drop the logo.
CHART_CONFIG = {
    "displaylogo": False,
    "scrollZoom": True,
    "toImageButtonOptions": {"format": "png", "scale": 2},
}


@st.fragment
def show_result(name: str) -> None:
    """
    The computed frames for one tab as an interactive chart. A sweep becomes
    one chart with Plotly's own slider, which redraws while it is dragged
    because every frame is already in the browser.
    """
    frames, used = st.session_state[f"result.{name}"]
    table = getattr(parse_config(frames[0].toml), name)
    if len(frames) == 1:
        fig = charts.chart(name, frames[0].result, table)
        alt = model.TABS[name]
        if name not in runner.OWN_FIELD_AXIS:  # those maps span a range of B_x
            alt += f" at B_x = {frames[0].label}"
    else:
        fps = st.number_input(
            "Playback speed (frames per second)",
            min_value=1,
            max_value=60,
            value=24,
            step=1,
            key=f"fps.{name}",
            help="Used by the play button. Large frames may play slower than this.",
        )
        fig = charts.animated(
            [charts.chart(name, f.result, table) for f in frames],
            [f.label for f in frames],
            fps=fps,
        )
        alt = f"{model.TABS[name]} for B_x from {frames[0].label} to {frames[-1].label}"
    st.plotly_chart(fig, key=f"chart.{name}", config=CHART_CONFIG, alt=alt)
    if name in charts.CUTS:
        show_cuts(name, frames)

    # Downloads: the publication figure of one field, drawn when clicked.
    # The chart's slider lives in the browser, so the field is picked here.
    frame = frames[0]
    if len(frames) > 1:
        i = st.selectbox(
            "Field to download",
            range(len(frames)),
            format_func=lambda k: frames[k].label,
            key=f"frame.{name}",
        )
        frame = frames[i]
    with st.container(horizontal=True):
        st.download_button(
            "PNG",
            lambda: model.figure_bytes(frame, name, "png"),
            f"{frame.stem}.png",
            "image/png",
            key=f"png.{name}",
            icon=":material/image:",
        )
        st.download_button(
            "PDF",
            lambda: model.figure_bytes(frame, name, "pdf"),
            f"{frame.stem}.pdf",
            "application/pdf",
            key=f"pdf.{name}",
            icon=":material/picture_as_pdf:",
        )
        st.download_button("Config", used, f"{frame.stem}.toml", "application/toml",
                           key=f"toml.{name}", icon=":material/settings:")
        if len(frames) > 1:
            st.download_button(
                f"All {len(frames)} frames",
                lambda: model.frames_zip(frames, name, used),
                f"{name}_sweep.zip",
                "application/zip",
                key=f"zip.{name}",
                icon=":material/folder_zip:",
            )


def show_cuts(name: str, frames) -> None:
    """
    Columns picked from a map (LDOS or tunnelling), overlaid as lines; in a
    sweep, with its own slider over the fields.
    """
    m = frames[0].result
    options = list(range(len(m.values)))
    labels = {i: charts.column_label(m, i).replace("<sub>", "_").replace("</sub>", "")
              for i in options}
    key = f"cuts.{name}"
    if key not in st.session_state:
        st.session_state[key] = sorted({options[0], options[-1]})
    else:
        # Drop picks that no longer exist after a recompute with fewer columns.
        picked = [i for i in st.session_state[key] if i in options]
        if picked != st.session_state[key]:
            st.session_state[key] = picked
    chosen = st.multiselect(
        "Line cuts", options, format_func=labels.get, key=key,
        help="The chosen columns of the map, overlaid as lines.",
    )
    if chosen:
        if len(frames) == 1:
            fig = charts.CUTS[name](m, chosen)
        else:
            fig = charts.animated(
                [charts.CUTS[name](f.result, chosen) for f in frames],
                [f.label for f in frames],
                fps=st.session_state.get(f"fps.{name}", 24),
            )
        st.plotly_chart(
            fig,
            key=f"cuts_chart.{name}",
            config=CHART_CONFIG,
            alt=f"Line cuts through {len(chosen)} columns of the map",
        )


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
            bar = st.progress(0.0)
            frames = compute(cfg, name, bar)
            bar.empty()
            st.session_state[f"result.{name}"] = (frames, toml)
            st.session_state.pop(f"frame.{name}", None)  # new frames, start at the first

        if f"result.{name}" not in st.session_state:
            st.info("Set the parameters, then press Compute.")
            continue
        if st.session_state[f"result.{name}"][1] != toml:
            st.warning("Settings changed since this plot was computed.")
        show_result(name)
