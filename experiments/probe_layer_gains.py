"""Layerwise signal gain of FRESH networks (issue #165, eval-only).

Builds each arm as the runners build it (registry cell kwargs, ode_unfolds,
dt_scale auto, width = the knob closest to the suite parameter budget via
size_for_budget) without training, runs the validation inputs from the zero
state (true inputs at every step = teacher forcing) and writes one CSV row per
(task, variant, cell, wiring, seed, time condition, subset).

Blocks: dense [input, state], dense3 [input, layer0, layer1, layer2],
ncp [input, inter, command, motor]; the model output is appended as the last
block ("output": logits / next-step prediction).

Columns (per consecutive block pair A -> B):
  * S_<block>: mean over the block's units of the std over the windows of the
    block at the last step (S_<block>_s0: the same at step 0);
  * gact_<B>_from_<A> = S_B / S_A (layerwise activation SD ratio, G_act);
    gact_end = S_<last state block> / S_input;
  * gj_<B>_from_<A>: spectral norm of the block [B, A] of the one-step
    Jacobian at the last step (B at T, A at T-1; input -> first block: the
    derivative w.r.t. the input at T), median over the first JAC_N windows
    (G_J). The output block has no G_J;
  * out_spread: std over the windows of the output at the last step, mean
    over output channels;
  * lrc only: box_viol (share of units with max_t |v_i| > 2 |vleak_i|),
    dtsub_max (max over steps of the scaled time / ode_unfolds);
  * with --grad (time condition 'real' / the rollout tasks only): grad_rms, a
    JSON dict variable -> RMS of its gradient on train minibatch 0, and
    upd1 / upd10, ||theta_k - theta_0|| / ||theta_0|| after 1 and 10 optimizer
    steps on train minibatches 0..9 (suite optimizer, lr PA 1e-3, LV/Duffing
    3e-3, no clipping), plus upd10_var (JSON, per variable).

Variants (--variant):
  base       cells x wirings (ltc/ltc_minel, lrc, lrc_init, lrc_cal*, cfc_lrc)
  depth      lrc and ltc on 1..5 stacked layers at the dense3 width of lrc
  factorial  2^4 lrc_init components on ncp (V vleak range, M mu ranges,
             F fan-in rule, G w/sensory_w/gleak ranges)
  samemask   ltc at the width (and seed, hence mask) of lrc, ncp
  single     L0..L5, Lall (lrc) and C0..C5, Call (cfc_lrc) on ncp
  calcheck   registry lrc_cal* against lrc with the static factors applied by
             hand (max |param diff|, max |state diff|)

Person Activity time conditions (--pa-times): const1 (raw time 1), median
(train median), real (recorded), startfix (recorded; step 0 of the first
window of each recording, the artificial recording-start gap, set to the
train median). Each also gets a row subset=start (the first windows only).

Usage:
    uv run python experiments/probe_layer_gains.py --task pa --variant base \
        --seeds 0-9 --grad --out gains_pa_base.csv
"""
import argparse
import itertools
import json
import os
import sys

import numpy as np
import pandas as pd
import tensorflow as tf

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import src.tasks.lotka_volterra.model as lv_model  # noqa: E402
import src.tasks.person_activity.model as pa_model  # noqa: E402
from src.benchmark.registry import cell_kwargs as registry_cell_kwargs  # noqa: E402
from src.neurons.cfc_lrc_cell import CfC_LRC_Cell  # noqa: E402
from src.neurons.lrc_cell import LRC_Cell  # noqa: E402
from src.tasks.lotka_volterra.datasets import (DATA_SEED_BASE,  # noqa: E402
                                               load_lotka_volterra)
from src.tasks.person_activity.datasets import load_person_activity  # noqa: E402
from src.tasks.person_activity.model import (budget_sizes,  # noqa: E402
                                             ncp_layer_sizes,
                                             ode_unfolds_override,
                                             resolve_dt_scale)
from src.wirings import size_for_budget, width_cell_kwargs  # noqa: E402

BUDGET = {"pa": 30000, "lv": 4000, "duffing": 4000}
LR = {"pa": 1e-3, "lv": 3e-3, "duffing": 3e-3}
BATCH = {"pa": 128, "lv": 16, "duffing": 16}
CAL = {"pa": "lrc_cal", "lv": "lrc_cal_lv", "duffing": "lrc_cal_duffing"}
UNFOLDS = 6
JAC_N = 64
GRAD_STEPS = 10
WIRINGS = ("dense", "dense3", "ncp")
LRC_INIT_RANGES = registry_cell_kwargs("lrc_init")["initialization_ranges"]
FACTORS = {"V": ("vleak",), "M": ("mu", "sensory_mu"),
           "G": ("w", "sensory_w", "gleak")}          # F = init_fanin_scale
LECUN_SLOPE = 1.7159 * 0.666                            # lecun_tanh'(0)


# --- data ------------------------------------------------------------------ #

class Task:
    """Validation inputs, a train batch stream and the model builder of one
    task at one seed (the runners' data and builder arguments)."""

    def __init__(self, task, seed):
        self.task, self.seed = task, seed
        if task == "pa":
            d = load_person_activity(split="grouped", split_seed=0)
            self.median_t = float(np.median(d.train_t))
            self.dt_scale = resolve_dt_scale("auto", self.median_t)
            self.val_x, self.val_t = d.val_x, d.val_t
            _, first = np.unique(d.val_rec, return_index=True)
            self.start_idx = np.sort(first)
            self.train = (d.train_x, d.train_t, d.train_y)
            self.extra = dict(num_classes=d.num_classes,
                              feature_size=d.feature_size,
                              seq_len=d.seq_len, dt_feature=False)
            self.builder = pa_model.build_person_activity_model
        else:
            system = "duffing" if task == "duffing" else "periodic_predator_prey"
            d = load_lotka_volterra(n_trajectories=80, seq_len=128,
                                    seed=DATA_SEED_BASE + seed, system=system)
            self.dt_scale = resolve_dt_scale("auto", d.dt)
            self.val_x, self.val_t = d.val_x, d.val_t
            self.start_idx = None
            self.train = (d.train_x, d.train_t, d.train_y)
            self.extra = dict(feature_size=d.feature_size, loc_dim=d.loc_dim)
            self.builder = lv_model.build_lotka_volterra_model

    def build(self, wiring, cell, size, **kw):
        return self.builder(wiring, cell, size=size, seed=self.seed,
                            lr=LR[self.task], dt_scale=self.dt_scale,
                            self_recurrent=True, **self.extra, **kw)

    def times(self, conditions):
        """{condition: raw time input (N, T, 1)}; the rollout tasks have one."""
        if self.task != "pa":
            return {"real": self.val_t}
        out = {}
        for c in conditions:
            t = self.val_t.astype(np.float32).copy()
            if c == "const1":
                t[:] = 1.0
            elif c == "median":
                t[:] = self.median_t
            elif c == "startfix":
                t[self.start_idx, 0] = self.median_t
            elif c != "real":
                raise ValueError(f"unknown time condition {c!r}")
            out[c] = t
        return out


def cell_kw(cell, extra=None):
    kw = registry_cell_kwargs(cell)
    kw.update(ode_unfolds_override(cell, UNFOLDS))
    kw.update(extra or {})
    return kw


def budget_size(task, wiring, cell, kw):
    size, _ = size_for_budget(
        lambda s: task.build(wiring, cell, s, **width_cell_kwargs(kw)),
        BUDGET[task.task], budget_sizes(wiring))
    return size


# --- measurements ---------------------------------------------------------- #

def rnn_layers(model):
    return [l for l in model.layers if isinstance(l, tf.keras.layers.RNN)]


def block_index(wiring, size, n_layers):
    """{block: (rnn layer, state indices)} in chain order."""
    if wiring == "ncp":
        inter, command, motor = ncp_layer_sizes(size)
        spans = {"inter": (command + motor, inter + command + motor),
                 "command": (motor, motor + command), "motor": (0, motor)}
        return {k: (0, np.arange(a, b)) for k, (a, b) in spans.items()}
    if wiring == "dense":
        return {"state": (0, None)}
    return {f"layer{i}": (i, None) for i in range(n_layers)}


def unit_sd(a):
    return float(a.std(axis=0).mean())


def forward(model, x, t):
    """(per-RNN-layer state sequences, output sequence, scaled time)."""
    rnns = rnn_layers(model)
    scale = model.get_layer("dt_scale").output
    sub = tf.keras.Model(model.inputs, [r.output for r in rnns]
                         + [model.output, scale])
    outs = sub.predict((x, t), batch_size=256, verbose=0)
    return outs[:-2], outs[-2], outs[-1]


def one_step_jacobians(model, seqs, x, tau, blocks, n=JAC_N, chunk=8):
    """{(B, A): median spectral norm of d B_T / d A_{T-1}}; the first block
    against the input at T (A = 'input'). Computed in chunks of ``chunk``
    windows: a full batch_jacobian of a wide dense layer does not fit on one
    GPU (264 units x 64 windows)."""
    rnns = rnn_layers(model)
    for k in range(1, len(rnns)):     # stacked: layer k reads layer k-1's output
        src = tf.nest.flatten(rnns[k].input)[0]
        if src is not rnns[k - 1].output and src.ref() != rnns[k - 1].output.ref():
            return {}
    names = list(blocks)
    norms = {}
    n = min(n, len(x))
    for lo in range(0, n, chunk):
        hi = min(lo + chunk, n)
        x_t = tf.constant(x[lo:hi, -1], tf.float32)
        tau_t = tf.constant(tau[lo:hi, -1], tf.float32)
        prev = [tf.constant(s[lo:hi, -2], tf.float32) for s in seqs]
        with tf.GradientTape(persistent=True) as tape:
            tape.watch(prev)
            tape.watch(x_t)
            inp, new = x_t, []
            for r, p in zip(rnns, prev):
                out, _ = r.cell((inp, tau_t), [p])
                new.append(out)
                inp = out
        for i, b in enumerate(names):
            lb, ib = blocks[b]
            a_name = "input" if i == 0 else names[i - 1]
            src = x_t if i == 0 else prev[blocks[a_name][0]]
            jac = tape.batch_jacobian(new[lb], src).numpy()
            rows = slice(None) if ib is None else ib
            if i == 0:
                jac = jac[:, rows, :]
            else:
                ia = blocks[a_name][1]
                jac = jac[:, rows][:, :, slice(None) if ia is None else ia]
            norms.setdefault((b, a_name), []).append(
                np.linalg.svd(jac, compute_uv=False)[:, 0])
        del tape
    return {k: float(np.median(np.concatenate(v))) for k, v in norms.items()}


def lrc_box(model, seqs, tau):
    """(share of LRC units with max_t |v| > 2 |vleak|, max dt_sub)."""
    viol, total = 0, 0
    for r, s in zip(rnn_layers(model), seqs):
        cells = [m for m in [r.cell, *r.cell.submodules]
                 if isinstance(m, LRC_Cell)]
        if not cells:
            continue
        vleak = np.abs(cells[0]._params["vleak"].numpy())
        vmax = np.abs(s).max(axis=(0, 1))
        viol += int((vmax > 2 * vleak).sum())
        total += vleak.size
    if not total:
        return {}
    return {"box_viol": viol / total, "dtsub_max": float(tau.max() / UNFOLDS)}


def measure(model, wiring, size, x, t, idx=None, jac=True):
    seqs, out, tau = forward(model, x, t)
    if idx is not None:
        seqs, out, tau, x = ([s[idx] for s in seqs], out[idx], tau[idx], x[idx])
    blocks = block_index(wiring, size, len(seqs))
    row, last = {}, {}
    row["S_input"] = unit_sd(x[:, -1])
    row["S_input_s0"] = unit_sd(x[:, 0])
    for b, (layer, ix) in blocks.items():
        s = seqs[layer] if ix is None else seqs[layer][..., ix]
        row[f"S_{b}"] = last[b] = unit_sd(s[:, -1])
        row[f"S_{b}_s0"] = unit_sd(s[:, 0])
    row["S_output"] = unit_sd(out[:, -1])
    chain = ["input", *blocks, "output"]
    for a, b in zip(chain[:-1], chain[1:]):
        with np.errstate(all="ignore"):
            row[f"gact_{b}_from_{a}"] = row[f"S_{b}"] / row[f"S_{a}"]
    with np.errstate(all="ignore"):
        row["gact_end"] = last[list(blocks)[-1]] / row["S_input"]
    row["out_spread"] = row["S_output"]
    if jac and len(x) > 1:
        for (b, a), v in one_step_jacobians(model, seqs, x, tau, blocks).items():
            row[f"gj_{b}_from_{a}"] = v
    row.update(lrc_box(model, seqs, tau))
    row["n_windows"] = len(x)
    return row


def grad_probe(model, task):
    """Gradient RMS per variable on minibatch 0 and the relative update size
    after 1 and GRAD_STEPS optimizer steps on minibatches 0..GRAD_STEPS-1."""
    xs, ts, ys = task.train
    bs = BATCH[task.task]
    batches = [(xs[i * bs:(i + 1) * bs], ts[i * bs:(i + 1) * bs],
                ys[i * bs:(i + 1) * bs]) for i in range(GRAD_STEPS)]
    variables = model.trainable_variables
    theta0 = [v.numpy().copy() for v in variables]
    x0, t0, y0 = batches[0]
    with tf.GradientTape() as tape:
        loss = model.compiled_loss(tf.constant(y0), model((x0, t0),
                                                          training=True))
    grads = tape.gradient(loss, variables)
    rms = {v.name: (float(np.sqrt(np.mean(np.square(g.numpy()))))
                    if g is not None else None)
           for v, g in zip(variables, grads)}
    out = {"grad_rms": json.dumps(rms), "loss0": float(loss)}

    def rel(per_var=False):
        d = [v.numpy() - a for v, a in zip(variables, theta0)]
        tot = float(np.sqrt(sum((x ** 2).sum() for x in d))
                    / np.sqrt(sum((a ** 2).sum() for a in theta0)))
        if not per_var:
            return tot
        return tot, {v.name: float(np.linalg.norm(x) / max(np.linalg.norm(a), 1e-30))
                     for v, x, a in zip(variables, d, theta0)}

    for k, (xb, tb, yb) in enumerate(batches, start=1):
        model.train_on_batch((xb, tb), yb)
        if k == 1:
            out["upd1"] = rel()
    out["upd10"], per = rel(per_var=True)
    out["upd10_var"] = json.dumps(per)
    return out


# --- interventions --------------------------------------------------------- #

def cells_of(model, cls):
    return [m for m in model.submodules if isinstance(m, cls)]


def lrc_intervention(model, code, seed):
    """L1..L5 on every LRC_Cell of ``model`` in place."""
    glorot = tf.keras.initializers.GlorotUniform
    for i, c in enumerate(cells_of(model, LRC_Cell)):
        p = c._params
        if code == "L1":
            p["vleak"].assign(p["vleak"] * 5.0)
        elif code == "L2":
            p["mu"].assign(tf.zeros_like(p["mu"]))
        elif code == "L3":
            p["sensory_mu"].assign(tf.zeros_like(p["sensory_mu"]))
        elif code == "L4":
            p["h"].assign(glorot(seed=seed * 100 + i)(p["h"].shape))
        elif code == "L5":
            p["sensory_h"].assign(glorot(seed=seed * 100 + 50 + i)(
                p["sensory_h"].shape))
        else:
            raise ValueError(code)


class _Scaled:
    """A head followed by a fixed per-unit factor (C2)."""

    def __init__(self, layer, factor):
        self.layer, self.factor = layer, factor

    def __call__(self, x):
        return self.layer(x) * self.factor


def cfc_intervention(model, code, seed):
    """C1..C4 on every CfC_LRC_Cell of ``model`` in place (C5 is a build
    option: elastance_one)."""
    rng = np.random.default_rng(seed)
    for i, c in enumerate(cells_of(model, CfC_LRC_Cell)):
        bb = c._backbone[0]
        if code == "C1":
            bb.kernel.assign(tf.keras.initializers.Orthogonal(
                seed=seed * 100 + i)(bb.kernel.shape))
        elif code == "C2":
            v = tf.constant(rng.uniform(-0.2, 0.2, c.units), tf.float32)
            object.__setattr__(c, "_ff1", _Scaled(c._ff1, v))
            object.__setattr__(c, "_ff2", _Scaled(c._ff2, v))
        elif code == "C3":
            bb.activation = lambda z: tf.nn.sigmoid(4.0 * LECUN_SLOPE * z)
        elif code == "C4":
            for head in (c._ff1, c._ff2, c._time_a, c._time_b):
                k = head.kernel
                if k.shape[0] != k.shape[1]:
                    raise ValueError("C4 needs a square head kernel")
                head.kernel.assign(k * tf.eye(k.shape[0]))
        else:
            raise ValueError(code)


def apply_cal_by_hand(model, factors, wiring, size):
    """vleak, h and sensory_h of every LRC_Cell scaled per NCP slice by the
    static factors (the registry's init_slice_scale), in place. The slices
    are recomputed from the wiring (ncps order [motor | command | inter]),
    not read from the cell, which a plain lrc build does not carry."""
    for c in cells_of(model, LRC_Cell):
        if wiring == "ncp":
            inter, command, motor = ncp_layer_sizes(size)
            sl = {"motor": (0, motor), "command": (motor, motor + command),
                  "inter": (motor + command, c.units)}
        else:
            sl = {"all": (0, c.units)}
        col = np.ones(c.units, np.float32)
        for name, (a, b) in sl.items():
            col[a:b] = factors.get(name, factors.get("inter"))
        col = tf.constant(col)
        for k in ("h", "sensory_h"):
            c._params[k].assign(c._params[k] * col)
        c._params["vleak"].assign(c._params["vleak"] * col)


# --- arms ------------------------------------------------------------------ #

def arms(task_name, variant):
    """[(arm label, cell, wiring, cell kwargs extra, size_from, post, depth)]:
    size_from = (cell, wiring, extra) whose budget width is used, post a
    callable(model, seed) applied after the build."""
    ltc = "ltc_minel" if task_name == "pa" else "ltc"
    cal = CAL[task_name]
    out = []
    if variant == "base":
        for c in (ltc, "lrc", "lrc_init", cal, "cfc_lrc"):
            for w in WIRINGS:
                out.append((c, c, w, {}, None, None, None))
    elif variant == "depth":
        for c in ("lrc", ltc):
            for n in range(1, 6):
                out.append((f"{c}_L{n}", c, "dense3", {}, ("lrc", "dense3", {}),
                            None, n))
    elif variant == "factorial":
        for combo in itertools.product((0, 1), repeat=4):
            on = dict(zip("VMFG", combo))
            ranges = {k: LRC_INIT_RANGES[k] for f in "VMG" if on[f]
                      for k in FACTORS[f]}
            extra = {}
            if ranges:
                extra["initialization_ranges"] = ranges
            if on["F"]:
                extra["init_fanin_scale"] = "units"
            label = "fac_" + "".join(f for f in "VMFG" if on[f]) or "fac_"
            out.append((label if label != "fac_" else "fac_none", "lrc", "ncp",
                        extra, ("lrc", "ncp", {}), None, None))
    elif variant == "samemask":
        out.append((f"{ltc}_at_lrc", ltc, "ncp", {}, ("lrc", "ncp", {}),
                    None, None))
        out.append(("lrc", "lrc", "ncp", {}, None, None, None))
    elif variant == "single":
        same_l, same_c = ("lrc", "ncp", {}), ("cfc_lrc", "ncp", {})
        out.append(("L0", "lrc", "ncp", {}, same_l, None, None))
        for code in ("L1", "L2", "L3", "L4", "L5"):
            out.append((code, "lrc", "ncp", {}, same_l,
                        lambda m, s, code=code: lrc_intervention(m, code, s),
                        None))

        def lall(m, s):
            for code in ("L1", "L2", "L3", "L4", "L5"):
                lrc_intervention(m, code, s)
        out.append(("Lall", "lrc", "ncp", {}, same_l, lall, None))
        out.append(("C0", "cfc_lrc", "ncp", {}, same_c, None, None))
        for code in ("C1", "C2", "C3", "C4"):
            out.append((code, "cfc_lrc", "ncp", {}, same_c,
                        lambda m, s, code=code: cfc_intervention(m, code, s),
                        None))
        out.append(("C5", "cfc_lrc", "ncp", {"elastance_one": True}, same_c,
                    None, None))

        def call(m, s):
            for code in ("C1", "C3", "C4", "C2"):   # C4 needs the raw heads
                cfc_intervention(m, code, s)
        out.append(("Call", "cfc_lrc", "ncp", {"elastance_one": True}, same_c,
                    call, None))
    else:
        raise ValueError(f"unknown variant {variant!r}")
    return out


def build_arm(task, cell, wiring, extra, size_from, depth, sizes):
    kw = cell_kw(cell, extra)
    key = size_from or (cell, wiring, extra)
    skey = (key[0], key[1], json.dumps(key[2], sort_keys=True, default=str))
    if skey not in sizes:
        sizes[skey] = budget_size(task, key[1], key[0], cell_kw(key[0], key[2]))
    size = sizes[skey]
    if depth is not None:
        old = pa_model.DENSE3_LAYERS, lv_model.DENSE3_LAYERS
        pa_model.DENSE3_LAYERS = lv_model.DENSE3_LAYERS = depth
        try:
            model = task.build(wiring, cell, size, **kw)
        finally:
            pa_model.DENSE3_LAYERS, lv_model.DENSE3_LAYERS = old
    else:
        model = task.build(wiring, cell, size, **kw)
    return model, size


def calcheck_rows(task, seed, sizes):
    """Registry lrc_cal* against lrc + the static factors by hand (ncp)."""
    cal = CAL[task.task]
    factors = registry_cell_kwargs(cal)["init_slice_scale"]
    rows = []
    for wiring in WIRINGS:
        a, size = build_arm(task, cal, wiring, {}, None, None, sizes)
        b, _ = build_arm(task, "lrc", wiring, {}, (cal, wiring, {}), None,
                         sizes)
        apply_cal_by_hand(b, factors, wiring, size)
        # same build order, so the variables pair up by position (names carry
        # per-model layer suffixes)
        dparam = max(float(np.abs(u.numpy() - v.numpy()).max())
                     for u, v in zip(a.trainable_variables,
                                     b.trainable_variables, strict=True))
        t = task.times(["real"])["real"]
        sa, _, _ = forward(a, task.val_x[:64], t[:64])
        sb, _, _ = forward(b, task.val_x[:64], t[:64])
        dstate = max(float(np.abs(x - y).max()) for x, y in zip(sa, sb))
        rows.append(dict(arm=f"{cal}_vs_manual", cell=cal, wiring=wiring,
                         size=size, max_param_diff=dparam,
                         max_state_diff=dstate))
    return rows


def run(task_name, variant, seeds, conditions, grad, log=print):
    rows = []
    for seed in seeds:
        task = Task(task_name, seed)
        sizes = {}
        if variant == "calcheck":
            for r in calcheck_rows(task, seed, sizes):
                rows.append(dict(task=task_name, variant=variant, seed=seed, **r))
            continue
        times = task.times(conditions)
        for label, cell, wiring, extra, size_from, post, depth in arms(
                task_name, variant):
            model, size = build_arm(task, cell, wiring, extra, size_from,
                                    depth, sizes)
            if post is not None:
                post(model, seed)
            base = dict(task=task_name, variant=variant, arm=label, cell=cell,
                        wiring=wiring, seed=seed, size=size,
                        depth=depth or (3 if wiring == "dense3" else 1),
                        params=int(sum(np.prod(v.shape)
                                       for v in model.trainable_variables)))
            for cond, t in times.items():
                rows.append({**base, "time": cond, "subset": "all",
                             **measure(model, wiring, size, task.val_x, t)})
                if task.start_idx is not None:
                    rows.append({**base, "time": cond, "subset": "start",
                                 **measure(model, wiring, size, task.val_x, t,
                                           idx=task.start_idx, jac=False)})
            if grad:
                g = grad_probe(model, task)
                for r in rows[-len(times) * (2 if task.start_idx is not None
                                             else 1):]:
                    if r["time"] == "real" and r["subset"] == "all":
                        r.update(g)
            log(f"{task_name} {variant} {label} {wiring} seed {seed} size {size}: "
                f"gact_end {rows[-1].get('gact_end', float('nan')):.3g}")
            tf.keras.backend.clear_session()
    return pd.DataFrame(rows)


def parse_seeds(text):
    out = []
    for part in text.split(","):
        a, _, b = part.partition("-")
        out += list(range(int(a), int(b or a) + 1))
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--task", required=True, choices=tuple(BUDGET))
    ap.add_argument("--variant", required=True,
                    choices=("base", "depth", "factorial", "samemask",
                             "single", "calcheck"))
    ap.add_argument("--seeds", default="0-9")
    ap.add_argument("--pa-times", default="const1,median,real,startfix")
    ap.add_argument("--grad", action="store_true")
    ap.add_argument("--out", required=True)
    args = ap.parse_args(argv)
    df = run(args.task, args.variant, parse_seeds(args.seeds),
             args.pa_times.split(","), args.grad)
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    df.to_csv(args.out, index=False)
    print(f"wrote {len(df)} rows to {args.out}")


if __name__ == "__main__":
    main()
