"""Offline estimators for the frozen dissertation panels."""

import hashlib
import json
from pathlib import Path
from collections import defaultdict

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
MIB = 2**20


def load(name):
    return json.loads((ROOT / "reference" / (name + ".json")).read_bytes())


def verify():
    for line in (ROOT / "SHA256SUMS").read_text().splitlines():
        digest, name = line.split("  ")
        if hashlib.sha256((ROOT / name).read_bytes()).hexdigest() != digest:
            raise ValueError(f"Checksum mismatch for {name}")


def group(rows, key="arm"):
    result = defaultdict(list)
    for r in rows:
        result[r[key]].append(r)
    return dict(result)


def vec(rows, key):
    return np.array([r[key] for r in rows])


def require(condition, message):
    if not condition:
        raise ValueError(message)


def clustered(values, groups, seed):
    sums, counts = defaultdict(float), defaultdict(int)
    for value, label in zip(values, groups, strict=True):
        sums[label] += value
        counts[label] += 1
    n = len(sums)
    idx = np.random.default_rng(seed).integers(n, size=(10000, n))
    samples = np.array(list(sums.values()))[idx].sum(1) / np.array(
        list(counts.values())
    )[idx].sum(1)
    return dict(
        mean=np.mean(values),
        ci95=np.quantile(samples, [0.025, 0.975]).tolist(),
        lower0125=np.quantile(samples, 0.0125),
        groups=n,
    )


def receipts():
    out = {}
    for cap, rs in group(load("receipts"), "cap").items():
        s = clustered(vec(rs, "delta"), vec(rs, "group"), 20261208)
        require(len(rs) == 450 and s["groups"] == 144, "SROIE selection")
        out["SROIE " + str(cap)] = dict(s, passes=bool(s["lower0125"] >= -0.01))
    dev = group(load("cord"), "budget")
    for cap, rs in dev.items():
        out["CORD " + str(cap)] = clustered(
            vec(rs, "anls") - vec(dev[3072], "anls"), vec(rs, "group"), 20261208
        )
    return out


def document(name):
    arms = group(load(name))
    out = {}
    for a, rows in arms.items():
        rows.sort(key=lambda x: (x["source"], x["q"]))
        out[a] = {
            k: float(vec(rows, k).mean())
            for k in (
                "wall_s",
                "ttft_s",
                "nvml_peak",
                "gpu_allocated_peak",
                "gpu_reserved_peak",
                "backing",
                "anls",
                "em",
                "f1",
            )
            if rows[0].get(k) is not None
        }
    raw = "raw_reuse" if name == "slides" else "raw"
    x, y = arms["packed"], arms[raw]
    require(len(x) == (116 if name == "slides" else 108), "panel size")
    for rows in arms.values():
        require(
            [(r["source"], r["q"]) for r in rows] == [(r["source"], r["q"]) for r in x],
            "pairing",
        )
    require(np.array_equal(vec(x, "digest"), vec(y, "digest")), "trajectory mismatch")
    out["matched"] = len(x)
    if name == "slides":
        # The HF reference order determines first occurrence of each group.
        orig = group(load(name))
        for baseline in ("hf", "raw_reuse"):
            left = orig[baseline]
            by_id = {r["q"]: r for r in x}
            for metric in ("wall_s", "em", "f1"):
                delta = [by_id[r["q"]][metric] - r[metric] for r in left]
                out[metric + "_vs_" + baseline] = clustered(
                    delta, vec(left, "source"), 180310
                )
    if name == "pdf":
        idx = np.random.default_rng(20261213).integers(54, size=(10000, 54))

        def means(a):
            return vec(arms[a], "wall_s").reshape(54, 2).mean(1)[idx].mean(1)

        out["time_saving_vs_hf_975"] = np.quantile(
            1 - means("packed") / means("hf"), [0.0125, 0.9875]
        ).tolist()
        out["ratio_vs_raw_95"] = np.quantile(
            means("packed") / means("raw"), [0.025, 0.975]
        ).tolist()
    return out


def fixed():
    cfg = load("plan")
    ref = load("expected")
    arms = group(load("fixed"))
    require(
        set(arms) == set(cfg["packed"] + cfg["raw"]) and cfg["traces"] == 32,
        "service plan",
    )
    out, arrays = {}, {}
    for a, rows in arms.items():
        require(len(rows) == 32 and len(set(vec(rows, "trial"))) == 32, "trace count")
        for k in ["trial", "digest"]:
            require(np.array_equal(vec(rows, k), vec(arms[944], k)), "unmatched " + k)
        tt, end = vec(rows, "ttft"), vec(rows, "end")
        require(
            tt.shape == (32, 4)
            and tt.max() <= cfg["ttft_s"]
            and end.max() <= cfg["end_s"]
            and np.all(vec(rows, "timely") == 4),
            "deadline",
        )
        require(np.all(vec(rows, "peak") <= vec(rows, "slab")), "charge")
        t = vec(rows, "elapsed")
        arrays[a] = dict(
            goodput_requests_per_s=4 / t,
            ttft_s=tt,
            latency_s=end,
            physical_slab_bytes=vec(rows, "slab"),
            gpu_peak_sampled_bytes=vec(rows, "board"),
            host_peak_sampled_bytes=vec(rows, "host"),
        )
        out[a] = dict(
            rate=np.mean(4 / t),
            pooled=128 / t.sum(),
            slab=vec(rows, "slab").mean() / MIB,
            board=vec(rows, "board").mean() / MIB,
            ttft=tt.mean(),
            end=end.mean(),
        )
    indices = {}
    for step in [1, 4]:
        order = np.random.default_rng(cfg["bootstrap_seed"]).integers(
            32 // step, size=(cfg["draws"], 32 // step)
        )
        indices[step] = (order[:, :, None] * step + np.arange(step)).reshape(-1, 32)
    for a in cfg["raw"]:
        for key, x in arrays[768].items():
            y = arrays[a][key]
            for p in ([None, 95, 99] if x.ndim == 2 else [None]):
                field = key if p is None else f"{key}_{p}"

                def stat(v):
                    return (
                        v.mean(axis=1) if p is None else np.quantile(v, p / 100, axis=1)
                    )

                def effect(i):
                    def score(v):
                        return stat(v[i].reshape(len(i), -1))

                    return score(x) / score(y) - 1

                delta = effect(np.arange(32)[None, :])[0]
                ci, block = [
                    np.quantile(effect(i), [0.025, 0.975]) for i in indices.values()
                ]
                target = ref[str(a)][field]
                np.testing.assert_allclose(
                    [delta, *ci, *block],
                    [target["point"], *target["ci95"], *target["block95"]],
                    atol=1e-12,
                    rtol=0,
                )
                if field == "goodput_requests_per_s":
                    require(ci[0] >= -cfg["loss"], "rate")
                    out[a].update(delta=delta, ci95=ci.tolist(), block95=block.tolist())
                elif field == "physical_slab_bytes":
                    require(delta <= -cfg["minimum_saving"], "capacity")
                else:
                    require(ci[1] <= (cfg["tail"] if p else cfg["loss"]), field)
    return out


def natural():
    result = {}
    for cap, rows in group(load("slide_service"), "nominal_mib").items():
        arms = group(rows)
        result[cap] = {}
        for a, z in arms.items():
            z.sort(key=lambda x: x["trial"])
            require(list(vec(z, "trial")) == list(range(20)), "slide trace ids")
            result[cap][a] = dict(
                lanes=vec(z, "max_lanes").mean(),
                slab=z[0]["slab_mib"],
                rate=np.mean(vec(z, "within_slo") / vec(z, "elapsed_s")),
                correct=np.mean(vec(z, "correct_ontime") / vec(z, "elapsed_s")),
            )

        def rates(a):
            return vec(arms[a], "within_slo") / vec(arms[a], "elapsed_s")

        result[cap]["difference"] = clustered(
            rates("packed") - rates("raw"), range(20), 180310
        )
    for a, z in group(load("pdf_service")).items():
        cases = [c for x in z for c in x["cases"]]
        require(
            len(cases) == 108 and all(c["tokens"] and c["positions"] for c in cases),
            "PDF agreement",
        )
        t = vec(z, "elapsed").sum()
        result[a] = dict(
            rate=vec(cases, "timely").sum() / t,
            correct=vec(cases, "ct").sum() / t,
            seconds=t,
            anls=vec(cases, "anls").mean(),
        )
    return result


def context():
    pairs = group(load("context"), "seed")
    for seed, (raw, packed) in pairs.items():
        require(
            packed["status"] == "OK"
            and packed["peak_charge"] <= packed["cap_mib"] * MIB,
            "credit",
        )
        if seed == 936:
            require(raw["status"] == "CREDIT_EXHAUSTED", "raw refusal")
        else:
            require(raw["digest"] == packed["digest"], "context digest")
    return dict(
        peak_mib=pairs[936][1]["peak_charge"] / MIB,
        reads=pairs[1703][1]["paged_consumer_calls"],
        board_mib=[
            np.mean([pairs[s][i]["nvml"] for s in (811, 812, 813)]) / MIB
            for i in (0, 1)
        ],
    )


def votes():
    from .ensemble import early_exit

    result = {}
    for task, rows in group(load("votes"), "task").items():
        calls = []
        for r in rows:
            a, b, c = r["votes"]
            i, n = early_exit(a, b, lambda: c)
            require(i == r["chosen"] and r["em"][i] == r["score"], "majority mismatch")
            calls.append(n)
        result[task] = dict(
            n=len(rows),
            seed_em=vec(rows, "em").mean(0).tolist(),
            majority=vec(rows, "score").mean(),
            forwards=np.mean(calls),
        )
    return result


EXPERIMENTS = dict(
    votes=votes,
    receipts=receipts,
    format=lambda: load("format"),
    slides=lambda: document("slides"),
    pdf=lambda: document("pdf"),
    model=lambda: document("model"),
    context=context,
    fixed=fixed,
    natural=natural,
)
