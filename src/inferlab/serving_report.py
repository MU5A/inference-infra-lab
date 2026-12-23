"""Day 7: judge the predictions from the committed result files and render the tables.

Everything is a pure function of the serving runs, the load generator's check, Day 6's analysis (for
the wave model's two rates) and the table of documentation facts.
"""

from __future__ import annotations

from collections.abc import Mapping

from . import serving as sv
from .decode_report import md

DAY6_MODEL = "qwen2.5-0.5b-q4_k_m"
METRICS = {
    "output_tps": lambda level: level["output_tps"],
    "ttft_s": lambda level: level["ttft_s"]["median"],
    "stream_tps": lambda level: level["stream_tps"]["median"],
}


def figures(serve: Mapping) -> dict[sv.Key, dict]:
    """Each figure is the median over server processes of that process's own value. A level that
    ended with a slow decode probe makes its figure unstable, however well the values agree."""
    out = {}
    for name in sv.CONFIGS:
        for n in sv.CLIENTS:
            levels = [run["levels"][str(n)] for run in serve["configs"][name]["runs"]]
            drifted = sum(bool(level["probe"]["drift"]) for level in levels)
            for metric, read in METRICS.items():
                stats = sv.across_runs([read(level) for level in levels])
                stats["drifted_runs"] = drifted
                stats["stable"] = stats["stable"] and not drifted
                out[(name, n, metric)] = stats
    return out


def wave_model(serve: Mapping, day6: Mapping) -> dict[tuple[str, int], float]:
    rates = day6["models"][DAY6_MODEL]["rates"]
    out = {}
    for config, clients, _ in sv.NEEDS["4"]:
        runs = serve["configs"][config]["runs"]
        prompt = runs[0]["levels"][str(clients)]["prompt_tokens"]["median"]
        out[(config, clients)] = sv.wave_throughput(
            clients, prompt, serve["max_tokens"], rates["tg@0"]["median"], rates["pp@0"]["median"]
        )
    return out


def analyze(serve: Mapping, client: Mapping, day6: Mapping) -> dict:
    figs = figures(serve)
    model = wave_model(serve, day6)
    levels = [
        level
        for c in serve["configs"].values()
        for run in c["runs"]
        for level in run["levels"].values()
    ]
    return {
        "configs": {
            name: {
                metric: {str(n): figs[(name, n, metric)] for n in sv.CLIENTS} for metric in METRICS
            }
            | {
                "speedup": {
                    str(n): figs[(name, n, "output_tps")]["median"]
                    / figs[(name, 1, "output_tps")]["median"]
                    for n in sv.CLIENTS
                },
                "slots_reported": sorted(
                    {r["slots_reported"] for r in serve["configs"][name]["runs"]}, key=str
                ),
            }
            for name in sv.CONFIGS
        },
        "wave": [
            {
                "config": config,
                "clients": clients,
                "modelled": value,
                "measured": figs[(config, clients, "output_tps")]["median"],
                "ratio": figs[(config, clients, "output_tps")]["median"] / value,
                "stable": figs[(config, clients, "output_tps")]["stable"],
            }
            for (config, clients), value in model.items()
        ],
        "requests": sum(level["requests"] for level in levels),
        "failed": sum(level["failed"] for level in levels),
        "throughput_figures_stable": sum(
            figs[(name, n, "output_tps")]["stable"] for name in sv.CONFIGS for n in sv.CLIENTS
        ),
        "levels": len(levels),
        "levels_drifted": sum(bool(level["probe"]["drift"]) for level in levels),
        "levels_contended": sum(level["neighbours"]["contended"] for level in levels),
        "probe_after_tps_min": min(level["probe"]["after_tps"] for level in levels),
        "client_wall_over_ideal": client["wall_over_ideal"],
        "verdicts": sv.judge(figs, model),
    }


# ------------------------------------------------------------------- tables


def _figure(stats: Mapping, scale: float, digits: int) -> str:
    return f"{stats['median'] * scale:.{digits}f}" + ("" if stats["stable"] else " (unstable)")


def _by_clients(a: Mapping, metric: str, scale: float, digits: int, last=None) -> str:
    headers = ["Configuration", *(f"{n} client{'s' if n > 1 else ''}" for n in sv.CLIENTS)]
    rows = []
    for name, c in a["configs"].items():
        row = [name, *(_figure(c[metric][str(n)], scale, digits) for n in sv.CLIENTS)]
        rows.append(row + ([last[1](c)] if last else []))
    return md(headers + ([last[0]] if last else []), rows)


def range_table(a: Mapping) -> str:
    headers = ["Configuration", *(f"{n} client{'s' if n > 1 else ''}" for n in sv.CLIENTS)]
    rows = [
        [
            name,
            *(
                f"{c['output_tps'][str(n)]['min']:.0f} to {c['output_tps'][str(n)]['max']:.0f}"
                for n in sv.CLIENTS
            ),
        ]
        for name, c in a["configs"].items()
    ]
    return md(headers, rows)


def wave_table(a: Mapping) -> str:
    rows = [
        (
            w["config"],
            w["clients"],
            f"{w['modelled']:.0f}",
            f"{w['measured']:.0f}",
            f"{w['ratio']:.2f}" + ("" if w["stable"] else " (unstable)"),
        )
        for w in a["wave"]
    ]
    headers = ["Configuration", "Clients", "Modelled (tokens/s)", "Measured (tokens/s)"]
    return md([*headers, "Measured / modelled"], rows)


def verdict_table(a: Mapping) -> str:
    rows = [
        (v["number"], v["prediction"], v["outcome"], "; ".join(v["failures"]) or "held")
        for v in a["verdicts"]
    ]
    return md(["#", "Prediction", "Outcome", "Detail"], rows)


def _speedup(c: Mapping) -> str:
    """A ratio is only as steady as both of its figures."""
    steady = c["output_tps"]["1"]["stable"] and c["output_tps"]["16"]["stable"]
    return f"{c['speedup']['16']:.2f}x" + ("" if steady else " (unstable)")


def render(a: Mapping) -> str:
    speedup = ("16 against 1", _speedup)
    return "\n\n".join(
        [
            "### Output throughput, all clients together (tokens/s)",
            _by_clients(a, "output_tps", 1, 0, speedup),
            "### Range of that throughput over the three server processes (tokens/s)",
            range_table(a),
            "### Median time to first token (ms)",
            _by_clients(a, "ttft_s", 1000, 0),
            "### Median decode rate of one stream (tokens/s)",
            _by_clients(a, "stream_tps", 1, 1),
            "### The wave model against the measurement",
            wave_table(a),
            "### The ten predictions",
            verdict_table(a),
        ]
    )


# ------------------------------------------------------ the documentation study


def check_facts(study: Mapping) -> list[str]:
    """Every cell needs either a page it was read on or an explicit 'not found'."""
    out = []
    for engine in study["engines"]:
        for topic in study["topics"]:
            fact = study["facts"].get(topic, {}).get(engine)
            if not fact or not fact.get("text"):
                out.append(f"{topic}, {engine}: no entry")
            elif not str(fact.get("url", "")).startswith("https://") and not fact[
                "text"
            ].startswith("Not found"):
                out.append(f"{topic}, {engine}: no source")
    return out


def study_table(study: Mapping) -> str:
    def cell(fact: Mapping) -> str:
        return f"{fact['text']} ([source]({fact['url']}))" if fact.get("url") else fact["text"]

    rows = [
        [topic, *(cell(study["facts"][topic][engine]) for engine in study["engines"])]
        for topic in study["topics"]
    ]
    return md(["Topic", *study["engines"]], rows)
