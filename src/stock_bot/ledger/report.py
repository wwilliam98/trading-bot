"""Render analyst attribution to the console (rich) and to a markdown file."""

from datetime import datetime

from rich.console import Console
from rich.table import Table

from stock_bot.config import REPORTS_DIR

_INTERP = (
    "How to read: hit rate = share of signals that pointed the right way. Overconfidence gap "
    "= average stated confidence minus hit rate (positive = more sure than correct). Brier: "
    "lower is better (0.25 = a coin flip). Directional hit rate excludes 'neutral' calls."
)


def render_attribution(result: dict, console: Console, horizon: int) -> None:
    analysts = result["analysts"]
    if not analysts:
        console.print(
            "[yellow]No graded signals yet. Signals need "
            f"{horizon} trading days to mature — run the pipeline, wait, then try again.[/]"
        )
        return

    table = Table(title=f"Analyst attribution (outcome = {horizon} trading days forward)")
    table.add_column("Analyst", style="bold")
    table.add_column("Signals", justify="right")
    table.add_column("Hit rate", justify="right")
    table.add_column("Directional", justify="right")
    table.add_column("Avg conf", justify="right")
    table.add_column("Overconf gap", justify="right")
    table.add_column("Brier", justify="right")
    for name, s in analysts.items():
        hr = s["hit_rate_pct"]
        color = "green" if hr >= 55 else "red" if hr < 45 else "yellow"
        gap = s["overconfidence_gap"]
        gap_str = f"[red]+{gap}[/]" if gap > 10 else str(gap)
        dir_hr = s["directional_hit_rate_pct"]
        table.add_row(
            name.replace("_", " "), str(s["n"]), f"[{color}]{hr}%[/]",
            f"{dir_hr}%" if dir_hr is not None else "-",
            str(s["avg_confidence"]), gap_str, str(s["brier"]),
        )
    console.print(table)

    overall = result["overall"]
    console.print(
        f"[bold]Overall:[/] {overall['n']} signals, {overall['hit_rate_pct']}% hit rate, "
        f"avg confidence {overall['avg_confidence']}, Brier {overall['brier']}"
    )

    cal = result["calibration"]
    if cal:
        ctable = Table(title="Calibration (are confidence levels honest?)")
        ctable.add_column("Confidence", style="bold")
        ctable.add_column("Signals", justify="right")
        ctable.add_column("Avg stated", justify="right")
        ctable.add_column("Actual hit rate", justify="right")
        for row in cal:
            ctable.add_row(
                row["bucket"], str(row["n"]), f"{row['avg_confidence']}",
                f"{row['hit_rate_pct']}%",
            )
        console.print(ctable)
    console.print(f"[dim]{_INTERP}[/]")


def save_attribution_markdown(result: dict, horizon: int) -> str:
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y-%m-%d_%H%M")
    lines = [
        f"# Analyst attribution — {stamp}",
        "",
        f"Outcome horizon: {horizon} trading days forward. Per-ticker signals graded against "
        "the ticker; market-level signals against the benchmark.",
        "",
        "| Analyst | Signals | Hit rate | Directional | Avg conf | Overconf gap | Brier |",
        "|---|---|---|---|---|---|---|",
    ]
    for name, s in result["analysts"].items():
        dir_hr = s["directional_hit_rate_pct"]
        lines.append(
            f"| {name} | {s['n']} | {s['hit_rate_pct']}% "
            f"| {dir_hr if dir_hr is not None else '-'}% | {s['avg_confidence']} "
            f"| {s['overconfidence_gap']} | {s['brier']} |"
        )
    o = result["overall"]
    lines += [
        "",
        f"**Overall:** {o['n']} signals, {o['hit_rate_pct']}% hit rate, "
        f"avg confidence {o['avg_confidence']}, Brier {o['brier']}.",
        "",
    ]
    if result["calibration"]:
        lines += ["## Calibration", "",
                  "| Confidence | Signals | Avg stated | Actual hit rate |", "|---|---|---|---|"]
        for row in result["calibration"]:
            lines.append(
                f"| {row['bucket']} | {row['n']} | {row['avg_confidence']} "
                f"| {row['hit_rate_pct']}% |"
            )
    lines += ["", f"_{_INTERP}_"]
    path = REPORTS_DIR / f"attribution_{stamp}.md"
    path.write_text("\n".join(lines), encoding="utf-8")
    return str(path)
