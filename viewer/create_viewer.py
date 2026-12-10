#!/usr/bin/env python3
"""
Build a self-contained HTML player-ranking viewer.

Default inputs:
    open-data-projects/data/master/master_players.csv
    open-data-projects/data/master/player_position_percentiles.csv
    open-data-projects/master_data/position_roles_config.yaml

Percentiles are position-specific: every (player_id, position) pair has its own
percentile row, so a player is scored in each position against the players of that
position. Totals / per-90 values come from the master table.

Default output:
    open-data-projects/data/master/player_viewer.html

Run from the repository root:
    python build_player_viewer.py

Optional overrides:
    python build_player_viewer.py --data path/to/master.csv
    python build_player_viewer.py --config path/to/config.yaml
    python build_player_viewer.py --out path/to/player_viewer.html
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import yaml


# ---------------------------------------------------------------------------
# Project paths
# ---------------------------------------------------------------------------

PROJECT_DIR = Path("open-data-projects")

MASTER_DIR = PROJECT_DIR / "data" / "master"
MASTER_DATA_FILE = MASTER_DIR / "master_players.csv"

CONFIG_FILE = PROJECT_DIR / "master_data" / "position_roles_config.yaml"

HTML_OUTPUT = PROJECT_DIR / "viewer" / "player_viewer.html"
POSITIONS_FILE = PROJECT_DIR / "data" / "processed" / "players_positions.csv"  # legacy fallback
PERCENTILES_FILE = MASTER_DIR / "player_position_percentiles.csv"


# ---------------------------------------------------------------------------
# Scoring configuration
# ---------------------------------------------------------------------------

TIERS = ("high", "low", "support")

TIER_CODE = {
    "high": "h",
    "low": "l",
    "support": "s",
}

TIER_RANK = {
    "high": 0,
    "low": 1,
    "support": 2,
}

DEFAULT_WEIGHTS = {
    "high": 2.0,
    "low": 1.0,
    "support": 0.0,
}

# Position-group layout.
# Groups with left/right roles are shown on both sides of the pitch.
GROUP_LAYOUT = {
    "Goalkeeper": [
        (50, 91, "GK"),
    ],
    "Centre Back": [
        (32, 79, "LCB"),
        (68, 79, "RCB"),
    ],
    "Full Back": [
        (10, 68, "LB"),
        (90, 68, "RB"),
    ],
    "Wing Back": [
        (7, 54, "LWB"),
        (93, 54, "RWB"),
    ],
    "Defensive Midfield": [
        (50, 65, "DM"),
    ],
    "Central Midfield": [
        (32, 49, "LCM"),
        (68, 49, "RCM"),
    ],
    "Attacking Midfield": [
        (50, 35, "AM"),
    ],
    "Wide Midfield": [
        (10, 42, "LM"),
        (90, 42, "RM"),
    ],
    "Winger": [
        (13, 22, "LW"),
        (87, 22, "RW"),
    ],
    "Centre Forward": [
        (50, 8, "CF"),
    ],
}
# Muted, high-contrast accent palette designed for the dark viewer theme.
GROUP_COLORS = [
    "#38bdf8",  # sky
    "#2dd4bf",  # teal
    "#a78bfa",  # violet
    "#fbbf24",  # amber
    "#fb7185",  # rose
    "#4ade80",  # green
    "#f97316",  # orange
    "#818cf8",  # indigo
    "#e879f9",  # fuchsia
    "#94a3b8",  # slate
]


# --------------------------------------------------------------------------- loading
def load_table(path: str) -> pd.DataFrame:
    p = Path(path)
    ext = p.suffix.lower()
    if ext in (".xlsx", ".xls"):
        return pd.read_excel(p)
    if ext == ".parquet":
        return pd.read_parquet(p)
    with open(p, "r", encoding="utf-8-sig", errors="replace") as fh:
        first = fh.readline()
    sep = max(["\t", ",", ";", "|"], key=first.count)
    return pd.read_csv(p, sep=sep, encoding="utf-8-sig", low_memory=False)


def load_config(path: Path) -> dict:
    if not path.exists():
        sys.exit(f"Config file not found: {path}")

    cfg = yaml.safe_load(path.read_text(encoding="utf-8"))

    if not isinstance(cfg, dict):
        sys.exit("Config error: YAML must contain a dictionary.")

    for key in ("position_groups", "roles"):
        if key not in cfg:
            sys.exit(f"Config error: missing '{key}' section")

    # Importance weights
    weights = dict(DEFAULT_WEIGHTS)

    for tier, spec in (cfg.get("importance_tiers") or {}).items():
        if tier not in TIERS:
            continue

        spec = spec or {}
        weight = float(spec.get("weight", DEFAULT_WEIGHTS[tier]))

        weights[tier] = (
            weight if spec.get("scored", weight > 0) else 0.0
        )

    cfg["_weights"] = weights
    cfg["_lower"] = set(cfg.get("lower_is_better") or [])

    # Convert every role into the internal high/low/support structure.
    for role, spec in cfg["roles"].items():
        if not isinstance(spec, dict):
            sys.exit(f"Config error: role '{role}' must be a dictionary.")

        metrics = spec.get("metrics")

        if isinstance(metrics, dict):
            # Already in high/low/support format.
            role_metrics = {
                tier: list(metrics.get(tier) or [])
                for tier in TIERS
            }

        elif isinstance(metrics, list):
            # Earlier project format:
            # metrics: [...]
            # metric_importance:
            #   metric_name: high / low / support

            importance = spec.get("metric_importance") or {}

            role_metrics = {
                tier: [] for tier in TIERS
            }

            for metric in metrics:
                tier = importance.get(metric, "high")

                if tier not in TIERS:
                    sys.exit(
                        f"Config error: invalid importance '{tier}' "
                        f"for metric '{metric}' in role '{role}'."
                    )

                role_metrics[tier].append(metric)

        else:
            sys.exit(
                f"Config error: role '{role}' needs a metrics list "
                "or metrics dictionary."
            )

        spec["_m"] = role_metrics

    return cfg

# --------------------------------------------------------------------------- helpers
def num_array(df: pd.DataFrame, col: str) -> np.ndarray:
    if col not in df.columns:
        return np.full(len(df), np.nan)
    return pd.to_numeric(df[col], errors="coerce").to_numpy(dtype=float)


def clean(x, nd: int = 2):
    if x is None or not np.isfinite(x):
        return None
    return round(float(x), nd)


def display_name(row_nick, row_name) -> str:
    nick = "" if pd.isna(row_nick) else str(row_nick).strip()
    if nick and nick.lower() != "nan":
        return nick
    return "" if pd.isna(row_name) else str(row_name).strip()


def detect_percentile_scale(df: pd.DataFrame, cfg: dict) -> float:
    cols = set()
    for spec in cfg["roles"].values():
        for t in ("high", "low"):
            cols.update(f"{m}_percentile" for m in spec["_m"][t])
    mx = 0.0
    for c in cols & set(df.columns):
        v = num_array(df, c)
        if np.isfinite(v).any():
            mx = max(mx, np.nanmax(v))
    return 100.0 if 0 < mx <= 1.0001 else 1.0


# --------------------------------------------------------------------------- scoring
def score_roles(sub, roles, cfg, scale, invert, min_cov, warnings):
    """Return array (n_players, n_roles) of integer scores 1-100 (NaN where not scorable)."""
    n = len(sub)
    out = np.full((n, len(roles)), np.nan)
    weights, lower = cfg["_weights"], cfg["_lower"]
    for j, role in enumerate(roles):
        num, den, total = np.zeros(n), np.zeros(n), 0.0
        for tier in ("high", "low"):
            w = weights[tier]
            if w <= 0:
                continue
            for m in cfg["roles"][role]["_m"][tier]:
                col = f"{m}_percentile"
                if col not in sub.columns:
                    warnings.add(f"no column '{col}' - metric '{m}' ignored in role '{role}'")
                    continue
                total += w
                v = np.clip(num_array(sub, col) * scale, 0, 100)
                if invert and m in lower:
                    v = 100 - v
                ok = np.isfinite(v)
                num[ok] += w * v[ok]
                den[ok] += w
        if total <= 0:
            continue
        with np.errstate(invalid="ignore", divide="ignore"):
            mean = np.where(den / total >= min_cov, num / den, np.nan)
        out[:, j] = np.clip(np.rint(1 + 99 * mean / 100), 1, 100)
    return out


def ordered_metrics(roles, cfg):
    """Union of all metrics of the roles, high-first, then by how many roles use them."""
    info = {}
    for order, role in enumerate(roles):
        for tier in TIERS:
            for m in cfg["roles"][role]["_m"][tier]:
                d = info.setdefault(m, {"rank": 9, "count": 0, "first": len(info)})
                d["rank"] = min(d["rank"], TIER_RANK[tier])
                d["count"] += 1
    return sorted(info, key=lambda m: (info[m]["rank"], -info[m]["count"], info[m]["first"]))


# --------------------------------------------------------------------------- build payload
def normalise_id(value) -> str:
    if pd.isna(value):
        return ""
    text = str(value).strip()
    if text.endswith(".0"):
        text = text[:-2]
    return text


def parse_breakdown(raw) -> list[dict]:
    """'Left Back:1200.5;Left Wing Back:300' -> [{'position':..., 'minutes':...}, ...]"""
    out = []
    if raw is None or pd.isna(raw):
        return out
    for item in str(raw).split(";"):
        if ":" not in item:
            continue
        name, value = item.rsplit(":", 1)
        try:
            minutes = float(value.strip())
        except ValueError:
            continue
        out.append({"position": name.strip(), "minutes": minutes})
    return sorted(out, key=lambda x: x["minutes"], reverse=True)


def load_position_breakdowns(path: Path, df: pd.DataFrame, warnings: set[str]) -> dict:
    """Minutes by position per player: master `positions_breakdown` column, else legacy file."""
    result = {}
    if "positions_breakdown" in df.columns:
        for key, raw in zip(df["_player_key"], df["positions_breakdown"]):
            if key and key not in result:
                breakdown = parse_breakdown(raw)
                if breakdown:
                    result[key] = breakdown
        if result:
            return result
    if not path or not path.exists():
        warnings.add("no positions_breakdown in the master table and no positions file; "
                     "summary pitch will use master-table minutes")
        return {}
    pos_df = load_table(str(path))
    if not {"player_id", "positions_breakdown"}.issubset(pos_df.columns):
        warnings.add(f"{path} must contain player_id and positions_breakdown columns")
        return {}
    for _, row in pos_df.iterrows():
        key = normalise_id(row.get("player_id"))
        breakdown = parse_breakdown(row.get("positions_breakdown"))
        if key and breakdown:
            result[key] = breakdown
    return result


def load_percentiles(path: Path | None, warnings: set[str]) -> pd.DataFrame | None:
    """Position-specific percentiles: one row per (player_id, position)."""
    if not path or not Path(path).exists():
        return None
    pdf = load_table(str(path))
    missing = {"player_id", "position"} - set(pdf.columns)
    if missing:
        sys.exit(f"Percentile file {path} is missing columns: {sorted(missing)}")
    pdf = pdf.copy()
    pdf["_player_key"] = pdf["player_id"].map(normalise_id)
    pdf["position"] = pdf["position"].astype(str).str.strip()
    dup = pdf.duplicated(["_player_key", "position"], keep="first")
    if dup.any():
        warnings.add(f"{int(dup.sum())} duplicate (player_id, position) rows in the percentile file (first kept)")
        pdf = pdf[~dup]
    pct_cols = [c for c in pdf.columns if c.endswith("_percentile")]
    return pdf[["_player_key", "position"] + pct_cols]


def attach_percentiles(df: pd.DataFrame, pdf: pd.DataFrame | None, warnings: set[str]):
    """
    Put the right percentiles on every player-position row.

    * master has several rows per player (one per position): left-join on (player, position),
      so every master row keeps its own totals and gets the percentiles of ITS position.
    * master has one row per player: the percentile table defines the player-position rows;
      totals / per-90 are then player-level and are repeated for every position.
    Returns (dataframe, mode) with mode in {"per-position rows", "per-player rows", "legacy"}.
    """
    if pdf is None:
        if not any(c.endswith("_percentile") for c in df.columns):
            sys.exit("No percentiles found: the percentile file is missing and the master table "
                     "has no *_percentile columns. Use --percentiles-file.")
        warnings.add("percentile file not found; using *_percentile columns of the master table "
                     "(not guaranteed to be position-specific)")
        return df, "legacy"

    stale = [c for c in df.columns if c.endswith("_percentile")]
    if stale:
        warnings.add(f"ignored {len(stale)} *_percentile columns in the master table (the percentile file is used)")
        df = df.drop(columns=stale)

    if df.duplicated("_player_key").any():
        merged = df.merge(pdf, how="left", on=["_player_key", "position"], indicator=True)
        n_missing = int((merged.pop("_merge") == "left_only").sum())
        if n_missing:
            warnings.add(f"{n_missing} master rows have no (player_id, position) row in the percentile file "
                         "(shown without a score)")
        return merged, "per-position rows"

    merged = pdf.merge(df.drop(columns=["position"]), how="inner", on="_player_key")
    n_lost = len(pdf) - len(merged)
    if n_lost:
        warnings.add(f"{n_lost} percentile rows have no player in the master table (dropped)")
    warnings.add("master table has one row per player: totals and per-90 values are player-level and repeat "
                 "for every position; percentiles are position-specific")
    return merged, "per-player rows"


def build_payload(df, cfg, args):
    warnings: set[str] = set()
    for col in ("position", "player_name"):
        if col not in df.columns:
            sys.exit(f"Data error: column '{col}' not found in the master table")
    df = df.copy()
    if "player_id" not in df.columns:
        warnings.add("master table has no player_id column; summary player selection will use player names")
        df["player_id"] = df["player_name"].astype(str)
    df["_player_key"] = df["player_id"].map(normalise_id)
    df["position"] = df["position"].astype(str).str.strip()

    # Position-specific percentiles (player_id + position) -> *_percentile columns on every row.
    df, join_mode = attach_percentiles(df, load_percentiles(args.percentiles_file, warnings), warnings)
    print(f"Percentiles joined on (player_id, position): {join_mode}, {len(df)} player-position rows")
    position_breakdowns = load_position_breakdowns(args.positions_file, df, warnings)

    # Minutes shown/filtered per row. With player-level master rows use the minutes played
    # in that position from the breakdown; otherwise total_minutes of the row.
    minutes_col = num_array(df, "total_minutes")
    if join_mode == "per-player rows":
        lookup = {(k, b["position"].lower()): b["minutes"]
                  for k, bl in position_breakdowns.items() for b in bl}
        in_pos = np.array([lookup.get((k, p.lower()), np.nan)
                           for k, p in zip(df["_player_key"], df["position"])], dtype=float)
        minutes_col = np.where(np.isfinite(in_pos), in_pos, minutes_col)
    df["_minutes"] = minutes_col

    # Ranking tab: a player is listed only under his MOST PLAYED position (first position of the
    # breakdown that has a row; otherwise the row with the most minutes) and with his TOTAL minutes.
    avail: dict[str, dict[str, float]] = {}
    for k, p, m in zip(df["_player_key"], df["position"], df["_minutes"]):
        avail.setdefault(k, {})[p.lower()] = 0.0 if not np.isfinite(m) else float(m)
    main_pos = {}
    for k, positions_here in avail.items():
        choice = next((b["position"].lower() for b in position_breakdowns.get(k, [])
                       if b["position"].lower() in positions_here), None)
        main_pos[k] = choice or max(positions_here, key=positions_here.get)
    df["_is_main"] = [main_pos.get(k) == p.lower() for k, p in zip(df["_player_key"], df["position"])]

    if join_mode == "per-player rows":
        df["_total_minutes"] = num_array(df, "total_minutes")
    else:
        row_sum = df.groupby("_player_key")["_minutes"].transform("sum")
        df["_total_minutes"] = row_sum
    breakdown_total = {k: sum(b["minutes"] for b in bl) for k, bl in position_breakdowns.items() if bl}
    df["_total_minutes"] = [breakdown_total.get(k, t) for k, t in zip(df["_player_key"], df["_total_minutes"])]

    scale = detect_percentile_scale(df, cfg)
    groups_cfg = cfg["position_groups"]
    pos_to_group = {}
    for g, spec in groups_cfg.items():
        for p in spec["positions"]:
            pos_to_group.setdefault(p, g)

    all_positions = list(dict.fromkeys(
        [p for spec in groups_cfg.values() for p in spec["positions"]] + list(cfg.get("source_positions") or [])
    ))
    for p in sorted(set(df["position"]) - set(pos_to_group) - {"nan"}):
        warnings.add(f"position '{p}' in the data is not mapped to any group in the YAML (ignored)")

    # Keep every configured role metric available for the Player summary.
    # Ranking tables remain group-specific, but summary positions can use metrics
    # that are not part of the player's default position group.
    all_configured_metrics = sorted({
        metric
        for role_spec in cfg["roles"].values()
        for tier in TIERS
        for metric in role_spec["_m"][tier]
        if any(col in df.columns for col in (metric, f"{metric}_per90", f"{metric}_percentile"))
    })

    group_colors = {g: GROUP_COLORS[i % len(GROUP_COLORS)] for i, g in enumerate(groups_cfg)}
    groups_out, players_out = {}, {}

    for g, spec in groups_cfg.items():
        roles = [r for r in spec["roles"] if r in cfg["roles"]]
        for r in spec["roles"]:
            if r not in cfg["roles"]:
                warnings.add(f"role '{r}' of group '{g}' has no metric definition (skipped)")
        positions = [p for p in spec["positions"]]
        sub = df[df["position"].isin(positions)].reset_index(drop=True)

        metrics = []
        for m in ordered_metrics(roles, cfg):
            if any(c in df.columns for c in (m, f"{m}_per90", f"{m}_percentile")):
                metrics.append(m)
            else:
                warnings.add(f"metric '{m}' has no column in the data (dropped from '{g}')")
        midx = {m: i for i, m in enumerate(metrics)}
        role_tiers = {}
        for r in roles:
            codes = [""] * len(metrics)
            for tier in TIERS:  # high -> low -> support; first assignment wins
                for m in cfg["roles"][r]["_m"][tier]:
                    if m in midx and not codes[midx[m]]:
                        codes[midx[m]] = TIER_CODE[tier]
            role_tiers[r] = codes
        groups_out[g] = {"roles": roles, "metrics": metrics, "roleTiers": role_tiers,
                         "color": group_colors[g]}

        if sub.empty or not roles:
            for p in positions:
                players_out[p] = []
            continue

        scores = score_roles(sub, roles, cfg, scale, not args.percentiles_pre_inverted,
                             args.min_coverage, warnings)
        has_any = np.isfinite(scores).any(axis=1)
        best = np.where(has_any, np.nanargmax(np.where(np.isfinite(scores), scores, -1), axis=1), -1)

        cols = {}
        for m in metrics:
            pct = num_array(sub, f"{m}_percentile") * scale if f"{m}_percentile" in sub.columns else np.full(len(sub), np.nan)
            cols[m] = (pct, num_array(sub, f"{m}_per90"), num_array(sub, m))

        # Separate, unfiltered metric store for the summary tab. This prevents
        # metrics from other position groups being discarded just because they
        # are not used by the current ranking group's roles.
        all_cols = {}
        for m in all_configured_metrics:
            pct = num_array(sub, f"{m}_percentile") * scale if f"{m}_percentile" in sub.columns else np.full(len(sub), np.nan)
            all_cols[m] = (pct, num_array(sub, f"{m}_per90"), num_array(sub, m))

        minutes = num_array(sub, "_minutes")
        total_minutes = num_array(sub, "_total_minutes")
        is_main = sub["_is_main"].to_numpy(dtype=bool)
        matches = num_array(sub, "matches_played")
        nick = sub["nick_name"] if "nick_name" in sub.columns else pd.Series([np.nan] * len(sub))
        pname = sub["player_name"]
        team = sub["most_played_team"] if "most_played_team" in sub.columns else pd.Series([""] * len(sub))

        for p in positions:
            rows = []
            for i in np.flatnonzero((sub["position"] == p).to_numpy()):
                rows.append({
                    "id": normalise_id(sub["_player_key"].iloc[i]),
                    "n": display_name(nick.iloc[i], pname.iloc[i]),
                    "p": p,
                    "t": "" if pd.isna(team.iloc[i]) else str(team.iloc[i]),
                    "min": int(minutes[i]) if np.isfinite(minutes[i]) else 0,
                    "tm": int(total_minutes[i]) if np.isfinite(total_minutes[i]) else 0,
                    "main": bool(is_main[i]),
                    "mp": int(matches[i]) if np.isfinite(matches[i]) else None,
                    "r": roles[best[i]] if best[i] >= 0 else None,
                    "s": int(scores[i, best[i]]) if best[i] >= 0 else None,
                    "rs": [int(x) if np.isfinite(x) else None for x in scores[i]],
                    "v": [[clean(cols[m][0][i], 1), clean(cols[m][1][i]), clean(cols[m][2][i])] for m in metrics],
                    "allValues": {
                        m: [clean(all_cols[m][0][i], 1), clean(all_cols[m][1][i]), clean(all_cols[m][2][i])]
                        for m in all_configured_metrics
                    },
                })
            players_out[p] = rows

        # Build pitch positions using YAML position groups, not individual
    # StatsBomb positions.
    positions_out = []

    for group, slots in GROUP_LAYOUT.items():
        if group not in groups_cfg:
            continue

        group_positions = groups_cfg[group]["positions"]

        # Number of player rows across all underlying positions.
        player_count = sum(
            sum(1 for row in players_out.get(position, []) if row["main"])
            for position in group_positions
        )

        for x, y, abbreviation in slots:
            positions_out.append({
                "name": group,
                "abbr": abbreviation,
                "x": x,
                "y": y,
                "group": group,
                "color": group_colors[group],
                "count": player_count,
                "positions": group_positions,
            })

    # Warn if a YAML group does not have a pitch layout.
    for group in groups_cfg:
        if group not in GROUP_LAYOUT:
            warnings.add(
                f"no pitch coordinates for position group '{group}' "
                "(add it to GROUP_LAYOUT)"
            )

    # Assemble a player-centric payload for the Player summary tab.
    summary_players = {}
    for position, rows in players_out.items():
        group = pos_to_group.get(position)
        if not group:
            continue
        group_data = groups_out[group]
        for row in rows:
            pid = row["id"] or row["n"]
            player = summary_players.setdefault(pid, {
                "id": pid, "n": row["n"], "team": row["t"],
                "positionsBreakdown": position_breakdowns.get(pid, []),
                "entries": {}
            })
            player["entries"][position] = {
                "position": position,
                "group": group,
                "minutes": row["min"],
                "bestRole": row["r"],
                "score": row["s"],
                "roles": group_data["roles"],
                "metrics": group_data["metrics"],
                "roleTiers": group_data["roleTiers"],
                "values": [
                    row.get("allValues", {}).get(metric, [None, None, None])
                    for metric in group_data["metrics"]
                ],
                "allValues": row.get("allValues", {}),
            }

    # If the separate position-breakdown file is absent/incomplete, derive a
    # fallback breakdown from the master table's position-specific minutes.
    for player in summary_players.values():
        if not player["positionsBreakdown"]:
            player["positionsBreakdown"] = sorted(
                [{"position": pos, "minutes": entry["minutes"]}
                 for pos, entry in player["entries"].items()],
                key=lambda x: x["minutes"], reverse=True
            )

    metric_categories = {
        "defending": [
            "pressures", "interceptions", "blocks", "clearances",
            "aerial_clearances_won", "aerial_lost", "aerial_won",
            "aerial_duel_win_pct", "tackles_won", "tackles_lost",
            "tackle_success_pct", "dribbled_past", "dribbled_past_pct",
            "ball_recoveries", "dispossessed", "fouls", "yellow_cards", "red_cards"
        ],
        "creating": [
            "regular_passes", "completed_passes", "corners", "completed_corners",
            "forward_passes", "key_passes", "xag", "line_breaking_passes",
            "pass_completion_pct", "corner_completion_pct", "carries",
            "successful_carries", "classified_carries", "carries_with_distance",
            "total_carry_distance", "long_carries_10m", "very_long_carries_20m",
            "dribbles", "completed_dribbles", "incomplete_dribbles",
            "dribbles_with_known_outcome", "nutmegs", "successful_nutmegs",
            "carry_retention_pct", "dribble_success_pct", "average_carry_distance",
            "long_carries_10m_pct", "very_long_carries_20m_pct", "successful_nutmeg_pct"
        ],
        "attacking": [
            "np_shots", "np_xg", "np_shots_on_target", "np_goals",
            "headed_shots", "headed_xg", "headed_shots_on_target", "headed_goals",
            "one_on_one_shots", "one_on_one_xg", "one_on_one_shots_on_target",
            "one_on_one_goals", "penalties", "penalty_goals", "np_conversion_pct",
            "np_shots_on_target_pct", "np_xg_per_shot", "np_goals_minus_xg",
            "headed_conversion_pct", "headed_shots_on_target_pct", "headed_xg_per_shot",
            "one_on_one_conversion_pct", "one_on_one_shots_on_target_pct",
            "one_on_one_xg_per_shot", "penalty_conversion_pct"
        ],
        "goalkeeping": [
            "shots_on_target_faced", "saves", "goals_conceded", "save_pct",
            "xg_against_all_attributed_shots", "xg_against_on_target_shots",
            "goals_prevented", "penalties_faced", "penalties_saved",
            "penalty_goals_conceded", "penalty_save_pct", "gk_actions",
            "actions_per_shot_on_target", "action_type_claim", "action_type_punch",
            "action_type_keeper_sweeper", "action_type_smother", "action_type_collected",
            "action_outcome_fail", "action_outcome_punched_out"
        ]
    }
    # Include any additional YAML metrics that follow the parser naming families,
    # so newly added role metrics do not silently disappear from the summary.
    configured_metrics = set(all_configured_metrics)
    for metric in configured_metrics:
        if metric.startswith(("action_type_", "action_outcome_", "gk_")) or metric in {
            "goals_prevented", "shots_on_target_faced", "saves", "goals_conceded",
            "save_pct", "xg_against_all_attributed_shots", "xg_against_on_target_shots",
            "penalties_faced", "penalties_saved", "penalty_goals_conceded",
            "penalty_save_pct", "gk_actions", "actions_per_shot_on_target"
        }:
            metric_categories["goalkeeping"].append(metric)
        elif metric.startswith(("np_", "headed_", "one_on_one_")) or metric in {
            "penalties", "penalty_goals", "penalty_conversion_pct"
        }:
            metric_categories["attacking"].append(metric)
        elif metric.startswith(("pass_", "carry_", "dribble_", "successful_nutmeg")) or metric in {
            "regular_passes", "completed_passes", "corners", "completed_corners",
            "forward_passes", "key_passes", "xag", "line_breaking_passes",
            "carries", "successful_carries", "classified_carries", "carries_with_distance",
            "total_carry_distance", "long_carries_10m", "very_long_carries_20m",
            "dribbles", "completed_dribbles", "incomplete_dribbles",
            "dribbles_with_known_outcome", "nutmegs", "successful_nutmegs",
            "average_carry_distance"
        }:
            metric_categories["creating"].append(metric)
        elif metric.startswith(("aerial_", "tackle_", "dribbled_past")) or metric in {
            "pressures", "interceptions", "blocks", "clearances", "tackles_won",
            "tackles_lost", "ball_recoveries", "dispossessed", "fouls",
            "yellow_cards", "red_cards"
        }:
            metric_categories["defending"].append(metric)
    metric_categories = {k: list(dict.fromkeys(v)) for k, v in metric_categories.items()}
    payload = {
        "meta": {
            "generated": datetime.now().strftime("%Y-%m-%d %H:%M"),
            "weights": cfg["_weights"], "minCoverage": args.min_coverage,
            "minMinutes": args.min_minutes, "rows": int(len(df)),
            "lowerIsBetter": sorted(cfg["_lower"]),
            "invertLower": not args.percentiles_pre_inverted,
        },
        "positions": positions_out,
        "groups": groups_out,
        "players": players_out,
        "summaryPlayers": summary_players,
        "metricCategories": metric_categories,
    }
    return payload, warnings


# --------------------------------------------------------------------------- HTML
TEMPLATE = r'''<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Scouting tool</title>
<style>
 :root{
  color-scheme:dark;
  --bg:#0b1020;
  --card:#141c2e;
  --card-raised:#19243a;
  --ink:#e8eef9;
  --muted:#9aa9c2;
  --line:#2a3852;
  --head:#1b2941;
  --high:rgba(52,211,153,.25);
  --low:rgba(96,165,250,.25);
  --support:rgba(192,132,252,.24);
  --accent:#60a5fa;
  --accent-strong:#38bdf8;
  --shadow:0 12px 32px rgba(0,0,0,.24);
}
*{box-sizing:border-box}
body{margin:0;font:14px/1.5 system-ui,-apple-system,Segoe UI,Roboto,sans-serif;background:radial-gradient(ellipse at 12% -10%,#172744 0,transparent 42%),var(--bg);color:var(--ink)}
header.top{display:flex;align-items:center;gap:28px;padding:14px 28px;background:rgba(20,28,46,.94);border-bottom:1px solid var(--line);box-shadow:0 6px 24px rgba(0,0,0,.18);position:sticky;top:0;z-index:30;backdrop-filter:blur(14px)}
header.top h1{font-size:19px;letter-spacing:.02em;margin:0;font-weight:750;color:#f8fbff}
nav button{font:inherit;border:0;background:transparent;padding:8px 13px;border:1px solid transparent;border-radius:8px;color:var(--muted);cursor:pointer;transition:background .15s,color .15s,border-color .15s}
nav button:hover{background:#22314b;color:var(--ink)}
nav button.active{color:#eaf5ff;background:#1d3858;border-color:#31577f;font-weight:650}
main{max-width:1500px;margin:0 auto;padding:20px 24px 60px}
.top-row{display:flex;gap:28px;align-items:flex-start;flex-wrap:wrap}
.pitch{position:relative;width:min(560px,100%);aspect-ratio:100/117;border-radius:10px;overflow:hidden;
  background:repeating-linear-gradient(180deg,#174b42 0 8.33%,#123f39 8.33% 16.66%);box-shadow:var(--shadow);border:1px solid #2c655a}
.pitch svg{position:absolute;inset:0;width:100%;height:100%}
.dot{position:absolute;transform:translate(-50%,-50%);width:40px;height:40px;border-radius:50%;border:2px solid #fff;
  background:var(--c);color:#fff;font:700 11px system-ui;cursor:pointer;display:flex;align-items:center;justify-content:center;
  box-shadow:0 1px 4px rgba(0,0,0,.45);transition:transform .12s, box-shadow .12s;padding:0}
.dot:hover:not(:disabled){transform:translate(-50%,-50%) scale(1.15)}
.dot.sel{box-shadow:0 0 0 4px rgba(250,204,21,.95),0 1px 4px rgba(0,0,0,.45);transform:translate(-50%,-50%) scale(1.15)}
.dot.empty{opacity:.35;cursor:default}
.dot i{position:absolute;top:-7px;right:-9px;font:600 10px system-ui;background:#0b1220;color:#eaf2ff;border:1px solid #43536e;border-radius:9px;padding:1px 5px;font-style:normal}
.info{flex:1;min-width:280px;max-width:520px;background:linear-gradient(145deg,var(--card),#111a2b);border:1px solid var(--line);border-radius:12px;padding:17px 19px;box-shadow:var(--shadow)}
.info h2{font-size:15px;margin:0 0 8px}
.info p{margin:6px 0;color:var(--muted)}
.guide-list{margin:8px 0 12px;padding-left:19px;color:var(--muted);font-size:13px;line-height:1.55}.guide-list li{padding:2px 0 4px}.guide-list strong{color:var(--text)}.method-note{font-size:12px;color:var(--muted);border-left:2px solid var(--accent);padding-left:10px;margin:10px 0 14px}
.legend{display:flex;flex-direction:column;gap:6px;margin:10px 0}
.chip{display:inline-block;min-width:46px;text-align:center;padding:2px 8px;border-radius:4px;margin-right:8px;font-weight:600}
.t-h,.chip.h,th.h-h{background:var(--high)} .t-l,.chip.l,th.h-l{background:var(--low)} .t-s,.chip.s,th.h-s{background:var(--support)}
.glegend{display:flex;flex-wrap:wrap;gap:10px;margin-top:10px}
.glegend span{display:flex;align-items:center;gap:5px;font-size:12px;color:var(--muted)}
.glegend b{width:12px;height:12px;border-radius:50%;display:inline-block}
#results{margin-top:26px}
.toolbar{display:flex;flex-wrap:wrap;gap:14px;align-items:end;margin-bottom:10px}
.toolbar h2{margin:0;font-size:18px;flex:1 1 100%}
.toolbar .sub{color:var(--muted);font-size:12px;flex:1 1 100%;margin-top:-10px}
.toolbar label{display:flex;flex-direction:column;font-size:11px;color:var(--muted);gap:3px}
.toolbar input,.toolbar select{font:inherit;padding:5px 8px;border:1px solid var(--line);border-radius:6px;background:#111a2b;color:var(--ink)}
.toolbar input[type=number]{width:90px}
.table-wrap{overflow:auto;max-height:75vh;border:1px solid var(--line);border-radius:11px;background:var(--card);box-shadow:var(--shadow)}
table{border-collapse:separate;border-spacing:0;width:max-content;min-width:100%}
th,td{padding:5px 9px;border-bottom:1px solid var(--line);white-space:nowrap;text-align:left}
th{position:sticky;top:0;z-index:2;background:var(--head);font-size:12px;cursor:pointer;user-select:none;vertical-align:bottom}
th.metric{white-space:normal;min-width:74px;max-width:96px;text-align:center}
td.num{text-align:right;font-variant-numeric:tabular-nums}
td.fb{font-style:italic;opacity:.75}
.c0{position:sticky;left:0;z-index:1;background:var(--card);min-width:40px}
.c1{position:sticky;left:40px;z-index:1;background:var(--card);font-weight:600;border-right:1px solid var(--line)}
th.c0,th.c1{z-index:3;background:var(--head)}
tbody tr:hover td{background-color:#202e46;filter:none}
.score{display:inline-block;min-width:34px;text-align:center;padding:2px 6px;border-radius:5px;color:#fff;font-weight:700}
.empty-msg{padding:30px;text-align:center;color:var(--muted)}
.page-tabs{display:flex;gap:6px}
.page{display:none}.page.active{display:block}
.summary-controls{display:flex;gap:12px;align-items:end;flex-wrap:wrap;margin:4px 0 18px}
.summary-controls label{display:flex;flex-direction:column;gap:4px;font-size:11px;color:var(--muted)}
.summary-controls input,.summary-controls select{font:inherit;padding:7px 9px;border:1px solid var(--line);border-radius:6px;background:#111a2b;color:var(--ink);min-width:170px}
.player-picker{position:relative;min-width:260px;flex:1}
.player-picker input{width:100%}
.player-options{position:absolute;z-index:20;top:100%;left:0;right:0;max-height:260px;overflow:auto;background:var(--card);border:1px solid var(--line);border-radius:7px;box-shadow:0 6px 18px #0002}
.player-options button{display:block;width:100%;padding:8px 10px;text-align:left;background:none;border:0;color:var(--ink);cursor:pointer}
.player-options button:hover{background:var(--head)}
.summary-grid{display:grid;grid-template-columns:minmax(300px, .85fr) minmax(500px, 1.5fr);gap:18px;align-items:start}
.summary-panel{background:linear-gradient(145deg,var(--card),#111a2b);border:1px solid var(--line);border-radius:12px;padding:15px;min-width:0;box-shadow:var(--shadow)}
.summary-panel h2{font-size:15px;margin:0 0 10px}
.summary-pitch{width:100%;max-width:460px;margin:auto}
.summary-pitch .dot{width:38px;height:38px}
.summary-pitch .dot.primary{background:#16a34a!important;opacity:1}
.summary-pitch .dot.secondary{background:#eab308!important;color:#111827;opacity:1}
.summary-pitch .dot.not-played{opacity:.18}
.summary-legend{display:flex;gap:14px;flex-wrap:wrap;margin-top:10px;color:var(--muted);font-size:12px}
.summary-legend i{display:inline-block;width:10px;height:10px;border-radius:50%;margin-right:5px}
.summary-table-wrap{overflow:auto;max-height:620px}
.summary-category-grid{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:10px;align-items:start}
.summary-category{min-width:0;border:1px solid var(--line);border-radius:8px;overflow:hidden}
.summary-category h3{margin:0;padding:8px;background:var(--head);font-size:12px}
.summary-table{width:100%;border-collapse:collapse;font-size:12px}
.summary-table th,.summary-table td{padding:6px 5px;border-bottom:1px solid var(--line);text-align:right}
.summary-table th:first-child,.summary-table td:first-child{text-align:left}
.summary-table th{background:var(--head);font-size:11px}
.summary-table td.t-h{background:var(--high)} .summary-table td.t-l{background:var(--low)} .summary-table td.t-s{background:var(--support)}
.radar-panel{margin-top:18px}
.radar-grid{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:16px}
.radar-card{min-width:0;border:1px solid var(--line);border-radius:8px;padding:10px}
.radar-card h3{margin:0 0 6px;font-size:13px}
.radar-chart{width:100%;height:340px;display:block}
.pctl-cell{font-weight:650;border-radius:4px;text-align:center!important}
.player-link{border:0;background:none;color:#7dd3fc;text-decoration:underline;text-underline-offset:2px;cursor:pointer;font:inherit;font-weight:600;padding:0}
.player-link:hover{color:#a5f3fc}
.comparison-controls .player-picker{min-width:230px}
.comparison-category-grid{display:grid;width:100%;grid-template-columns:repeat(3,minmax(0,1fr));gap:14px;align-items:start;margin-top:12px}
.comparison-intro{width:100%;display:flex;align-items:center;justify-content:center;gap:18px;flex-wrap:wrap;margin:0 0 12px;color:var(--muted);font-size:12px;text-align:center}
.comparison-intro strong{font-size:13px}
.compare-category{min-width:0;border:1px solid var(--line);border-radius:8px;overflow:hidden}
.compare-category h3{margin:0;padding:8px;background:var(--head);font-size:12px}
.compare-table{width:100%;border-collapse:collapse;font-size:12px;table-layout:fixed}
.compare-table th,.compare-table td{padding:6px 7px;border-bottom:1px solid var(--line);text-align:right;font-variant-numeric:tabular-nums}
.compare-table th{background:var(--head);font-size:11px}
.compare-table th:first-child,.compare-table td.metric-name{text-align:left;width:20%;}
.compare-table td.metric-name{font-weight:600;white-space:normal}
.compare-table td.t-h{background:var(--high)} .compare-table td.t-l{background:var(--low)} .compare-table td.t-s{background:var(--support)}
.compare-diff-cell{width:24%;}
.compare-diff{height:19px;position:relative;background:var(--head);border-radius:4px;overflow:hidden;display:flex;align-items:center}
.compare-diff:after{content:"";position:absolute;left:50%;top:0;bottom:0;width:1px;background:var(--muted);opacity:.8}
.compare-diff-fill{position:absolute;height:100%;top:0;}
.compare-diff-fill.left{right:50%;background:#60a5fa}
.compare-diff-fill.right{left:50%;background:#34d399}
.compare-diff-label{position:relative;z-index:1;width:100%;text-align:center;font-size:10px;font-weight:700;color:var(--ink);text-shadow:0 1px 2px var(--card)}
.compare-legend{display:flex;gap:16px;justify-content:center;flex-wrap:wrap;color:var(--muted);font-size:12px;margin:10px 0}
@media(max-width:1100px){.comparison-category-grid{grid-template-columns:repeat(2,minmax(0,1fr))}}
@media(max-width:850px){.compare-table{min-width:760px}.compare-category{overflow:auto}}
@media(max-width:600px){.comparison-category-grid{grid-template-columns:1fr}}
@media(max-width:700px){.radar-grid{grid-template-columns:1fr}}
.summary-empty{padding:40px;text-align:center;color:var(--muted)}
@media(max-width:1100px){.summary-category-grid{grid-template-columns:1fr 1fr}}
@media(max-width:900px){.summary-grid{grid-template-columns:1fr}.summary-pitch{max-width:420px}}
@media(max-width:600px){.summary-category-grid{grid-template-columns:1fr}}
/* Dark-theme finishing touches */
input,select,button{accent-color:var(--accent)}
input:focus,select:focus,button:focus-visible{outline:2px solid #60a5fa;outline-offset:2px}
.toolbar input,.toolbar select,.summary-controls input,.summary-controls select{background:#101a2b;border-color:#34445f;border-radius:8px}
.toolbar input:hover,.toolbar select:hover,.summary-controls input:hover,.summary-controls select:hover{border-color:#58749c}
.summary-category,.compare-category,.radar-card{background:#111a2b;border-color:#2b3a54;border-radius:10px}
.summary-category h3,.compare-category h3,.radar-card h3{background:#1b2941;color:#dce8f8}
.summary-table th,.compare-table th{background:#1b2941;color:#b8c8df}
.summary-table td,.compare-table td{border-color:#293852}
.score{box-shadow:inset 0 1px 0 rgba(255,255,255,.18),0 2px 8px rgba(0,0,0,.25)}
.dot{border:2px solid rgba(241,248,255,.92);box-shadow:0 3px 12px rgba(0,0,0,.35)}
.dot.sel{box-shadow:0 0 0 4px rgba(125,211,252,.95),0 3px 12px rgba(0,0,0,.4)}
.glegend b{box-shadow:0 0 0 2px rgba(255,255,255,.08)}
.table-wrap::-webkit-scrollbar,.summary-table-wrap::-webkit-scrollbar{height:10px;width:10px}
.table-wrap::-webkit-scrollbar-thumb,.summary-table-wrap::-webkit-scrollbar-thumb{background:#34445f;border-radius:8px}
@media(max-width:700px){header.top{align-items:flex-start;flex-direction:column;gap:8px;padding:12px 16px}.page-tabs{width:100%;overflow-x:auto}.page-tabs button{white-space:nowrap}main{padding:16px 12px 40px}}
</style>
</head>
<body>
<header class="top">
  <h1>Scouting tool</h1>
  <nav class="page-tabs"><button class="active" data-page="ranking">Player ranking</button><button data-page="summary">Player summary</button><button data-page="comparison">Player comparison</button></nav>
</header>
<main>
<section id="page-ranking" class="page active">
  <div class="top-row">
    <div class="pitch" id="pitch">
      <svg viewBox="0 0 100 117" preserveAspectRatio="none" fill="none" stroke="rgba(255,255,255,.75)" stroke-width=".4">
        <rect x="2" y="2" width="96" height="113"/>
        <line x1="2" y1="58.5" x2="98" y2="58.5"/>
        <circle cx="50" cy="58.5" r="10"/><circle cx="50" cy="58.5" r=".6" fill="#fff"/>
        <rect x="22" y="2" width="56" height="18"/><rect x="37" y="2" width="26" height="6"/>
        <rect x="22" y="97" width="56" height="18"/><rect x="37" y="109" width="26" height="6"/>
        <circle cx="50" cy="14" r=".6" fill="#fff"/><circle cx="50" cy="103" r=".6" fill="#fff"/>
        <path d="M41 20 A10 10 0 0 0 59 20"/><path d="M41 97 A10 10 0 0 1 59 97"/>
      </svg>
    </div>
    <aside class="info">
      <h2>Explore the 2015/16 player pool</h2>
      <p>This scouting tool brings together players who featured in the <strong>2015/2016 season</strong> of at least one of Europe's four major leagues: <strong>La Liga, Ligue 1, the Premier League and Serie A</strong>. Use it to explore how players performed, compare profiles within a position and identify players whose statistical strengths fit a particular role.</p>
      <h3>How to use the rankings</h3>
      <ol class="guide-list">
        <li><strong>Choose a position:</strong> select a marker on the pitch to open the ranking for that position. The number on each marker indicates how many player entries are available.</li>
        <li><strong>Refine the list:</strong> search by player name, choose a position or best-fitting role, and set a minimum playing-time threshold.</li>
        <li><strong>Change the numbers:</strong> use <em>Values</em> to switch between percentile rankings, per-90 rates and season totals. Select a table heading to sort by that statistic.</li>
        <li><strong>Explore a player:</strong> open the Player summary tab for a detailed profile, or use Player comparison to compare two players in a shared position and role.</li>
      </ol>
      <p class="method-note">The role score is a weighted summary of the player's available role metrics. It is designed to help explore statistical fit, not to serve as a definitive measure of overall ability.</p>
      <div class="legend">
        <div><span class="chip h">High</span>important for the player's best role &ndash; scored</div>
        <div><span class="chip l">Low</span>nice to have in that role &ndash; scored</div>
        <div><span class="chip s">Support</span>role feature, shown only &ndash; not scored</div>
        <div><span class="chip" style="border:1px solid var(--line)">&nbsp;</span>metric not used by the player's best role</div>
      </div>
      <p id="scoring"></p>
      <div class="glegend" id="glegend"></div>
    </aside>
  </div>

  <section id="results" hidden>
    <div class="toolbar">
      <h2 id="res-title"></h2>
      <div class="sub" id="res-sub"></div>
      <label>Search<input id="q" type="search" placeholder="player name"></label>
      <label>Position<select id="positionSel"><option value="">All positions</option></select></label>
      <label>Best role<select id="roleSel"></select></label>
      <label>Min. minutes<input id="minMin" type="number" min="0" step="90"></label>
      <label>Values<select id="modeSel">
        <option value="pct">Percentile</option><option value="p90">Per 90</option><option value="raw">Season total</option></select></label>
      <span id="count" style="color:var(--muted);font-size:12px;padding-bottom:7px"></span>
    </div>
    <div class="table-wrap"><table id="tbl"></table></div>
  </section>
</section>
<section id="page-summary" class="page">
  <div class="summary-controls">
    <label class="player-picker">Player
      <input id="playerSearch" type="search" autocomplete="off" placeholder="Type a player name...">
      <div id="playerOptions" class="player-options" hidden></div>
    </label>
    <label>Position<select id="summaryPosition" disabled><option value="">Select a player</option></select></label>
    <label>Role<select id="summaryRole" disabled><option value="">Select a player</option></select></label>
    <span id="summaryMeta" style="color:var(--muted);font-size:12px;padding-bottom:7px"></span>
  </div>
  <div id="summaryContent" hidden>
    <div class="summary-grid">
      <section class="summary-panel">
        <h2 id="summaryPlayerTitle">Player positions</h2>
        <div class="pitch summary-pitch" id="summaryPitch">
          <svg viewBox="0 0 100 117" preserveAspectRatio="none" fill="none" stroke="rgba(255,255,255,.75)" stroke-width=".4">
            <rect x="2" y="2" width="96" height="113"/><line x1="2" y1="58.5" x2="98" y2="58.5"/>
            <circle cx="50" cy="58.5" r="10"/><circle cx="50" cy="58.5" r=".6" fill="#fff"/>
            <rect x="22" y="2" width="56" height="18"/><rect x="37" y="2" width="26" height="6"/>
            <rect x="22" y="97" width="56" height="18"/><rect x="37" y="109" width="26" height="6"/>
            <circle cx="50" cy="14" r=".6" fill="#fff"/><circle cx="50" cy="103" r=".6" fill="#fff"/>
            <path d="M41 20 A10 10 0 0 0 59 20"/><path d="M41 97 A10 10 0 0 1 59 97"/>
          </svg>
        </div>
        <div class="summary-legend"><span><i style="background:#16a34a"></i>Most played</span><span><i style="background:#eab308"></i>Other positions</span></div>
        <p id="positionBreakdownText" style="color:var(--muted);font-size:12px;margin:12px 0 0"></p>
      </section>
      <section class="summary-panel">
        <h2 id="summaryStatsTitle">Role statistics</h2>
        <div class="summary-table-wrap" id="summaryStats"></div>
        <div class="legend" style="margin-top:12px">
          <div><span class="chip h">High</span>Key role metrics</div>
          <div><span class="chip l">Low</span>Secondary role metrics</div>
          <div><span class="chip s">Support</span>Style/context metrics, not scored</div>
        </div>
      </section>
    </div>
    <section class="summary-panel radar-panel">
      <div class="radar-grid">
        <div class="radar-card"><h3>High-importance metrics</h3><div id="radarHigh" class="radar-chart"></div></div>
        <div class="radar-card"><h3>Low-importance metrics</h3><div id="radarLow" class="radar-chart"></div></div>
      </div>
    </section>
  </div>
  <div id="summaryPlaceholder" class="summary-empty">Search for and select a player to view their position profile and statistics.</div>
</section>
<section id="page-comparison" class="page">
  <div class="summary-controls comparison-controls">
    <label class="player-picker">Left player
      <input id="compareLeftSearch" type="search" autocomplete="off" placeholder="Choose left player...">
      <div id="compareLeftOptions" class="player-options" hidden></div>
    </label>
    <label class="player-picker">Right player
      <input id="compareRightSearch" type="search" autocomplete="off" placeholder="Choose right player...">
      <div id="compareRightOptions" class="player-options" hidden></div>
    </label>
    <label>Position<select id="comparePosition" disabled><option value="">Select players</option></select></label>
    <label>Role<select id="compareRole" disabled><option value="">Select a position</option></select></label>
  </div>
  <div id="compareMessage" class="summary-empty">Select two players to compare their position profiles.</div>
  <div id="compareContent" hidden>
    <section class="summary-panel">
      <h2 id="compareTitle"></h2>
      <div id="compareBars"></div>
    </section>
    <section class="summary-panel radar-panel">
      <div class="radar-grid">
        <div class="radar-card"><h3>High-importance metrics</h3><div id="compareRadarHigh" class="radar-chart"></div></div>
        <div class="radar-card"><h3>Low-importance metrics</h3><div id="compareRadarLow" class="radar-chart"></div></div>
      </div>
    </section>
  </div>
</section>
</main>

<script id="data" type="application/json">__DATA__</script>
<script>
(function(){
const D = JSON.parse(document.getElementById('data').textContent);
const $ = s => document.querySelector(s);
const esc = s => String(s == null ? '' : s).replace(/[&<>"']/g, c => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
const state = {pos:null, sourcePos:'', sortKey:'s', dir:-1, mode:'pct', role:'', q:'', minMin:D.meta.minMinutes || 0};
const WORDS = {np:'NP', xag:'xAG', xg:'xG', pct:'%', gk:'GK'};
const TIER_NAME = {h:'high', l:'low', s:'support'};

function pretty(m){
  const t = m.split('_').map(w => WORDS[w] || w).join(' ');
  return t.charAt(0).toUpperCase() + t.slice(1);
}
function fmt(n, isPct){
  if (n == null) return '–';
  if (isPct) return String(Math.round(n));
  if (Math.abs(n) >= 100 || Number.isInteger(n)) return String(Math.round(n));
  return n.toFixed(2);
}
function disp(v){            // v = [percentile, per90, raw]
  let n, fb = false;
  if (state.mode === 'pct'){ if (v[0] != null) n = v[0]; else { n = v[1] != null ? v[1] : v[2]; fb = true; } }
  else if (state.mode === 'p90'){ n = v[1] != null ? v[1] : v[2]; }
  else n = v[2];
  return [fmt(n, state.mode === 'pct' && !fb), n, fb];
}

/* ---- pitch ---- */
const w = D.meta.weights;
$('#scoring').textContent =
  `Score = weighted mean of percentile metrics (high ×${w.high}, low ×${w.low}) of a role, mapped to an integer 1–100. ` +
  `A role needs at least ${Math.round(D.meta.minCoverage*100)}% of its metric weight available. Generated ${D.meta.generated}.`;
const pitch = $('#pitch');
D.positions.forEach(p => {
  const b = document.createElement('button');
  b.className = 'dot' + (p.count ? '' : ' empty');
  b.style.left = p.x + '%'; b.style.top = p.y + '%'; b.style.setProperty('--c', p.color);
  b.innerHTML = `<span>${esc(p.abbr)}</span>` + (p.count ? `<i>${p.count}</i>` : '');
  b.title = `${p.name} – ${p.count} player rows`;
  b.dataset.pos = p.name; b.disabled = !p.count;
  b.onclick = () => selectPos(p.name);
  pitch.appendChild(b);
});
$('#glegend').innerHTML = Object.entries(D.groups).map(([g, s]) =>
  `<span><b style="background:${s.color}"></b>${esc(g)}</span>`).join('');

/* ---- selection ---- */
function pPositionsForGroup(name){
  const pitchPosition = D.positions.find(x => x.name === name);
  return pitchPosition ? pitchPosition.positions : [];
}
function selectPos(name){
  state.pos = name;
  state.sortKey = 's';
  state.dir = -1;
  state.role = '';
  state.q = '';
  state.sourcePos = '';

  $('#q').value = '';
  $('#positionSel').innerHTML =
    '<option value="">All positions</option>' +
    pPositionsForGroup(name).map(pos => `<option value="${esc(pos)}">${esc(pos)}</option>`).join('');

  document.querySelectorAll('.dot').forEach(d =>
    d.classList.toggle('sel', d.dataset.pos === name)
  );

  const p = D.positions.find(x => x.name === name);
  const g = D.groups[p.group];

  $('#roleSel').innerHTML =
    '<option value="">All roles</option>' +
    g.roles.map(r => `<option>${esc(r)}</option>`).join('');

  $('#res-title').textContent = name;
  $('#res-sub').textContent =
    'Roles: ' + g.roles.join(' · ');

  $('#minMin').value = state.minMin;
  $('#results').hidden = false;

  render();

  $('#results').scrollIntoView({
    behavior: 'smooth',
    block: 'start'
  });
}

/* ---- table ---- */
function scoreBadge(r){
  if (r.s == null) return '–';
  const tip = D.groups[D.positions.find(x => x.name === state.pos).group].roles
    .map((ro, k) => `${ro}: ${r.rs[k] == null ? '–' : r.rs[k]}`).join('\n');
  return `<span class="score" style="background:hsl(${Math.round(r.s*1.2)} 62% 40%)" title="${esc(tip)}">${r.s}</span>`;
}
function render(){
  const p = D.positions.find(x => x.name === state.pos);
  const g = D.groups[p.group];

  // Combine all individual StatsBomb positions belonging to this group.
  const all = p.positions.flatMap(position =>
    D.players[position] || []
  );
  const rows = all.filter(r =>
    r.main &&
    r.tm >= state.minMin &&
    (!state.role || r.r === state.role) &&
    (!state.sourcePos || r.p === state.sourcePos) &&
    (!state.q || r.n.toLowerCase().includes(state.q))
  );
  const key = state.sortKey;
  const get = r => key === 's' ? r.s : key === 'n' ? r.n.toLowerCase() : key === 't' ? (r.t || '').toLowerCase()
                 : key === 'r' ? r.r : key === 'min' ? r.tm : disp(r.v[+key.slice(1)])[1];
  rows.sort((a, b) => {
    const x = get(a), y = get(b);
    if (x == null && y == null) return 0; if (x == null) return 1; if (y == null) return -1;
    return (x < y ? -1 : x > y ? 1 : 0) * state.dir;
  });

  const th = (k, label, cls, title) =>
    `<th class="${cls || ''}" data-k="${k}" title="${esc(title || label)}">${esc(label)}${state.sortKey === k ? (state.dir < 0 ? ' ▼' : ' ▲') : ''}</th>`;
  let h = '<thead><tr>' + th('#', '#', 'c0') + th('n', 'Player', 'c1') + th('t', 'Team') + th('min', 'Min.', '', 'Total minutes across all positions') +
          th('r', 'Best role') + th('s', 'Score');
  g.metrics.forEach((m, i) => {
    const t = state.role ? g.roleTiers[state.role][i] : '';
    h += th('m' + i, pretty(m), 'metric' + (t ? ' h-' + t : ''), m + (t ? ` (${TIER_NAME[t]} for ${state.role})` : ''));
  });
  h += '</tr></thead><tbody>';
  if (!rows.length) h += `<tr><td colspan="${6 + g.metrics.length}" class="empty-msg">No players match the filters.</td></tr>`;
  rows.forEach((r, ri) => {
    const tiers = r.r ? g.roleTiers[r.r] : null;
    let tr = `<tr><td class="num c0">${ri + 1}</td><td class="c1"><button type="button" class="player-link" data-open-player="${esc(r.id || r.n)}">${esc(r.n)}</button></td><td>${esc(r.t)}</td>` +
             `<td class="num">${r.tm}</td><td>${esc(r.r || '–')}</td><td class="num">${scoreBadge(r)}</td>`;
    g.metrics.forEach((m, i) => {
      const [txt, n, fb] = disp(r.v[i]);
      const t = tiers ? tiers[i] : '';
      const tip = `${pretty(m)}${t ? ' – ' + TIER_NAME[t] + ' for ' + r.r : ''}\n` +
                  `percentile ${fmt(r.v[i][0], true)} · per 90 ${fmt(r.v[i][1])} · total ${fmt(r.v[i][2])}`;
      tr += `<td class="num${t ? ' t-' + t : ''}${fb ? ' fb' : ''}" title="${esc(tip)}">${txt}</td>`;
    });
    h += tr + '</tr>';
  });
  $('#tbl').innerHTML = h + '</tbody>';
  $('#count').textContent = `${rows.length} of ${all.filter(r => r.main).length} players`;
  $('#tbl thead').onclick = e => {
    const c = e.target.closest('th'); if (!c || c.dataset.k === '#') return;
    const k = c.dataset.k;
    if (state.sortKey === k) state.dir = -state.dir;
    else { state.sortKey = k; state.dir = (k === 'n' || k === 't' || k === 'r') ? 1 : -1; }
    render();
  };
  $('#tbl tbody').onclick = e => {
    const link = e.target.closest('[data-open-player]');
    if (!link) return;
    const key = link.dataset.openPlayer;
    const player = summaryPlayers.find(x => x.id === key || x.n === key);
    if (player) {
      switchPage('summary');
      selectSummaryPlayer(player);
      $('#summaryContent').scrollIntoView({behavior:'smooth', block:'start'});
    }
  };
}

/* ---- filter controls ---- */
$('#q').addEventListener('input', e => {
  state.q = e.target.value.trim().toLowerCase();
  if (state.pos) render();
});
$('#positionSel').addEventListener('change', e => {
  state.sourcePos = e.target.value;
  if (state.pos) render();
});
$('#roleSel').addEventListener('change', e => {
  state.role = e.target.value;
  if (state.pos) render();
});
$('#minMin').addEventListener('input', e => {
  const value = Number(e.target.value);
  state.minMin = e.target.value === '' || !Number.isFinite(value) ? 0 : Math.max(0, value);
  if (state.pos) render();
});
$('#modeSel').addEventListener('change', e => {
  state.mode = e.target.value;
  if (state.pos) render();
});

/* ---- page tabs ---- */
function switchPage(name){
  document.querySelectorAll('[data-page]').forEach(b => b.classList.toggle('active', b.dataset.page === name));
  document.querySelectorAll('.page').forEach(p => p.classList.toggle('active', p.id === 'page-' + name));
}
document.querySelectorAll('[data-page]').forEach(btn => btn.addEventListener('click', () => switchPage(btn.dataset.page)));

/* ---- player summary ---- */
const summaryPlayers = Object.values(D.summaryPlayers || {}).sort((a,b) => a.n.localeCompare(b.n));
let selectedSummaryPlayer = null;
function primaryPosition(player){
  const b = (player && player.positionsBreakdown || []).slice().sort((a,b)=>(Number(b.minutes)||0)-(Number(a.minutes)||0));
  return b[0]?.position || Object.entries(player?.entries || {}).sort((a,b)=>(Number(b[1].minutes)||0)-(Number(a[1].minutes)||0))[0]?.[0] || '';
}
function playerPositionLabel(player){
  const pos = (player.positionsBreakdown || []).slice().sort((a,b)=>(Number(b.minutes)||0)-(Number(a.minutes)||0)).map(x=>x.position);
  return pos.length ? pos.slice(0,3).join(', ') : Object.keys(player.entries || {}).slice(0,3).join(', ');
}
function playerOptionMarkup(player){
  return `<button type="button" data-player="${esc(player.id)}"><strong>${esc(player.n)}</strong><br><small>${esc(player.team || 'Unknown club')} · ${esc(playerPositionLabel(player) || 'Position unavailable')}</small></button>`;
}
function bindPlayerPicker(inputId, boxId, onSelect, focusFilter){
  const input = $(inputId), box = $(boxId);
  function update(){
    const q = input.value.trim().toLowerCase();
    let candidates = summaryPlayers.filter(p => !q || p.n.toLowerCase().includes(q) || (p.team||'').toLowerCase().includes(q));
    if (focusFilter) candidates = focusFilter(candidates);
    candidates = candidates.slice(0,30);
    box.innerHTML = candidates.map(playerOptionMarkup).join('');
    box.hidden = !candidates.length;
  }
  input.addEventListener('focus', update);
  input.addEventListener('input', update);
  box.addEventListener('click', e => {
    const b=e.target.closest('button[data-player]'); if(!b) return;
    const player=summaryPlayers.find(p=>p.id===b.dataset.player);
    if(player){onSelect(player);box.hidden=true;}
  });
  return {input,box,update};
}

const summaryPitch = $('#summaryPitch');
const pitchSlots = D.positions.map(p => ({...p}));
function canonicalPosition(pos){
  return String(pos || '').trim().toLowerCase().replace(/\s+/g, ' ');
}
function resolvePlayerEntry(player, position){
  if (!player || !player.entries) return null;
  if (player.entries[position]) return player.entries[position];
  const wanted = canonicalPosition(position);
  const match = Object.entries(player.entries).find(([key]) => canonicalPosition(key) === wanted);
  if (match) {
    player.entries[position] = match[1];
    return match[1];
  }
  return null;
}
function positionGroup(pos){
  const wanted = canonicalPosition(pos);
  const found = Object.entries(D.groups).find(([g]) => {
    const groupPos = D.positions.find(x => x.group === g);
    return groupPos && groupPos.positions.some(p => canonicalPosition(p) === wanted);
  });
  return found ? found[0] : null;
}
function slotForPosition(position){
  const group = positionGroup(position);
  if (!group) return null;
  const slots = pitchSlots.filter(p => p.group === group);
  if (slots.length === 1) return slots[0];
  const low = position.toLowerCase();
  if (low.includes('left')) return slots.find(p => /^L/.test(p.abbr)) || slots[0];
  if (low.includes('right')) return slots.find(p => /^R/.test(p.abbr)) || slots[1];
  return slots[0];
}
function drawSummaryPitch(player){
  summaryPitch.querySelectorAll('.summary-dot').forEach(x => x.remove());
  const breakdown = player.positionsBreakdown || [];
  const max = breakdown.length ? Math.max(...breakdown.map(x => Number(x.minutes)||0)) : 0;
  breakdown.forEach((item, index) => {
    const slot = slotForPosition(item.position);
    if (!slot) return;
    const b = document.createElement('div');
    b.className = 'dot summary-dot ' + (index === 0 ? 'primary' : 'secondary');
    b.style.left = slot.x + '%'; b.style.top = slot.y + '%';
    b.textContent = slot.abbr;
    b.title = `${item.position}: ${Math.round(item.minutes).toLocaleString()} minutes`;
    summaryPitch.appendChild(b);
  });
  $('#positionBreakdownText').textContent = breakdown.map(x =>
    `${x.position}: ${Math.round(x.minutes).toLocaleString()} min`
  ).join(' · ');
}
function selectSummaryPlayer(player){
  selectedSummaryPlayer = player;
  $('#playerSearch').value = player.n;
  $('#playerOptions').hidden = true;
  $('#summaryPlaceholder').hidden = true;
  $('#summaryContent').hidden = false;
  $('#summaryPlayerTitle').textContent = player.n + (player.team ? ' · ' + player.team : '');
  drawSummaryPitch(player);

  // Offer the union of positions in the breakdown file AND positions with
  // master-table stat rows. The breakdown is authoritative for the list of
  // played positions; the master table may contain only the primary one.
  const breakdown = player.positionsBreakdown || [];
  const breakdownMinutes = new Map(breakdown.map(x => [x.position, Number(x.minutes) || 0]));
  const positions = [...new Set([
    ...breakdown.map(x => String(x.position || '').trim()).filter(Boolean),
    ...Object.keys(player.entries || {})
  ])].sort((a,b) => {
    const ma = breakdownMinutes.has(a) ? breakdownMinutes.get(a) : Number(player.entries[a]?.minutes) || 0;
    const mb = breakdownMinutes.has(b) ? breakdownMinutes.get(b) : Number(player.entries[b]?.minutes) || 0;
    return mb - ma || a.localeCompare(b);
  });

  // Secondary positions often have no dedicated master-table row. In that
  // case, reuse the player's default (most-played) position statistics, while
  // applying the newly selected position group's own metrics and role tiers.
  const defaultPosition = (player.positionsBreakdown || []).slice()
    .sort((a,b) => (Number(b.minutes)||0) - (Number(a.minutes)||0))[0]?.position;
  const defaultEntry = resolvePlayerEntry(player, defaultPosition) || Object.entries(player.entries || {})
    .map(([position, entry]) => ({position, entry}))
    .sort((a,b) => (Number(b.entry.minutes)||0) - (Number(a.entry.minutes)||0))[0]?.entry || null;

  positions.forEach(position => {
    // Match master-table rows even if the two files differ in case/spacing.
    if (resolvePlayerEntry(player, position)) return;
    const group = positionGroup(position);
    if (!group || !D.groups[group]) return;
    const gd = D.groups[group];
    const fallbackMetrics = new Map();
    if (defaultEntry) {
      // Prefer the full configured-metric store. Older payloads fall back to
      // the metrics/value arrays for backwards compatibility.
      if (defaultEntry.allValues) {
        Object.entries(defaultEntry.allValues).forEach(([metric, value]) => {
          fallbackMetrics.set(metric, value || [null, null, null]);
        });
      } else {
        defaultEntry.metrics.forEach((metric, i) => {
          fallbackMetrics.set(metric, defaultEntry.values[i] || [null, null, null]);
        });
      }
    }
    const metrics = gd.metrics || [];
    const values = metrics.map(metric => fallbackMetrics.get(metric) || [null, null, null]);
    const roleTiers = gd.roleTiers || {};

    // Pick the best role for this position using borrowed percentiles and
    // this position group's high/low importance definitions.
    let bestRole = null, bestScore = -Infinity;
    (gd.roles || []).forEach(role => {
      const tiers = roleTiers[role] || [];
      let weighted = 0, availableWeight = 0, totalWeight = 0;
      tiers.forEach((tier, i) => {
        const weight = tier === 'h' ? Number(D.meta.weights.high) : tier === 'l' ? Number(D.meta.weights.low) : 0;
        if (!weight) return;
        totalWeight += weight;
        const raw = values[i] ? values[i][0] : null;
        if (raw == null || !Number.isFinite(Number(raw))) return;
        const metric = metrics[i];
        const pct = orientedPercentile(metric, raw);
        weighted += pct * weight;
        availableWeight += weight;
      });
      if (totalWeight && availableWeight && availableWeight / totalWeight >= D.meta.minCoverage) {
        const score = weighted / availableWeight;
        if (score > bestScore) { bestScore = score; bestRole = role; }
      }
    });

    player.entries[position] = {
      position, group,
      minutes: breakdownMinutes.get(position) || 0,
      bestRole, score: bestScore > -Infinity ? Math.round(1 + 99 * bestScore / 100) : null,
      roles: gd.roles || [], metrics, roleTiers,
      values,
      allValues: defaultEntry ? (defaultEntry.allValues || Object.fromEntries(defaultEntry.metrics.map((m, i) => [m, defaultEntry.values[i]]))) : {},
      borrowedFrom: defaultEntry ? (defaultEntry.position || positions[0]) : null
    };
  });

  const positionSel = $('#summaryPosition');
  positionSel.innerHTML = positions.map(position => {
    const mins = breakdownMinutes.has(position) ? breakdownMinutes.get(position) : Number(player.entries[position]?.minutes) || 0;
    return `<option value="${esc(position)}">${esc(position)} · ${Math.round(mins).toLocaleString()} min</option>`;
  }).join('');
  positionSel.disabled = !positions.length;
  const preferred = positions[0] || '';
  if (preferred) positionSel.value = preferred;
  updateSummaryRole(true);
  if (typeof syncComparisonLeft === 'function') syncComparisonLeft(player);
}
function updateSummaryRole(useBest){
  if (!selectedSummaryPlayer) return;
  const pos = $('#summaryPosition').value;
  const entry = resolvePlayerEntry(selectedSummaryPlayer, pos);
  const roleSel = $('#summaryRole');
  if (!entry) {
    roleSel.innerHTML = '<option value="">No matching position group</option>';
    roleSel.disabled = true;
    $('#summaryStats').innerHTML = '<div class="summary-empty">This position is not mapped to a position group in the YAML configuration.</div>';
    $('#radarHigh').innerHTML = '';
    $('#radarLow').innerHTML = '';
    return;
  }
  roleSel.innerHTML = entry.roles.map(r => `<option value="${esc(r)}">${esc(r)}</option>`).join('');
  roleSel.disabled = !entry.roles.length;
  // Each position entry carries its own best role. On position changes, reset
  // to that position's best role; otherwise retain a valid selected role.
  const preferredRole = (useBest && entry.bestRole && entry.roles.includes(entry.bestRole))
    ? entry.bestRole
    : (entry.roles.includes(roleSel.value) ? roleSel.value : (entry.bestRole && entry.roles.includes(entry.bestRole) ? entry.bestRole : (entry.roles[0] || '')));
  if (preferredRole) roleSel.value = preferredRole;
  renderSummaryStats();
}
function renderSummaryStats(){
  if (!selectedSummaryPlayer) return;
  const pos = $('#summaryPosition').value;
  const role = $('#summaryRole').value;
  const entry = resolvePlayerEntry(selectedSummaryPlayer, pos);
  if (!entry) return;
  const tiers = entry.roleTiers[role] || [];
  const categories = D.metricCategories || {};
  const isGK = entry.group === 'Goalkeeper';
  const categoryOrder = isGK ? ['goalkeeping','creating'] : ['defending','creating','attacking'];
  let html = '<div class="summary-category-grid">';
  let shown = 0;
  categoryOrder.forEach(category => {
    const allowed = new Set(categories[category] || []);
    const indexes = entry.metrics.map((m,i) => allowed.has(m) ? i : -1).filter(i => i >= 0);
    if (!indexes.length) return;
    html += `<section class="summary-category"><h3>${category === 'goalkeeping' ? 'Goalkeeping' : category[0].toUpperCase()+category.slice(1)}</h3>`+
      '<table class="summary-table"><thead><tr><th>Metric</th><th>Total</th><th>/90</th><th>Pctl</th></tr></thead><tbody>';
    indexes.forEach(i => {
      const m = entry.metrics[i], v = entry.values[i] || [];
      const tier = tiers[i] || '';
      const pct = orientedPercentile(m, v[0]);
      const pStyle = pct == null ? '' : ` style="background:${percentileColor(pct)};color:${pct >= 58 ? '#052e16' : pct <= 42 ? '#7f1d1d' : 'var(--ink)'}"`;
      html += `<tr><td class="${tier ? 't-'+tier : ''}" title="${esc(tier ? tier.toUpperCase()+' importance for '+role : 'Not used by selected role')}">${esc(pretty(m))}</td>`+
        `<td>${fmt(v[2],false)}</td><td>${fmt(v[1],false)}</td><td class="pctl-cell"${pStyle} title="Raw percentile: ${fmt(v[0],true)} · quality-oriented percentile: ${pct == null ? 'not available' : Math.round(pct)}">${fmt(pct,true)}</td></tr>`;
      shown++;
    });
    html += '</tbody></table></section>';
  });
  html += '</div>';
  if (!shown) html = '<div class="summary-empty">No metrics available for this position.</div>';
  $('#summaryStats').innerHTML = html;
  $('#summaryStatsTitle').textContent = `${pos} · ${role || 'Role statistics'}`;
  $('#summaryMeta').textContent = `${entry.minutes.toLocaleString()} minutes in selected position`;
  renderRadar(entry, role, tiers);
}
function orientedPercentile(metric, value){
  if (value == null || !Number.isFinite(Number(value))) return null;
  let v = Number(value);
  if (D.meta.invertLower && (D.meta.lowerIsBetter || []).includes(metric)) v = 100 - v;
  return Math.max(0, Math.min(100, v));
}
function percentileColor(value){
  // 0 = red, 50 = amber, 100 = green.
  const hue = Math.max(0, Math.min(120, Number(value) * 1.2));
  return `hsl(${hue} 72% 78%)`;
}
function renderRadar(entry, role, tiers){
  renderOneRadar('#radarHigh', entry, tiers, 'h', 'high-importance');
  renderOneRadar('#radarLow', entry, tiers, 'l', 'low-importance');
}
function renderOneRadar(selector, entry, tiers, tierCode, label){
  const data = entry.metrics.map((m,i) => ({m, i, v:orientedPercentile(m, entry.values[i] ? entry.values[i][0] : null)}))
    .filter(x => tiers[x.i] === tierCode && x.v != null);
  const el = $(selector);
  if (!data.length) { el.innerHTML = `<div class="summary-empty">No ${label} percentile metrics available for this role.</div>`; return; }
  const items = data.slice(0,12), n = items.length, cx=260, cy=150, radius=105;
  const point = (i, scale) => {
    const a = -Math.PI/2 + 2*Math.PI*i/n;
    return [cx + Math.cos(a)*radius*scale, cy + Math.sin(a)*radius*scale];
  };
  let svg = `<svg viewBox="0 0 520 300" class="radar-chart" role="img" aria-label="${esc(label)} radar for ${esc($('#summaryRole').value)}">`;
  [0.25,0.5,0.75,1].forEach(k => {
    const pts = items.map((_,i)=>point(i,k).join(',')).join(' ');
    svg += `<polygon points="${pts}" fill="none" stroke="var(--line)" stroke-width="1"/>`;
  });
  items.forEach((d,i)=>{
    const [x,y]=point(i,1), [lx,ly]=point(i,1.16);
    svg += `<line x1="${cx}" y1="${cy}" x2="${x}" y2="${y}" stroke="var(--line)"/>`;
    svg += `<text x="${lx}" y="${ly}" fill="var(--ink)" font-size="9" text-anchor="middle" dominant-baseline="middle">${esc(pretty(d.m).slice(0,20))}</text>`;
  });
  const values = items.map((d,i)=>point(i,d.v/100).join(',')).join(' ');
  const stroke = tierCode === 'h' ? '#16a34a' : '#2563eb';
  const fill = tierCode === 'h' ? 'rgba(34,197,94,.25)' : 'rgba(59,130,246,.22)';
  svg += `<polygon points="${values}" fill="${fill}" stroke="${stroke}" stroke-width="2"/>`;
  items.forEach((d,i)=>{const [x,y]=point(i,d.v/100);svg+=`<circle cx="${x}" cy="${y}" r="3.5" fill="${stroke}"/>`;});
  svg += '</svg>';
  el.innerHTML = svg;
}
$('#summaryPosition').addEventListener('change', () => updateSummaryRole(true));
$('#summaryRole').addEventListener('change', renderSummaryStats);
const summaryPicker = bindPlayerPicker('#playerSearch','#playerOptions',selectSummaryPlayer);
document.addEventListener('click', e => {
  if (!e.target.closest('#playerSearch') && !e.target.closest('#playerOptions')) $('#playerOptions').hidden = true;
});

/* ---- player comparison ---- */
let compareLeft = null, compareRight = null;
const leftPicker = bindPlayerPicker('#compareLeftSearch','#compareLeftOptions',p=>{compareLeft=p;renderComparisonSelectors();});
const rightPicker = bindPlayerPicker('#compareRightSearch','#compareRightOptions',p=>{compareRight=p;renderComparisonSelectors();}, candidates=>{
  if(!compareLeft) return candidates;
  const preferred=canonicalPosition(primaryPosition(compareLeft));
  const same=candidates.filter(p=>(p.positionsBreakdown||[]).some(x=>canonicalPosition(x.position)===preferred));
  return [...same,...candidates.filter(p=>!same.includes(p))];
});
function playedPositions(player){
  const mins=new Map((player.positionsBreakdown||[]).map(x=>[canonicalPosition(x.position),Number(x.minutes)||0]));
  Object.entries(player.entries||{}).forEach(([p,e])=>{if(!mins.has(canonicalPosition(p))) mins.set(canonicalPosition(p),Number(e.minutes)||0);});
  return [...mins.entries()].sort((a,b)=>b[1]-a[1]).map(([key])=>{
    const fromBreak=(player.positionsBreakdown||[]).find(x=>canonicalPosition(x.position)===key)?.position;
    return fromBreak || Object.keys(player.entries||{}).find(x=>canonicalPosition(x)===key) || key;
  });
}
function entryForPosition(player,pos){
  if(!player||!pos) return null;
  if(player.entries[pos]) return player.entries[pos];
  const key=Object.keys(player.entries||{}).find(x=>canonicalPosition(x)===canonicalPosition(pos));
  return key ? player.entries[key] : null;
}
function renderComparisonSelectors(){
  $('#compareLeftSearch').value=compareLeft?.n||'';
  $('#compareRightSearch').value=compareRight?.n||'';
  const msg=$('#compareMessage'), content=$('#compareContent'), posSel=$('#comparePosition'), roleSel=$('#compareRole');
  if(!compareLeft||!compareRight){content.hidden=true;msg.hidden=false;msg.textContent='Select two players to compare their position profiles.';posSel.innerHTML='<option value="">Select players</option>';posSel.disabled=true;roleSel.disabled=true;return;}
  const rightPositions=new Set(playedPositions(compareRight).map(canonicalPosition));
  const common=playedPositions(compareLeft).filter(p=>rightPositions.has(canonicalPosition(p)));
  if(!common.length){content.hidden=true;msg.hidden=false;msg.textContent='These two players have no played position in common and cannot be compared.';posSel.innerHTML='<option value="">No common positions</option>';posSel.disabled=true;roleSel.disabled=true;return;}
  msg.hidden=true;posSel.disabled=false;
  const preferred=primaryPosition(compareLeft);
  posSel.innerHTML=common.map(p=>`<option value="${esc(p)}">${esc(p)}</option>`).join('');
  posSel.value=common.find(p=>canonicalPosition(p)===canonicalPosition(preferred))||common[0];
  updateComparisonRole(true);
}
function updateComparisonRole(useBest){
  const pos=$('#comparePosition').value, left=entryForPosition(compareLeft,pos), right=entryForPosition(compareRight,pos);
  if(!left||!right){$('#compareContent').hidden=true;$('#compareMessage').hidden=false;$('#compareMessage').textContent='Position statistics are unavailable for one or both players.';return;}
  const roles=(left.roles||[]).filter(r=>(right.roles||[]).includes(r));
  if(!roles.length){$('#compareContent').hidden=true;$('#compareMessage').hidden=false;$('#compareMessage').textContent='No shared role definition is available for this position.';return;}
  const preferred=left.bestRole && roles.includes(left.bestRole)?left.bestRole:roles[0];
  $('#compareRole').innerHTML=roles.map(r=>`<option value="${esc(r)}">${esc(r)}</option>`).join('');
  $('#compareRole').disabled=false;
  if(useBest||!roles.includes($('#compareRole').value)) $('#compareRole').value=preferred;
  renderComparison();
}
function renderComparison(){
  const pos=$('#comparePosition').value, role=$('#compareRole').value;
  const left=entryForPosition(compareLeft,pos), right=entryForPosition(compareRight,pos);
  if(!left||!right||!role) return;

  // Compare the union of every metric classified as high, low or support
  // by any role belonging to this position, not just the selected role.
  // Show the union of metrics used by any role for this position, but
  // colour each metric according to the currently selected role only.
  const metricOrder=[], seenMetrics=new Set();
  (left.roles||[]).forEach(r=>{
    (left.metrics||[]).forEach((m,i)=>{
      if((left.roleTiers?.[r]||[])[i] && !seenMetrics.has(m)) {
        seenMetrics.add(m);
        metricOrder.push(m);
      }
    });
  });
  const selectedRoleTiers=left.roleTiers?.[role]||[];
  const selectedTierByMetric={};
  (left.metrics||[]).forEach((m,i)=>{
    if(selectedRoleTiers[i]) selectedTierByMetric[m]=selectedRoleTiers[i];
  });
  const lvMap=left.allValues||Object.fromEntries((left.metrics||[]).map((m,i)=>[m,left.values?.[i]||[null,null,null]]));
  const rvMap=right.allValues||Object.fromEntries((right.metrics||[]).map((m,i)=>[m,right.values?.[i]||[null,null,null]]));
  const rows=metricOrder.map(m=>{
    const lv=lvMap[m]||[null,null,null], rv=rvMap[m]||[null,null,null];
    const lp=orientedPercentile(m,lv[0]), rp=orientedPercentile(m,rv[0]);
    return {m,t:selectedTierByMetric[m]||'',lv,rv,lp,rp,diff:lp==null||rp==null?null:lp-rp};
  });
  $('#compareTitle').textContent=`${compareLeft.n} vs ${compareRight.n} · ${pos} · ${role}`;
  let html=`<div class="comparison-intro"><strong><span style="color:#2563eb">■ ${esc(compareLeft.n)} · left</span> &nbsp; <span style="color:#16a34a">■ ${esc(compareRight.n)} · right</span></strong><span>Blue bars extend left when the left player has the higher percentile; green bars extend right when the right player does.</span><span>Metric colours show importance for the selected role; uncoloured metrics are used by other roles in this position.</span></div><div class="comparison-category-grid">`;
  const categories=D.metricCategories||{};
  const isGK=left.group==='Goalkeeper';
  const categoryOrder=isGK?['goalkeeping','creating']:['defending','creating','attacking'];
  const categoryNames={goalkeeping:'Goalkeeping',creating:'Creating',defending:'Defending',attacking:'Attacking'};
  let shown=0;
  categoryOrder.forEach(category=>{
    const allowed=new Set(categories[category]||[]);
    const subset=rows.filter(x=>allowed.has(x.m));
    if(!subset.length) return;
    shown+=subset.length;
    html+=`<section class="compare-category"><h3>${categoryNames[category]}</h3><table class="compare-table"><thead><tr><th>${esc(compareLeft.n)} · Total</th><th>/90</th><th>Metric</th><th class="compare-diff-cell">Percentile difference</th><th>/90</th><th>${esc(compareRight.n)} · Total</th></tr></thead><tbody>`;
    subset.forEach(x=>{
      const tierClass=x.t==='h'?'t-h':x.t==='l'?'t-l':x.t==='s'?'t-s':'';
      const diff=x.diff;
      const width=diff==null?0:Math.min(50,Math.abs(diff)/2);
      const side=diff==null?'':diff>0?'left':diff<0?'right':'';
      const diffLabel=diff==null?'–':`${diff>0?'+':''}${Math.round(diff)} pp`;
      const pctlTitle=`${compareLeft.n}: ${fmt(x.lp,true)} · ${compareRight.n}: ${fmt(x.rp,true)}`;
      html+=`<tr><td>${fmt(x.lv[2],false)}</td><td>${fmt(x.lv[1],false)}</td><td class="metric-name ${tierClass}" title="${esc(x.t ? x.t.toUpperCase()+' importance for '+role : 'Not classified for '+role+'; used by another role in '+pos)}">${esc(pretty(x.m))}</td><td class="compare-diff-cell"><div class="compare-diff" title="${esc(pctlTitle)}"><span class="compare-diff-fill ${side}" style="width:${width}%"></span><span class="compare-diff-label">${diffLabel}</span></div></td><td>${fmt(x.rv[1],false)}</td><td>${fmt(x.rv[2],false)}</td></tr>`;
    });
    html+='</tbody></table></section>';
  });
  if(!shown) html+='<div class="summary-empty">No configured high-, low- or support-importance metrics are available for this position.</div>';
  html+='</div>';
  $('#compareBars').innerHTML=html;
  renderComparisonRadar('#compareRadarHigh',rows.filter(x=>x.t==='h'),'high');
  renderComparisonRadar('#compareRadarLow',rows.filter(x=>x.t==='l'),'low');
  $('#compareContent').hidden=false;$('#compareMessage').hidden=true;
}
function renderComparisonRadar(selector,rows,label){
  const el=$(selector), data=rows.filter(x=>x.lp!=null||x.rp!=null).slice(0,12);
  if(!data.length){el.innerHTML=`<div class="summary-empty">No ${label}-importance percentile metrics available.</div>`;return;}
  const n=data.length,cx=260,cy=150,radius=105;
  const point=(i,v)=>{const a=-Math.PI/2+2*Math.PI*i/n,rr=radius*Math.max(0,Math.min(100,v??0))/100;return [cx+Math.cos(a)*rr,cy+Math.sin(a)*rr];};
  let svg='<svg viewBox="0 0 520 300" class="radar-chart" role="img">';
  [.25,.5,.75,1].forEach(k=>{const pts=data.map((_,i)=>{const a=-Math.PI/2+2*Math.PI*i/n;return `${cx+Math.cos(a)*radius*k},${cy+Math.sin(a)*radius*k}`}).join(' ');svg+=`<polygon points="${pts}" fill="none" stroke="var(--line)"/>`;});
  data.forEach((d,i)=>{const a=-Math.PI/2+2*Math.PI*i/n,[lx,ly]=[cx+Math.cos(a)*radius*1.17,cy+Math.sin(a)*radius*1.17];svg+=`<text x="${lx}" y="${ly}" fill="var(--ink)" font-size="9" text-anchor="middle" dominant-baseline="middle">${esc(pretty(d.m).slice(0,20))}</text>`;});
  for(const [key,color,fill] of [['lp','#2563eb','rgba(37,99,235,.16)'],['rp','#16a34a','rgba(22,163,74,.16)']]){
    const pts=data.map((d,i)=>point(i,d[key]).join(',')).join(' ');svg+=`<polygon points="${pts}" fill="${fill}" stroke="${color}" stroke-width="2"/>`;
    data.forEach((d,i)=>{if(d[key]==null)return;const [x,y]=point(i,d[key]);svg+=`<circle cx="${x}" cy="${y}" r="3" fill="${color}"/>`;});
  }
  svg+='</svg><div class="compare-legend"><span style="color:#2563eb">● '+esc(compareLeft.n)+'</span><span style="color:#16a34a">● '+esc(compareRight.n)+'</span></div>';
  el.innerHTML=svg;
}
$('#comparePosition').addEventListener('change',()=>updateComparisonRole(true));
$('#compareRole').addEventListener('change',renderComparison);
function syncComparisonLeft(player){
  compareLeft=player;
  if(!compareRight) compareRight=summaryPlayers.find(p=>p.id!==player.id)||null;
  renderComparisonSelectors();
}
$('#playerSearch').addEventListener('change',()=>{});
// Selecting a player in Player summary also updates the left-hand comparison player.
})();

</script>
</body>
</html>
'''


def main() -> None:
    ap = argparse.ArgumentParser(
        description="Build the HTML player ranking viewer."
    )

    ap.add_argument(
        "--data",
        type=Path,
        default=MASTER_DATA_FILE,
        help=f"Master player table (default: {MASTER_DATA_FILE})",
    )

    ap.add_argument(
        "--config",
        type=Path,
        default=CONFIG_FILE,
        help=f"Position and role configuration (default: {CONFIG_FILE})",
    )

    ap.add_argument(
        "--out",
        type=Path,
        default=HTML_OUTPUT,
        help=f"HTML output file (default: {HTML_OUTPUT})",
    )

    ap.add_argument(
        "--percentiles-file",
        type=Path,
        default=PERCENTILES_FILE,
        help=(
            "Position-specific percentiles, one row per (player_id, position) "
            f"(default: {PERCENTILES_FILE})"
        ),
    )

    ap.add_argument(
        "--positions-file",
        type=Path,
        default=POSITIONS_FILE,
        help=(
            "Legacy fallback for minutes by position; only used when the master table "
            f"has no positions_breakdown column (default: {POSITIONS_FILE})"
        ),
    )

    ap.add_argument(
        "--min-minutes",
        type=int,
        default=0,
        help="Default minimum minutes filter in the viewer.",
    )

    ap.add_argument(
        "--min-coverage",
        type=float,
        default=0.6,
        help=(
            "Share of a role's metric weight that must be available "
            "to score it (default: 0.6)."
        ),
    )

    ap.add_argument(
        "--percentiles-pre-inverted",
        action="store_true",
        help=(
            "Set if lower-is-better metric percentiles are already "
            "inverted in the master table."
        ),
    )

    args = ap.parse_args()

    # Validate input files
    if not args.data.exists():
        sys.exit(f"Master player file not found: {args.data}")

    if not args.config.exists():
        sys.exit(f"Position-role config not found: {args.config}")

    if not 0 <= args.min_coverage <= 1:
        sys.exit("--min-coverage must be between 0 and 1.")

    # Load data and configuration
    print(f"Loading master player table: {args.data}")
    df = load_table(str(args.data))

    print(f"Loading position-role configuration: {args.config}")
    cfg = load_config(args.config)

    print("Building player ranking data...")
    payload, warnings = build_payload(df, cfg, args)

    # Create HTML output directory if necessary
    args.out.parent.mkdir(parents=True, exist_ok=True)

    # Embed data in the HTML
    data = json.dumps(
        payload,
        ensure_ascii=False,
        separators=(",", ":"),
        allow_nan=False,
    )

    # Prevent embedded data from accidentally closing the script tag
    data = data.replace("</", "<\\/")

    html = TEMPLATE.replace("__DATA__", data)

    args.out.write_text(html, encoding="utf-8")

    n_rows = sum(
        len(players)
        for players in payload["players"].values()
    )

    print()
    print("Player viewer created successfully.")
    print(f"Output: {args.out}")
    print(f"Player-position rows: {n_rows}")
    print(f"Position groups: {len(payload['groups'])}")
    print(f"File size: {args.out.stat().st_size / 1e6:.2f} MB")

    if warnings:
        print()
        print("Warnings:")

        for warning in sorted(warnings):
            print(f"  - {warning}")

if __name__ == "__main__":
    main()