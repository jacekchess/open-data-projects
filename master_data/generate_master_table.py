
from pathlib import Path
import pandas as pd
import yaml


# ============================================================
# PATHS
# ============================================================

PROCESSED_DIR = Path("open-data-projects/data/processed")
MASTER_DIR = Path("open-data-projects/data/master")

CONFIG_FILE = Path("open-data-projects/master_data/position_roles_config.yaml")

MASTER_OUTPUT = MASTER_DIR / "master_players.csv"
PERCENTILES_OUTPUT = MASTER_DIR / "player_position_percentiles.csv"
QUANTILES_OUTPUT = MASTER_DIR / "position_group_quantiles.csv"
UPDATED_CONFIG_OUTPUT = MASTER_DIR / "position_roles_config_with_quantiles.yaml"


PLAYER_COLUMNS = [
    "player_id",
    "player_name",
    "nick_name",
    "most_played_team",
    "most_played_team_minutes",
    "most_played_competition",
    "most_played_competition_minutes",
    "total_minutes",
    "matches_played",
    "position",
]


STAT_FILES = [
    "defending.csv",
    "passes.csv",
    "goalkeepers.csv",
    "shots.csv",
    "carries_dribbles.csv",
]


QUANTILES = {
    "p10": 0.10,
    "p25": 0.25,
    "p50": 0.50,
    "p75": 0.75,
    "p90": 0.90,
}


# These metrics are already percentages, averages or
# per-event rates. Do not divide them by minutes.
RATE_METRICS = {
    "carry_retention_pct",
    "dribble_success_pct",
    "average_carry_distance",
    "long_carries_10m_pct",
    "very_long_carries_20m_pct",
    "successful_nutmeg_pct",

    "pass_completion_pct",
    "corner_completion_pct",

    "save_pct",
    "penalty_save_pct",
    "actions_per_shot_on_target",

    "np_conversion_pct",
    "np_shots_on_target_pct",
    "np_xg_per_shot",

    "headed_conversion_pct",
    "headed_shots_on_target_pct",
    "headed_xg_per_shot",

    "one_on_one_conversion_pct",
    "one_on_one_shots_on_target_pct",
    "one_on_one_xg_per_shot",

    "penalty_conversion_pct",

    # Newly introduced defending metrics
    "tackle_success_pct",
    "dribbled_past_pct",
    "aerial_duel_win_pct",
}

# Higher values indicate worse performance for these metrics.
# Their percentile rankings will therefore be reversed.
LOWER_IS_BETTER = {
    "aerial_lost",
    "tackles_lost",
    "dribbled_past",
    "dribbled_past_pct",
    "dispossessed",
    "fouls",
    "yellow_cards",
    "red_cards",
    "goals_conceded",
    "penalty_goals_conceded",
    "action_outcome_fail",
}


# ============================================================
# LOAD CONFIGURATION
# ============================================================

def load_config():
    with CONFIG_FILE.open("r", encoding="utf-8") as file:
        return yaml.safe_load(file)


# ============================================================
# POSITION MAPPING
# ============================================================

def build_position_mapping(config):
    position_mapping = {}

    for group_name, group_data in config["position_groups"].items():

        for position in group_data["positions"]:

            if position in position_mapping:
                raise ValueError(
                    f"Position {position} belongs to multiple groups."
                )

            position_mapping[position] = group_name

    expected_positions = set(config.get("source_positions", []))
    mapped_positions = set(position_mapping.keys())

    missing = expected_positions - mapped_positions

    if missing:
        raise ValueError(
            f"Positions missing from YAML: {sorted(missing)}"
        )

    return position_mapping


# ============================================================
# COLLECT METRICS USED BY ALL ROLES
# ============================================================

def collect_role_metrics(config):
    metrics = set()

    for role_data in config["roles"].values():
        role_metrics = role_data.get("metrics", {})

        if isinstance(role_metrics, dict):
            # YAML format: high / low / support
            for tier in ("high", "low", "support"):
                metrics.update(role_metrics.get(tier, []) or [])

        elif isinstance(role_metrics, list):
            # Backwards compatibility with the earlier flat-list format
            metrics.update(role_metrics)

    # Derived metrics and additional parser metrics
    additional_metrics = {
        # Goalkeepers
        "goals_prevented",
        "xg_against_all_attributed_shots",
        "xg_against_on_target_shots",

        # Defending
        "aerial_won",
        "aerial_lost",
        "aerial_duel_win_pct",
        "tackle_success_pct",
        "dribbled_past_pct",

        # Shooting
        "np_goals_minus_xg",
    }

    metrics.update(additional_metrics)

    return sorted(metrics)

# ============================================================
# LOAD PLAYER POSITION TABLE
# ============================================================

def load_players():

    possible_files = [
        PROCESSED_DIR / "players_positions.csv",
        PROCESSED_DIR / "players_position.csv",
    ]

    players_file = next(
        (path for path in possible_files if path.exists()),
        None
    )

    if players_file is None:
        raise FileNotFoundError(
            "Could not find players_position.csv "
            "or players_positions.csv"
        )

    players = pd.read_csv(
        players_file,
        dtype={"player_id": "string"}
    )

    missing_columns = set(PLAYER_COLUMNS) - set(players.columns)

    if missing_columns:
        raise ValueError(
            f"Missing columns in player table: {sorted(missing_columns)}"
        )

    # Keep the position-minute breakdown for exact-position percentiles.
    breakdown_column = next(
        (
            column for column in ("positions_breakdown", "position_breakdown")
            if column in players.columns
        ),
        None
    )

    players = players[PLAYER_COLUMNS].copy()

    if breakdown_column is not None:
        breakdown = pd.read_csv(
            players_file,
            dtype={"player_id": "string"}
        )[["player_id", breakdown_column]].copy()
        if breakdown_column != "positions_breakdown":
            breakdown = breakdown.rename(
                columns={breakdown_column: "positions_breakdown"}
            )
    else:
        # Some pipelines keep the position-minute breakdown in a
        # separate file rather than in players_positions.csv.
        breakdown_files = [
            PROCESSED_DIR / "players_positions_breakdown.csv",
            PROCESSED_DIR / "player_positions_breakdown.csv",
            PROCESSED_DIR / "positions_breakdown.csv",
            PROCESSED_DIR / "player_position_breakdown.csv",
        ]
        breakdown_file = next(
            (path for path in breakdown_files if path.exists()),
            None
        )
        if breakdown_file is None:
            raise ValueError(
                "Could not find a 'positions_breakdown' column in the player "
                "position table or a separate position-breakdown file. "
                "Expected entries such as "
                "'Right Center Back: 3476.5; Right Back: 93.0'."
            )

        breakdown = pd.read_csv(
            breakdown_file,
            dtype={"player_id": "string"}
        )
        if not {"player_id", "positions_breakdown"}.issubset(breakdown.columns):
            raise ValueError(
                f"{breakdown_file} must contain player_id and positions_breakdown."
            )
        breakdown = breakdown[["player_id", "positions_breakdown"]].copy()

    players["player_id"] = players["player_id"].str.strip()
    breakdown["player_id"] = breakdown["player_id"].str.strip()

    if breakdown["player_id"].duplicated().any():
        raise ValueError("Position-breakdown file contains duplicate player_id values.")

    players = players.merge(
        breakdown,
        on="player_id",
        how="left",
        validate="one_to_one",
    )

    players["total_minutes"] = pd.to_numeric(
        players["total_minutes"],
        errors="coerce"
    )

    # Remove players with fewer than 90 minutes.
    players = players[
        players["total_minutes"] >= 90
    ].copy()

    if players["player_id"].duplicated().any():
        raise ValueError(
            "Player position table contains duplicate player_id values."
        )

    return players


# ============================================================
# LOAD AND MERGE STATISTICS
# ============================================================

def load_statistics_file(filename):

    path = PROCESSED_DIR / filename

    if not path.exists():
        raise FileNotFoundError(f"Missing statistics file: {path}")

    df = pd.read_csv(
        path,
        dtype={"player_id": "string"}
    )

    if "player_id" not in df.columns:
        raise ValueError(f"{filename} has no player_id column.")

    # Drop player_name to avoid merge conflicts.
    if "player_name" in df.columns:
        df = df.drop(columns=["player_name"])

    df["player_id"] = df["player_id"].str.strip()

    if df["player_id"].duplicated().any():
        raise ValueError(
            f"{filename} contains duplicate player_id values. "
            "Each statistics file must have one row per player."
        )

    return df


def merge_all_statistics(players):

    master = players.copy()

    for filename in STAT_FILES:

        stats = load_statistics_file(filename)

        overlapping_columns = (
            set(master.columns) & set(stats.columns)
        ) - {"player_id"}

        if overlapping_columns:
            raise ValueError(
                f"Column conflicts in {filename}: "
                f"{sorted(overlapping_columns)}"
            )

        master = master.merge(
            stats,
            on="player_id",
            how="left",
            validate="one_to_one"
        )

    return master


# ============================================================
# SELECT AND NORMALIZE METRICS
# ============================================================

def add_derived_metrics(master):

    master = master.copy()

    # --------------------------------------------------------
    # GOALKEEPER: GOALS PREVENTED
    # --------------------------------------------------------

    if (
        "xg_against_all_attributed_shots" in master.columns
        and "goals_conceded" in master.columns
    ):
        master["goals_prevented"] = (
            pd.to_numeric(
                master["xg_against_all_attributed_shots"],
                errors="coerce"
            )
            -
            pd.to_numeric(
                master["goals_conceded"],
                errors="coerce"
            )
        )

    # --------------------------------------------------------
    # SHOOTING: FINISHING OVERPERFORMANCE
    # --------------------------------------------------------

    if (
        "np_goals" in master.columns
        and "np_xg" in master.columns
    ):
        master["np_goals_minus_xg"] = (
            pd.to_numeric(master["np_goals"], errors="coerce")
            -
            pd.to_numeric(master["np_xg"], errors="coerce")
        )

    return master

def prepare_metrics(master, role_metrics):

    master = add_derived_metrics(master)

    available_metrics = [
        metric
        for metric in role_metrics
        if metric in master.columns
    ]

    missing_metrics = sorted(
        set(role_metrics) - set(available_metrics)
    )

    if missing_metrics:
        print("\nWARNING: These configured metrics were not found:")
        for metric in missing_metrics:
            print(f"  - {metric}")

    for metric in available_metrics:

        master[metric] = pd.to_numeric(
            master[metric],
            errors="coerce"
        )

        # Preserve missing values rather than automatically
        # treating missing measurements as genuine zeroes.

        if metric not in RATE_METRICS:

            per90_column = f"{metric}_per90"

            master[per90_column] = (
                master[metric] * 90 / master["total_minutes"]
            )

    return master, available_metrics

# ============================================================
# CALCULATE PLAYER PERCENTILES BY POSITION GROUP
# ============================================================

def parse_positions_breakdown(value, fallback_position=None, fallback_minutes=None):
    """Parse position-minute text into a {position: minutes} dictionary."""
    result = {}

    if pd.notna(value) and str(value).strip():
        for item in str(value).split(";"):
            if ":" not in item:
                continue
            position_name, minutes_text = item.rsplit(":", 1)
            position_name = position_name.strip()
            try:
                minutes = float(minutes_text.strip())
            except (TypeError, ValueError):
                continue
            if position_name and minutes > 0:
                result[position_name] = result.get(position_name, 0.0) + minutes

    if not result and fallback_position and pd.notna(fallback_minutes):
        result[str(fallback_position).strip()] = float(fallback_minutes)

    return result


def calculate_player_percentiles(master, metrics):
    """Build one percentile row per player-position.

    Primary position: compare against all players whose primary position is
    that exact position. Secondary position: compare this player individually
    against that exact position's primary-position population. Secondary
    players are never added to the population used for anyone else.
    """
    position_minutes_by_player = master.apply(
        lambda row: parse_positions_breakdown(
            row.get("positions_breakdown"),
            row.get("position"),
            row.get("total_minutes"),
        ),
        axis=1,
    )

    # Ensure primary position is represented even if the breakdown omits it.
    for idx, row in master.iterrows():
        primary_position = row.get("position")
        if pd.notna(primary_position) and str(primary_position).strip():
            try:
                fallback_minutes = float(row.get("total_minutes", 0) or 0)
            except (TypeError, ValueError):
                fallback_minutes = 0.0
            position_minutes_by_player.at[idx].setdefault(
                str(primary_position).strip(), fallback_minutes
            )

    positions_played = {
        idx: set(position_minutes)
        for idx, position_minutes in position_minutes_by_player.items()
    }

    source_columns = {}
    for metric in metrics:
        column = metric if metric in RATE_METRICS else f"{metric}_per90"
        if column in master.columns:
            source_columns[metric] = column

    percentile_rows = []
    seen_player_positions = set()

    for position in sorted({p for values in positions_played.values() for p in values}):
        # Only primary-position players form the reference population.
        baseline = master.loc[master["position"].eq(position)]

        for player_idx, played_positions in positions_played.items():
            if position not in played_positions:
                continue

            player = master.loc[player_idx]
            player_id = str(player["player_id"])
            key = (player_id, position)
            if key in seen_player_positions:
                raise ValueError(f"Duplicate player-position percentile row: {key}")
            seen_player_positions.add(key)

            is_primary = str(player["position"]) == position
            result = {"player_id": player_id, "position": position}

            for metric, source_column in source_columns.items():
                player_value = pd.to_numeric(
                    pd.Series([player[source_column]]), errors="coerce"
                ).iloc[0]
                percentile = pd.NA

                if pd.notna(player_value):
                    baseline_values = pd.to_numeric(
                        baseline[source_column], errors="coerce"
                    ).dropna()

                    if is_primary:
                        # The player is already part of this baseline cohort.
                        if player_idx in baseline_values.index:
                            ranked = baseline_values.rank(
                                method="average",
                                pct=True,
                                ascending=metric not in LOWER_IS_BETTER,
                            )
                            percentile_value = ranked.loc[player_idx]
                        else:
                            percentile_value = pd.NA
                    else:
                        # Add this secondary-position player to a temporary
                        # copy of the primary cohort for this one calculation.
                        comparison = pd.concat(
                            [baseline_values, pd.Series([player_value])],
                            ignore_index=True,
                        )
                        percentile_value = comparison.rank(
                            method="average",
                            pct=True,
                            ascending=metric not in LOWER_IS_BETTER,
                        ).iloc[-1]

                    if pd.notna(percentile_value):
                        percentile = max(
                            1, min(100, int(round(float(percentile_value) * 100)))
                        )

                result[f"{metric}_percentile"] = percentile

            percentile_rows.append(result)

    percentile_columns = [f"{metric}_percentile" for metric in source_columns]
    percentiles = pd.DataFrame(
        percentile_rows,
        columns=["player_id", "position", *percentile_columns],
    )
    if not percentiles.empty:
        for column in percentile_columns:
            percentiles[column] = percentiles[column].astype("Int64")

    return percentiles


# ============================================================
# CALCULATE QUANTILES BY POSITION GROUP
# ============================================================

def calculate_position_quantiles(master, metrics):

    quantile_rows = []
    quantile_data = {}

    for group_name, group in master.groupby("grouped_position"):

        quantile_data[group_name] = {}

        for metric in metrics:

            # Count/volume metrics use per-90 values.
            # Percentages and averages retain their original values.
            if metric in RATE_METRICS:
                column = metric
                normalization = "unchanged"
            else:
                column = f"{metric}_per90"
                normalization = "per_90"

            if column not in group.columns:
                continue

            values = group[column].dropna()

            if values.empty:
                continue

            metric_quantiles = {
                name: float(values.quantile(q))
                for name, q in QUANTILES.items()
            }

            quantile_data[group_name][metric] = {
                "source_column": column,
                "normalization": normalization,
                "n_players": int(len(values)),
                **metric_quantiles,
            }

            # Long-format output table.
            for quantile_name, value in metric_quantiles.items():

                quantile_rows.append({
                    "grouped_position": group_name,
                    "metric": metric,
                    "source_column": column,
                    "quantile": quantile_name,
                    "value": value,
                    "n_players": len(values),
                })

    quantiles_df = pd.DataFrame(quantile_rows)

    return quantiles_df, quantile_data


# ============================================================
# ADD ROLE-SPECIFIC QUANTILES TO YAML
# ============================================================

def update_yaml_with_quantiles(config, quantile_data):

    for group_name, group_data in config["position_groups"].items():

        group_metrics = quantile_data.get(group_name, {})

        role_profiles = {}

        for role_name in group_data["roles"]:

            role_metrics = config["roles"][role_name]["metrics"]

            selected_quantiles = {}

            for tier in ("high", "low", "support"):
                for metric in role_metrics.get(tier, []) or []:
                    if metric in group_metrics:
                        selected_quantiles[metric] = group_metrics[metric]

            role_profiles[role_name] = {
                "metrics": selected_quantiles
            }

        # Each group gets its own role profiles.
        # This matters because the same role can appear
        # in different position groups with different distributions.
        group_data["role_profiles"] = role_profiles

        # Also store all group-level metric quantiles.
        group_data["metric_quantiles"] = group_metrics

    config["quantile_metadata"] = {
        "quantiles": QUANTILES,
        "minimum_minutes": 90,
        "normalization": (
            "Count and volume metrics use per-90 values. "
            "Percentages and averages are unchanged."
        ),
        "population": (
            "All players in each grouped position. "
            "Statistics are not filtered by role."
        ),
        "percentile_scoring": {
            "scale": "1-100",
            "higher_is_better": "Higher values receive higher percentiles.",
            "lower_is_better": sorted(LOWER_IS_BETTER),
            "ranking_population": (
                "Primary-position players only. Each secondary-position player "
                "is ranked individually against that position's primary-position "
                "players; secondary players never affect any other percentile."
            ),
            "count_metrics": "Ranked using per-90 values.",
            "rate_metrics": "Ranked using original values.",
            "ties": "Players with tied values receive the same percentile."
        },
    }

    return config

def report_metric_coverage(config, master, available_metrics, percentiles):
    configured_metrics = set()

    for role_data in config["roles"].values():
        role_metrics = role_data.get("metrics", {})

        for tier in ("high", "low", "support"):
            configured_metrics.update(
                role_metrics.get(tier, []) or []
            )

    available_metrics = set(available_metrics)

    missing = sorted(configured_metrics - available_metrics)

    print("\nMETRIC COVERAGE")
    print(f"Configured unique metrics: {len(configured_metrics)}")
    print(f"Available metrics: {len(configured_metrics & available_metrics)}")
    print(f"Missing metrics: {len(missing)}")

    if missing:
        print("\nConfigured metrics not found in the processed statistics:")
        for metric in missing:
            print(f"  - {metric}")

    percentile_metrics = {
        col.removesuffix("_percentile")
        for col in percentiles.columns
        if col.endswith("_percentile")
    }

    missing_percentiles = sorted(
        configured_metrics - percentile_metrics
    )

    print(f"\nMissing percentile columns: {len(missing_percentiles)}")

    if missing_percentiles:
        for metric in missing_percentiles:
            print(f"  - {metric}")


# ============================================================
# MAIN
# ============================================================

def main():

    print("Loading YAML configuration...")
    config = load_config()

    print("Building position mapping...")
    position_mapping = build_position_mapping(config)

    print("Collecting role metrics...")
    role_metrics = collect_role_metrics(config)

    print(f"Metrics used across all roles: {len(role_metrics)}")

    print("Loading player positions...")
    players = load_players()

    print(f"Players with at least 90 minutes: {len(players)}")

    print("Mapping grouped positions...")
    players["grouped_position"] = (
        players["position"].map(position_mapping)
    )

    unknown_positions = players.loc[
        players["grouped_position"].isna(),
        "position"
    ].dropna().unique()

    if len(unknown_positions):
        raise ValueError(
            f"Unmapped player positions: {list(unknown_positions)}"
        )

    print("Merging statistics...")
    master = merge_all_statistics(players)

    print("Preparing metrics and calculating per-90 values...")
    master, available_metrics = prepare_metrics(
        master,
        role_metrics
    )

    print("Calculating player-by-position percentiles...")
    percentiles = calculate_player_percentiles(
        master,
        available_metrics
    )

    report_metric_coverage(
        config,
        master,
        available_metrics,
        percentiles,
    )

    print("Calculating position-group quantiles...")
    quantiles_df, quantile_data = calculate_position_quantiles(
        master,
        available_metrics
    )

    print("Updating YAML configuration...")
    updated_config = update_yaml_with_quantiles(
        config,
        quantile_data
    )

    MASTER_DIR.mkdir(parents=True, exist_ok=True)

    print("Saving master player table...")
    master.to_csv(
        MASTER_OUTPUT,
        index=False,
        encoding="utf-8-sig"
    )

    print("Saving player-position percentile table...")
    percentiles.to_csv(
        PERCENTILES_OUTPUT,
        index=False,
        encoding="utf-8-sig"
    )

    print("Saving quantile table...")
    quantiles_df.to_csv(
        QUANTILES_OUTPUT,
        index=False,
        encoding="utf-8-sig"
    )

    print("Saving updated YAML...")
    with UPDATED_CONFIG_OUTPUT.open("w", encoding="utf-8") as file:
        yaml.safe_dump(
            updated_config,
            file,
            allow_unicode=True,
            sort_keys=False,
            width=120
        )

    print("\nFinished successfully.")
    print(f"Master table: {MASTER_OUTPUT}")
    print(f"Player-position percentiles: {PERCENTILES_OUTPUT}")
    print(f"Quantiles: {QUANTILES_OUTPUT}")
    print(f"Updated YAML: {UPDATED_CONFIG_OUTPUT}")

    print("\nPlayers by grouped position:")
    print(
        master["grouped_position"]
        .value_counts()
        .to_string()
    )


if __name__ == "__main__":
    main()
