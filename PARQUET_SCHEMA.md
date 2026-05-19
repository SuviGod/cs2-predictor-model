# CS2 Predictor: Parquet Snapshot Schema Documentation

This document describes the schema of the Parquet snapshot file produced by the preprocessing pipeline and consumed by the Spark application (`cs2-predictor`). Each row represents a single game-state sample (snapshot) taken at a specific tick within a Counter-Strike 2 match.

## Data Structure Overview

The pipeline produces a flat Parquet file where each row corresponds to one `(match_id, round_number, tick)` triple. Snapshots are sampled at a fixed interval (default: every ~2 seconds of live action) between the round's `freeze_end` (combat start) and `end` (round resolution) ticks. Freeze-time, warmup, and incomplete rounds are excluded.

### 1. Meta-Information
Used for data partitioning, train/test splitting, and ordering events.

| Column | Type | Description |
| :--- | :--- | :--- |
| `match_id` | STRING | Unique identifier for the match. Derived from the demo filename stem. Used to split training/test sets to avoid data leakage. |
| `round_number` | INT32 | The original round number from the demo. Preserved as-is so kill/damage joins remain straightforward; gaps may exist if warmup/restart rounds were filtered. |
| `tick` | INT64 | The specific game tick at which the snapshot was captured. Used to order events within a round and identify the final state of a round. |

### 2. Instantaneous Round State
Current status of players on both sides at the snapshot tick.

| Column | Type | Description |
| :--- | :--- | :--- |
| `ct_alive` | INT32 | Number of Counter-Terrorist players currently alive (0–5). |
| `t_alive` | INT32 | Number of Terrorist players currently alive (0–5). |
| `ct_total_hp` | INT32 | Sum of HP for all living CT players. Max 500 (5 × 100). |
| `t_total_hp` | INT32 | Sum of HP for all living T players. Max 500 (5 × 100). |

### 3. Previous Round Performance ("Prev3" Features)
Summed performance stats for currently alive players across the three preceding rounds (N-1, N-2, N-3). "Alive T/CT players" refers to players on that side who are alive at the current snapshot tick in round N.

**Semantics:** *Player-centric.* The sums include the player's kills and damage from prior rounds regardless of which side they played on at the time. This treats prev3 as a "recent form" signal for the players currently alive, and preserves more signal across the halftime side swap. A player who was on T-side in round 11 and is alive on CT-side in round 13 will contribute their round-11 kills to `ct_alive_kills_prev3_sum` at round 13.

**Edge cases:**
- If fewer than three previous rounds exist (rounds 1–3), only the available rounds are summed. Round 1 always has prev3 values of 0.
- Teamkills are excluded from kills by default (`TEAMKILL_AS_NEGATIVE = False`).
- Suicides, environmental deaths, and team damage are always excluded.
- Damage uses `dmg_health_real` (overkill-capped, so a 30-HP target taking a 100-damage shot contributes 30, not 100).

| Column | Type | Description |
| :--- | :--- | :--- |
| `t_alive_kills_prev3_sum` | INT32 | Sum of kills by currently alive T players across the last 3 rounds. |
| `t_alive_damage_prev3_sum` | INT32 | Sum of capped damage dealt by currently alive T players across the last 3 rounds. |
| `ct_alive_kills_prev3_sum` | INT32 | Sum of kills by currently alive CT players across the last 3 rounds. |
| `ct_alive_damage_prev3_sum` | INT32 | Sum of capped damage dealt by currently alive CT players across the last 3 rounds. |

### 4. Bomb State

| Column | Type | Description |
| :--- | :--- | :--- |
| `bomb_planted` | INT32 | `1` if the bomb has been planted at or before the snapshot tick in the current round, `0` otherwise. Once set to 1, stays at 1 for the remainder of the round (a defuse does not reset this flag — only the round-end does). |

### 5. Round Timing

| Column | Type | Description |
| :--- | :--- | :--- |
| `remaining_time` | FLOAT32 | Seconds remaining until the round resolves by timer. **Pre-plant:** time until the 1:55 (115s) round timer expires, measured from `freeze_end`. **Post-plant:** time until bomb detonation (40s fuse), measured from `bomb_plant` tick. Clipped to a minimum of 0.0 to avoid small negative values from snapshots landing just past the deadline. This is a pure-timer feature; it does not account for active defusal. |

### 6. Label (Target Variable)

| Column | Type | Description |
| :--- | :--- | :--- |
| `ct_won` | INT32 | The ground truth label. `1` if the Counter-Terrorists eventually won the round, `0` otherwise. Constant across all snapshots within the same `(match_id, round_number)`. |

## Generation Parameters

The pipeline is configured via the following constants (defaults shown):

| Parameter | Default | Description |
| :--- | :--- | :--- |
| `SERVER_TICKRATE` | 64 | Server tick rate; set to 128 for professional/league demos. |
| `TARGET_SECONDS_BETWEEN_SNAPSHOTS` | 2.0 | Approximate interval between snapshots within a round. Actual interval depends on awpy's tick sampling granularity. |
| `TEAMKILL_AS_NEGATIVE` | False | If True, teamkills count as -1 toward `kills`. If False, teamkills are dropped. |
| `ROUND_DURATION_SECONDS` | 115.0 | Full round duration (1:55) from `freeze_end` to round-end. Used for pre-plant `remaining_time`. |
| `BOMB_TIMER_SECONDS` | 40.0 | Bomb fuse duration after planting. Used for post-plant `remaining_time`. |

## Important Guarantees

1. **No nulls.** All columns are populated for every row. The pipeline raises `ValueError` if any nulls are detected before writing.
2. **Snapshot frequency.** Snapshots are taken at consistent intervals (approximately every 2 seconds) within each round's live phase (`freeze_end ≤ tick ≤ end`).
3. **Label consistency.** The `ct_won` value is identical for all snapshots within the same `(match_id, round_number)`. Enforced by the finalization step.
4. **Alive count bounds.** `ct_alive` and `t_alive` are each in `[0, 5]`. Enforced by the finalization step.
5. **Round filtering.** Warmup rounds, restarts, and rounds without a valid winner are excluded. `round_number` reflects the original demo round numbering, so gaps in the sequence are expected.
6. **Data types.** Numeric features use INT32 / INT64 / FLOAT32 explicitly to avoid precision drift during Spark ingestion. `match_id` is stored as STRING.

## Column Summary

| # | Column | Type | Category |
| :--- | :--- | :--- | :--- |
| 1 | `match_id` | STRING | Meta |
| 2 | `round_number` | INT32 | Meta |
| 3 | `tick` | INT64 | Meta |
| 4 | `ct_alive` | INT32 | Instantaneous state |
| 5 | `t_alive` | INT32 | Instantaneous state |
| 6 | `ct_total_hp` | INT32 | Instantaneous state |
| 7 | `t_total_hp` | INT32 | Instantaneous state |
| 8 | `t_alive_kills_prev3_sum` | INT32 | Prev3 features |
| 9 | `t_alive_damage_prev3_sum` | INT32 | Prev3 features |
| 10 | `ct_alive_kills_prev3_sum` | INT32 | Prev3 features |
| 11 | `ct_alive_damage_prev3_sum` | INT32 | Prev3 features |
| 12 | `bomb_planted` | INT32 | Bomb state |
| 13 | `remaining_time` | FLOAT32 | Round timing |
| 14 | `ct_won` | INT32 | Label |