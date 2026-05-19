package com.cs2predictor.config;

import java.util.List;

/**
 * Single source of truth for the column names defined in the Parquet snapshot
 * schema.
 *
 * <p>The assembler, schema validator, evaluation slicer, and reference-prediction
 * writer all read from this class so they cannot drift out of sync. If the
 * preprocessing pipeline ever renames a column, this is the only place that
 * needs to change.
 */
public final class FeatureColumns {

    private FeatureColumns() {
        // constants holder
    }

    // ---- Meta columns ----
    public static final String MATCH_ID = "match_id";
    public static final String ROUND_NUMBER = "round_number";
    public static final String TICK = "tick";

    // ---- Feature columns (10 in total) ----
    public static final String CT_ALIVE = "ct_alive";
    public static final String T_ALIVE = "t_alive";
    public static final String CT_TOTAL_HP = "ct_total_hp";
    public static final String T_TOTAL_HP = "t_total_hp";
    public static final String T_ALIVE_KILLS_PREV3_SUM = "t_alive_kills_prev3_sum";
    public static final String T_ALIVE_DAMAGE_PREV3_SUM = "t_alive_damage_prev3_sum";
    public static final String CT_ALIVE_KILLS_PREV3_SUM = "ct_alive_kills_prev3_sum";
    public static final String CT_ALIVE_DAMAGE_PREV3_SUM = "ct_alive_damage_prev3_sum";
    public static final String BOMB_PLANTED = "bomb_planted";
    public static final String REMAINING_TIME = "remaining_time";

    // ---- Label ----
    public static final String LABEL = "ct_won";

    /** All feature columns, in a stable order (used by the VectorAssembler). */
    public static final List<String> ALL_FEATURES = List.of(
            CT_ALIVE,
            T_ALIVE,
            CT_TOTAL_HP,
            T_TOTAL_HP,
            T_ALIVE_KILLS_PREV3_SUM,
            T_ALIVE_DAMAGE_PREV3_SUM,
            CT_ALIVE_KILLS_PREV3_SUM,
            CT_ALIVE_DAMAGE_PREV3_SUM,
            BOMB_PLANTED,
            REMAINING_TIME
    );

    /** All metadata columns (not used as features). */
    public static final List<String> META_COLUMNS = List.of(
            MATCH_ID,
            ROUND_NUMBER,
            TICK
    );
}
