export type StrategyKey = 'balance' | 'solid' | 'high_payout'
export type ChaosRank = 'solid' | 'standard' | 'chaotic'
export type TabKey = 'command' | 'detail' | 'backtest' | 'live'

export interface ShapFactor {
  feature: string
  label: string
  shap: number
}

export interface Ver21RunnerScore {
  ability: number
  win_repro: number
  course_physics: number
  pace_scenario: number
  raw_score: number
  chaos_deduction: number
  final_score: number
}

export interface Ver21LegFilter {
  top1_top2_gap: number
  top1_top4_spread: number
  race_chaos_deduction: number
  chaos_reasons: string[]
  ver21_chaos_rank: string
  ver21_chaos_label_jp: string
}

export interface ScratchedRunnerData {
  horse_no: number
  bracket: number | null
  horse_id: string
  horse_name: string
  jockey_name: string
  finish_status: string
}

export interface RunnerData {
  horse_no: number
  bracket: number
  horse_id: string
  horse_name: string
  jockey_name: string
  age: number | null
  sex: string
  burden_weight: number | null
  horse_weight: number | null
  horse_weight_diff: number
  win_odds: number
  popularity: number
  win_prob: number
  lgbm_win_prob?: number
  ver21_win_prob?: number
  market_prob: number
  overlay: number
  ver21?: Ver21RunnerScore
  win_conversion_index: number
  horse_win_rate: number
  horse_place_rate: number
  horse_recent5_win_rate: number
  jockey_win_rate: number
  jockey_win_conversion: number
  running_style: '逃げ' | '先行' | '差し' | '追込'
  early_pos_pct: number
  closing_gain: number
  pace_front_advantage: number
  pace_closer_advantage: number
  finish_pos: number | null
  is_scratched?: boolean
  shap_positives: ShapFactor[]
  shap_negatives: ShapFactor[]
}

export interface ChaosData {
  rank: ChaosRank
  label_jp: '鉄板' | '標準' | '波乱'
  shannon_entropy: number
  normalized_entropy: number
  effective_contenders: number
  top1_prob: number
  top2_prob_sum: number
  recommended_min_picks: number
  recommended_max_picks: number
}

export interface Win5LegData {
  leg_no: number
  race_id: string
  venue_name: string
  race_name: string
  post_time?: string | null
  odds_status?: string
  odds_official_datetime?: string | null
  grade: string
  surface: string
  distance: number
  is_handicap: boolean
  is_soft_going: boolean
  field_size: number
  front_runner_count: number
  pace_label: string
  ver21_filter?: Ver21LegFilter
  chaos: ChaosData
  runners: RunnerData[]
  scratched_runners?: ScratchedRunnerData[]
}

export interface OfficialResult {
  hit_combination: string
  payout_yen: number
  hit_tickets: number
  total_tickets: number
}

export interface Win5PredictionData {
  event_id: string
  event_date: string
  event_status?: string
  draw_confirmed?: boolean
  first_leg_post_time?: string | null
  odds_status?: string
  odds_updated_at_jst?: string | null
  prediction_locked?: boolean
  scoring_system?: string
  phase: string
  generated_at_utc: string
  generated_at_jst: string
  budget_yen: number
  expected_total_tickets: number
  carry_over_in_yen: number
  official_result: OfficialResult | null
  next_scheduled_win5?: {
    event_id: string
    event_date: string
    legs: Array<{
      leg_no: number
      venue_name: string
      race_no: number | null
      post_time: string | null
      raw_summary: string
    }>
  }
  legs: Win5LegData[]
}

export interface OptimizedLegPick {
  leg_no: number
  pick_count: number
  horse_nos: number[]
  picks: RunnerData[]
  locked_nos: number[]
}

export interface OptimizedPlanResult {
  strategy: StrategyKey
  name_jp: string
  description: string
  budget_yen: number
  shape: [number, number, number, number, number]
  shape_str: string
  num_tickets: number
  cost_yen: number
  hit_prob: number
  expected_return_yen: number
  ev_ratio: number
  min_est_payout_yen: number
  median_est_payout_yen: number
  max_est_payout_yen: number
  avg_overlay_prod: number
  budget_exceeded_by_locks: boolean
  legs: OptimizedLegPick[]
}

export interface CalibrationBin {
  bin_low: number
  bin_high: number
  count: number
  mean_pred: number
  mean_actual: number
  gap: number
}

export interface WinMetrics {
  num_races: number
  num_runners: number
  win_logloss: number
  race_winner_nll: number
  brier_score: number
  win_auc: number
  win_ece: number
  top1_hit_rate: number
  top2_hit_rate: number
  top3_hit_rate: number
  prob_sum_max_err: number
  calibration_bins: CalibrationBin[]
}

export interface StrategySummary {
  num_events: number
  win5_hits: number
  win5_hit_rate: number
  near_miss_4of5: number
  near_miss_4of5_rate: number
  pass_3of5_plus: number
  pass_3of5_plus_rate: number
  avg_legs_hit: number
  avg_tickets: number
  total_cost_yen: number
  total_payout_yen: number
  net_profit_yen: number
  roi: number
  roi_pct: number
  max_losing_streak: number
  avg_predicted_hit_prob: number
  expected_hits_sum: number
  avg_simulated_ev: number
}

export interface BacktestEventAudit {
  event_id: string
  event_date: string
  carry_over_in_yen: number
  actual_payout_yen: number
  hit_tickets: number
  hit_combination: string | null
  legs: Array<{
    leg_no: number
    race_name: string
    venue_name: string
    winner_horse_nos: number[]
  }>
  strategies: Record<
    string,
    {
      shape: string
      num_tickets: number
      cost_yen: number
      predicted_hit_prob: number
      legs_hit: number
      is_win5_hit: number
      realized_payout_yen: number
    }
  >
}

export interface BacktestReportData {
  run_id: string
  generated_at_utc: string
  config: {
    budget_yen: number
    min_train_events: number
    retrain_every_events: number
    retrain_folds: number
    calibration_method: string
    use_ver21_blend?: boolean
    ver21_weight?: number
    ver21_softmax_temperature?: number
    model_version: string
  }
  dataset: {
    total_events_in_db: number
    evaluated_oos_events: number
    oos_start_date: string
    oos_end_date: string
    evaluated_oos_races: number
    evaluated_oos_runners: number
  }
  model_metrics: {
    ai_calibrated: WinMetrics
    market_baseline: WinMetrics
    ver21_comparison?: {
      lgbm_only: WinMetrics
      ver21_blended: WinMetrics
      ver21_weight: number
      softmax_temperature: number
    }
    payout_simulator_audit: {
      n_events: number
      log10_corr: number
      log10_mae: number
      median_est_to_actual_ratio: number
    }
    calibrator_params: {
      ability_weight: number | null
      market_weight: number | null
      temperature: number | null
    }
    top_features: Array<{
      feature: string
      label: string
      gain: number
      share: number
    }>
  }
  strategy_summary: Record<string, StrategySummary>
  tilted_vs_uniform: Record<
    string,
    {
      delta_win5_hits: number
      delta_near_miss_4of5: number
      delta_pass_3of5_plus: number
      delta_roi_pct: number
      predicted_hit_prob_lift_pct: number
      cost_diff_yen: number
    }
  >
  events: BacktestEventAudit[]
}

export interface LiveRecord {
  record_id: string
  event_id: string
  event_date: string
  strategy: string
  formation_shape: string
  num_tickets: number
  cost_yen: number
  legs_hit: number | null
  is_win5_hit: number | null
  payout_yen: number
  dry_run: number
  notes: string | null
  net_yen?: number
  cum_cost_yen?: number
  cum_payout_yen?: number
  cum_net_yen?: number
  cum_roi_pct?: number
}

export interface LiveSummary {
  since_date: string | null
  total_records: number
  settled_events: number
  total_cost_yen: number
  total_payout_yen: number
  net_profit_yen: number
  roi_pct: number
  win5_hits: number
  win5_hit_rate: number
  near_miss_4of5: number
  near_miss_4of5_rate: number
  pass_3of5_plus: number
  pass_3of5_plus_rate: number
  max_losing_streak: number
}

export interface LivePerformanceData {
  generated_at_utc: string
  active_since_date: string | null
  available_dates: string[]
  summary_all: LiveSummary
  summary_active: LiveSummary
  records: LiveRecord[]
}

export type HorseConstraintMap = Record<number, number[]>
