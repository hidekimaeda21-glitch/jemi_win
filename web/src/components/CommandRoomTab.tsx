import { useMemo, useState } from 'react'
import { Ban, Lock, RotateCcw, Sliders } from 'lucide-react'
import type {
  HorseConstraintMap,
  OptimizedPlanResult,
  StrategyKey,
  Win5PredictionData,
} from '../types/win5'
import { formatManYen, formatOdds, formatOverlay, formatPct, formatYen } from '../lib/format'
import { generateAllPlansClient } from '../lib/win5Optimizer'

interface CommandRoomTabProps {
  prediction: Win5PredictionData
  budgetYen: number
  onBudgetChange: (yen: number) => void
  selectedStrategy: StrategyKey
  onSelectStrategy: (s: StrategyKey) => void
  lockedHorses: HorseConstraintMap
  excludedHorses: HorseConstraintMap
  excludeWarning?: string | null
  onToggleLock: (legNo: number, horseNo: number) => void
  onToggleExclude: (legNo: number, horseNo: number) => void
  onClearConstraints: () => void
  onInspectLeg: (legNo: number) => void
}

const BUDGET_PRESETS = [
  { label: '1,600円', yen: 1600 },
  { label: '3,200円 (標準)', yen: 3200 },
  { label: '4,800円', yen: 4800 },
  { label: '10,000円', yen: 10000 },
]

export function CommandRoomTab({
  prediction,
  budgetYen,
  onBudgetChange,
  selectedStrategy,
  onSelectStrategy,
  lockedHorses,
  excludedHorses,
  excludeWarning,
  onToggleLock,
  onToggleExclude,
  onClearConstraints,
  onInspectLeg,
}: CommandRoomTabProps) {
  const [expandedLegs, setExpandedLegs] = useState<Record<number, boolean>>({})

  const allPlans: Record<StrategyKey, OptimizedPlanResult> = useMemo(
    () =>
      generateAllPlansClient(
        prediction.legs,
        budgetYen,
        prediction.expected_total_tickets,
        prediction.carry_over_in_yen,
        lockedHorses,
        excludedHorses,
      ),
    [prediction, budgetYen, lockedHorses, excludedHorses],
  )

  const activePlan = allPlans[selectedStrategy]

  const totalLocked = Object.values(lockedHorses).reduce((acc, arr) => acc + arr.length, 0)
  const totalExcluded = Object.values(excludedHorses).reduce((acc, arr) => acc + arr.length, 0)
  const hasConstraints = totalLocked > 0 || totalExcluded > 0

  const toggleExpand = (legNo: number) => {
    setExpandedLegs((prev) => ({ ...prev, [legNo]: !prev[legNo] }))
  }

  return (
    <div>
      {/* Top Command Controls */}
      <section className="panel" aria-label="戦略・予算コントロール">
        <div className="command-controls">
          <div className="strategy-grid">
            {(['balance', 'solid', 'high_payout'] as StrategyKey[]).map((key) => {
              const pl = allPlans[key]
              const isAct = selectedStrategy === key
              return (
                <button
                  key={key}
                  id={`strategy-btn-${key}`}
                  type="button"
                  className={`strategy-card ${isAct ? 'active' : ''}`}
                  onClick={() => onSelectStrategy(key)}
                >
                  <div className="strategy-card-top">
                    <span className="strategy-name">
                      {key === 'balance' ? '① ' : key === 'solid' ? '② ' : '③ '}
                      {pl.name_jp}
                    </span>
                    <span className="strategy-shape">{pl.shape_str}</span>
                  </div>
                  <div className="strategy-desc">{pl.description}</div>
                  <div className="strategy-mini-stats mono">
                    <span>{pl.num_tickets}点</span>
                    <span>的中 {formatPct(pl.hit_prob, 2)}</span>
                    <span>EV {pl.ev_ratio.toFixed(2)}</span>
                  </div>
                </button>
              )
            })}
          </div>

          <div className="budget-box">
            <div className="budget-top">
              <span className="budget-label">
                <Sliders size={13} style={{ verticalAlign: '-2px', marginRight: 5 }} />
                予算上限（ブラウザ上で即時DP再計算）
              </span>
              <span className="budget-value" id="budget-display">
                {formatYen(budgetYen)}
              </span>
            </div>

            <input
              id="budget-slider"
              type="range"
              className="budget-slider"
              min={1000}
              max={20000}
              step={100}
              value={budgetYen}
              onChange={(e) => onBudgetChange(Number(e.target.value))}
              aria-label="WIN5予算上限スライダー"
            />

            <div className="preset-row">
              {BUDGET_PRESETS.map((p) => (
                <button
                  key={p.yen}
                  id={`preset-budget-${p.yen}`}
                  type="button"
                  className={`preset-btn ${budgetYen === p.yen ? 'active' : ''}`}
                  onClick={() => onBudgetChange(p.yen)}
                >
                  {p.label}
                </button>
              ))}
            </div>
          </div>
        </div>

        {/* Live Formation KPI Strip */}
        <div className="kpi-strip">
          <div className="kpi-tile highlight">
            <div className="kpi-label">最適フォーメーション</div>
            <div className="kpi-val" id="active-formation-shape">
              {activePlan.shape_str}
            </div>
            <div className="kpi-sub">
              {activePlan.name_jp}（{activePlan.num_tickets}点）
            </div>
          </div>

          <div className="kpi-tile">
            <div className="kpi-label">合計投資額 / 残予算</div>
            <div className="kpi-val" id="active-cost-yen">
              {formatYen(activePlan.cost_yen)}
            </div>
            <div className="kpi-sub">
              予算比 {Math.round((activePlan.cost_yen / Math.max(100, budgetYen)) * 100)}%（残{' '}
              {formatYen(Math.max(0, budgetYen - activePlan.cost_yen))}）
            </div>
          </div>

          <div className="kpi-tile">
            <div className="kpi-label">推定 5/5 的中確率</div>
            <div className="kpi-val" id="active-hit-prob">
              {formatPct(activePlan.hit_prob, 2)}
            </div>
            <div className="kpi-sub">校正済AI勝率5レース積</div>
          </div>

          <div className="kpi-tile">
            <div className="kpi-label">推定WIN5払戻レンジ</div>
            <div className="kpi-val" style={{ fontSize: '1.02rem' }}>
              {formatManYen(activePlan.min_est_payout_yen)} 〜{' '}
              {formatManYen(activePlan.max_est_payout_yen)}
            </div>
            <div className="kpi-sub">
              中央値 {formatManYen(activePlan.median_est_payout_yen)}（払戻率70%基準）
            </div>
          </div>

          <div className="kpi-tile">
            <div className="kpi-label">期待値倍率 (EV) / 実績</div>
            <div className="kpi-val">
              {activePlan.ev_ratio.toFixed(3)}
              <span style={{ fontSize: '0.75rem', fontWeight: 500, marginLeft: 4 }}>
                (OV {activePlan.avg_overlay_prod.toFixed(2)}×)
              </span>
            </div>
            <div className="kpi-sub">
              {prediction.official_result
                ? `確定 ${prediction.official_result.hit_combination} (${formatManYen(prediction.official_result.payout_yen)})`
                : `発売想定 ${(prediction.expected_total_tickets / 10000).toFixed(0)}万票`}
            </div>
          </div>
        </div>

        {/* Last-horse exclusion guard warning */}
        {excludeWarning && (
          <div className="constraint-bar warn" role="alert">
            <span>{excludeWarning}</span>
          </div>
        )}

        {/* Active Lock / Exclude Constraint Banner */}
        {(hasConstraints || activePlan.budget_exceeded_by_locks) && (
          <div className={`constraint-bar ${activePlan.budget_exceeded_by_locks ? 'warn' : ''}`}>
            <span>
              {activePlan.budget_exceeded_by_locks
                ? `注意：強制採用（ロック）馬の組み合わせ最小点数が予算 ${formatYen(budgetYen)} を超過しているため、ロック馬を優先保持しています。`
                : `カスタム制約適用中：強制採用（ロック）${totalLocked}頭 / 強制除外（消し）${totalExcluded}頭 — 残り予算でDP自動再計算済`}
            </span>
            <button
              id="btn-clear-constraints"
              type="button"
              className="btn-outline"
              onClick={onClearConstraints}
            >
              <RotateCcw size={13} />
              ロック／消しを全解除
            </button>
          </div>
        )}
      </section>

      {/* 5-Leg Overview Grid (WIN1 - WIN5) */}
      <section className="legs-grid" aria-label="WIN1からWIN5対象レース一覧">
        {prediction.legs.map((leg, idx) => {
          const planLeg = activePlan.legs[idx]
          const selectedSet = new Set(planLeg.horse_nos)
          const lockedSet = new Set(lockedHorses[leg.leg_no] ?? [])
          const excludedSet = new Set(excludedHorses[leg.leg_no] ?? [])
          const isExpanded = Boolean(expandedLegs[leg.leg_no])

          // Show all selected/locked/top-5 contenders by default; expand to full field on click
          const visibleRunners = isExpanded
            ? leg.runners
            : leg.runners.filter(
                (r, rIdx) =>
                  rIdx < 5 || selectedSet.has(r.horse_no) || lockedSet.has(r.horse_no) || excludedSet.has(r.horse_no),
              )

          return (
            <article key={leg.race_id} className="leg-card" data-leg={leg.leg_no}>
              <div className="leg-head">
                <div className="leg-head-top">
                  <span className="win-tag">WIN{leg.leg_no}</span>
                  <span className={`chaos-badge ${leg.chaos.rank}`}>
                    {leg.chaos.label_jp}・H {leg.chaos.normalized_entropy.toFixed(2)}
                  </span>
                </div>
                <h2 className="leg-race-name" title={leg.race_name}>
                  {leg.venue_name} {leg.race_name}
                </h2>
                <div className="leg-race-meta">
                  {leg.post_time ? `${leg.post_time}発走 / ` : ''}
                  {leg.surface}
                  {leg.distance}m / {leg.field_size}頭 / {leg.grade || '特別'}
                  {leg.is_handicap ? '・ハンデ' : ''}
                  {leg.ver21_filter && leg.ver21_filter.race_chaos_deduction > 0
                    ? ` / 混戦減算 -${leg.ver21_filter.race_chaos_deduction.toFixed(1)}pt`
                    : ''}
                </div>
                <div className="leg-pick-bar">
                  <span className="leg-pick-count mono">
                    採用 {planLeg.pick_count}頭（推奨 {leg.chaos.recommended_min_picks}〜
                    {leg.chaos.recommended_max_picks}頭）
                  </span>
                  <button
                    type="button"
                    style={{
                      border: 'none',
                      background: 'none',
                      color: 'var(--brand-emerald)',
                      fontSize: '0.73rem',
                      fontWeight: 600,
                      cursor: 'pointer',
                      padding: 0,
                    }}
                    onClick={() => onInspectLeg(leg.leg_no)}
                  >
                    詳細分析 →
                  </button>
                </div>
              </div>

              <div className="runner-list">
                {visibleRunners.map((r) => {
                  const isSel = selectedSet.has(r.horse_no)
                  const isLocked = lockedSet.has(r.horse_no)
                  const isExcluded = excludedSet.has(r.horse_no)
                  const topPos = r.shap_positives[0]

                  return (
                    <div
                      key={r.horse_no}
                      className={`runner-item ${
                        isLocked ? 'locked' : isExcluded ? 'excluded' : isSel ? 'selected' : ''
                      }`}
                    >
                      <div className="runner-top">
                        <span className={`waku-chip waku-${Math.min(8, Math.max(1, r.bracket))}`}>
                          {r.horse_no}
                        </span>
                        <div className="runner-name-wrap">
                          <div className="runner-name">
                            <span style={{ overflow: 'hidden', textOverflow: 'ellipsis' }}>
                              {r.horse_name}
                            </span>
                            {r.finish_pos === 1 && <span className="winner-dot">1着</span>}
                          </div>
                          <div className="runner-jockey">
                            {r.jockey_name}・{r.running_style}・{r.popularity}人気
                          </div>
                        </div>
                      </div>

                      <div className="runner-metrics">
                        <span className="mono" style={{ fontWeight: 700, color: 'var(--brand-emerald)' }}>
                          AI {formatPct(r.win_prob, 1)}
                        </span>
                        {r.ver21 && (
                          <span className="mono" style={{ fontWeight: 700, color: 'var(--ink-primary)' }}>
                            {r.ver21.final_score.toFixed(1)}点
                          </span>
                        )}
                        <span className="mono" style={{ color: 'var(--ink-secondary)' }}>
                          {formatOdds(r.win_odds)}倍
                        </span>
                        <span className={`ov-badge ${r.overlay >= 1.03 ? 'hot' : ''}`}>
                          OV {formatOverlay(r.overlay)}
                        </span>
                      </div>

                      <div className="prob-bar-track">
                        <div
                          className="prob-bar-fill"
                          style={{ width: `${Math.min(100, r.win_prob * 220)}%` }}
                        />
                      </div>

                      {topPos && (
                        <div className="runner-reason" title={`勝ち切り根拠: ${topPos.label}`}>
                          根拠：{topPos.label}
                        </div>
                      )}

                      <div className="runner-actions">
                        <button
                          id={`lock-leg${leg.leg_no}-h${r.horse_no}`}
                          type="button"
                          className={`mini-action-btn ${isLocked ? 'active-lock' : ''}`}
                          onClick={() => onToggleLock(leg.leg_no, r.horse_no)}
                          title="強制採用（ロック）"
                        >
                          <Lock size={11} />
                          {isLocked ? 'ロック中' : 'ロック'}
                        </button>
                        <button
                          id={`exclude-leg${leg.leg_no}-h${r.horse_no}`}
                          type="button"
                          className={`mini-action-btn ${isExcluded ? 'active-exclude' : ''}`}
                          onClick={() => onToggleExclude(leg.leg_no, r.horse_no)}
                          title="強制除外（消し）"
                        >
                          <Ban size={11} />
                          {isExcluded ? '消し中' : '消し'}
                        </button>
                      </div>
                    </div>
                  )
                })}
              </div>

              {leg.scratched_runners && leg.scratched_runners.length > 0 && (
                <div
                  style={{
                    marginTop: 6,
                    paddingTop: 6,
                    borderTop: '1px dashed var(--border-subtle)',
                    display: 'flex',
                    flexDirection: 'column',
                    gap: 4,
                  }}
                >
                  {leg.scratched_runners.map((sr) => (
                    <div
                      key={`sc-${sr.horse_no}-${sr.horse_id}`}
                      style={{
                        display: 'flex',
                        alignItems: 'center',
                        gap: 6,
                        opacity: 0.55,
                        fontSize: '0.75rem',
                        color: 'var(--ink-muted)',
                      }}
                    >
                      <span className={`waku-chip waku-${Math.min(8, Math.max(1, sr.bracket ?? 1))}`}>
                        {sr.horse_no}
                      </span>
                      <span style={{ textDecoration: 'line-through', flex: 1, overflow: 'hidden', textOverflow: 'ellipsis', whiteSpace: 'nowrap' }}>
                        {sr.horse_name}
                      </span>
                      <span
                        style={{
                          padding: '1px 6px',
                          borderRadius: 4,
                          background: 'hsl(0, 0%, 88%)',
                          color: 'hsl(0, 0%, 30%)',
                          fontSize: '0.68rem',
                          fontWeight: 700,
                        }}
                      >
                        {sr.finish_status}
                      </span>
                    </div>
                  ))}
                </div>
              )}

              {leg.runners.length > 5 && (
                <button
                  type="button"
                  className="leg-footer-btn"
                  onClick={() => toggleExpand(leg.leg_no)}
                >
                  {isExpanded ? '上位候補のみ表示 ▲' : `全${leg.runners.length}頭を表示 ▼`}
                </button>
              )}
            </article>
          )
        })}
      </section>
    </div>
  )
}
