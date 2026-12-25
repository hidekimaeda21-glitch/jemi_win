import { useMemo, useState } from 'react'
import type { BacktestReportData } from '../types/win5'
import { formatManYen, formatPct, formatYen, STRATEGY_LABELS } from '../lib/format'

interface BacktestAuditTabProps {
  report: BacktestReportData
}

type HistoryFilter = 'all' | 'hit5' | 'near4' | 'carryover'

export function BacktestAuditTab({ report }: BacktestAuditTabProps) {
  const [filter, setFilter] = useState<HistoryFilter>('all')
  const ai = report.model_metrics.ai_calibrated
  const mkt = report.model_metrics.market_baseline
  const sim = report.model_metrics.payout_simulator_audit

  const filteredEvents = useMemo(() => {
    const rev = [...report.events].reverse()
    if (filter === 'hit5') {
      return rev.filter(
        (ev) =>
          ev.strategies.balance?.is_win5_hit === 1 ||
          ev.strategies.solid?.is_win5_hit === 1 ||
          ev.strategies.high_payout?.is_win5_hit === 1 ||
          ev.strategies.uniform?.is_win5_hit === 1,
      )
    }
    if (filter === 'near4') {
      return rev.filter(
        (ev) =>
          ev.strategies.balance?.legs_hit === 4 ||
          ev.strategies.solid?.legs_hit === 4 ||
          ev.strategies.high_payout?.legs_hit === 4,
      )
    }
    if (filter === 'carryover') {
      return rev.filter((ev) => ev.carry_over_in_yen > 0)
    }
    return rev
  }, [report.events, filter])

  const budgetTickets = Math.floor(report.config.budget_yen / 100)
  const v21Comp = report.model_metrics.ver21_comparison

  // Calibration curve SVG coordinates (dynamic ceiling to prevent clipping high-confidence bins)
  const maxBin = Math.max(
    0.5,
    ...ai.calibration_bins.map((b) => Math.max(b.mean_pred, b.mean_actual)),
  )
  const maxCal = Math.min(1.0, Math.ceil(Math.max(0.7, maxBin + 0.05) * 10) / 10)
  const calTicks: number[] = []
  for (let t = 0; t <= maxCal + 1e-9; t += maxCal > 0.8 ? 0.2 : 0.1) {
    calTicks.push(Number(t.toFixed(1)))
  }
  const padL = 44
  const padB = 34
  const padT = 16
  const padR = 16
  const svgW = 460
  const svgH = 260
  const plotW = svgW - padL - padR
  const plotH = svgH - padT - padB
  const toX = (v: number) => padL + (Math.min(maxCal, v) / maxCal) * plotW
  const toY = (v: number) => padT + plotH - (Math.min(maxCal, v) / maxCal) * plotH

  const calPoints = ai.calibration_bins
    .map((b) => `${toX(b.mean_pred).toFixed(1)},${toY(b.mean_actual).toFixed(1)}`)
    .join(' ')

  return (
    <div>
      {/* Audit Header KPIs */}
      <section className="panel">
        <div className="section-header">
          <div>
            <h2 className="section-title">
              WIN5 ウォークフォワード検証 & 1着確率校正監査（未来データ漏洩ゼロ）
            </h2>
            <p className="section-sub">
              検証期間：{report.dataset.oos_start_date} 〜 {report.dataset.oos_end_date}（評価対象{' '}
              <strong>
                {report.dataset.evaluated_oos_events}開催日 / {report.dataset.evaluated_oos_races}
                レース / {report.dataset.evaluated_oos_runners.toLocaleString('ja-JP')}頭
              </strong>
              、拡張窓 {report.config.retrain_folds}フォールド再学習）
            </p>
          </div>
          <span className="meta-chip" style={{ background: 'var(--brand-emerald-soft)', color: 'var(--brand-emerald)' }}>
            校正方式：{report.config.calibration_method} / 予算上限 {formatYen(report.config.budget_yen)}
          </span>
        </div>

        <div className="kpi-strip">
          <div className="kpi-tile">
            <div className="kpi-label">Win AUC（1着識別能）</div>
            <div className="kpi-val">{ai.win_auc.toFixed(4)}</div>
            <div className="kpi-sub">市場基準 {mkt.win_auc.toFixed(4)}</div>
          </div>
          <div className="kpi-tile">
            <div className="kpi-label">Win LogLoss / Brier</div>
            <div className="kpi-val" style={{ fontSize: '1.04rem' }}>
              {ai.win_logloss.toFixed(4)} / {ai.brier_score.toFixed(4)}
            </div>
            <div className="kpi-sub">市場 {mkt.win_logloss.toFixed(4)} / {mkt.brier_score.toFixed(4)}</div>
          </div>
          <div className="kpi-tile">
            <div className="kpi-label">Win ECE（確率校正誤差）</div>
            <div className="kpi-val">{ai.win_ece.toFixed(4)}</div>
            <div className="kpi-sub">レース内合計誤差 {ai.prob_sum_max_err.toExponential(0)}</div>
          </div>
          <div className="kpi-tile highlight">
            <div className="kpi-label">払戻シミュレータ精度</div>
            <div className="kpi-val">r = {sim.log10_corr.toFixed(4)}</div>
            <div className="kpi-sub">
              公式JRA {Math.round(sim.n_events)}開催比較 (MAE {sim.log10_mae.toFixed(3)})
            </div>
          </div>
          <div className="kpi-tile">
            <div className="kpi-label">傾斜配分の理論的中率リフト</div>
            <div className="kpi-val" style={{ color: 'var(--positive-ink)' }}>
              +{report.tilted_vs_uniform.solid?.predicted_hit_prob_lift_pct.toFixed(1)}%
            </div>
            <div className="kpi-sub">同一{budgetTickets}点予算・均等買い比</div>
          </div>
        </div>
        {v21Comp && (
          <div style={{ marginTop: 10, fontSize: '0.78rem', color: 'var(--ink-secondary)' }}>
            Ver.2.1統合比較（重み {v21Comp.ver21_weight} / 温度 {v21Comp.softmax_temperature}）：
            LightGBM単独 LogLoss <strong>{v21Comp.lgbm_only.win_logloss.toFixed(5)}</strong> / ECE{' '}
            <strong>{v21Comp.lgbm_only.win_ece.toFixed(5)}</strong> / AUC{' '}
            <strong>{v21Comp.lgbm_only.win_auc.toFixed(5)}</strong> → Ver.2.1統合 LogLoss{' '}
            <strong>{v21Comp.ver21_blended.win_logloss.toFixed(5)}</strong> / ECE{' '}
            <strong>{v21Comp.ver21_blended.win_ece.toFixed(5)}</strong> / AUC{' '}
            <strong>{v21Comp.ver21_blended.win_auc.toFixed(5)}</strong>
          </div>
        )}
      </section>

      {/* Uniform vs Tilted Strategy Comparison Table */}
      <section className="panel section-gap">
        <div className="section-header">
          <div>
            <h2 className="section-title">
              均等買い（2×2×2×2×2＝32点）vs 傾斜配分最適化（{budgetTickets}点以内）比較表
            </h2>
            <p className="section-sub">
              同一{report.dataset.evaluated_oos_events}開催日・同一{formatYen(report.config.budget_yen)}
              予算枠でのOut-of-Sample実測パフォーマンス
            </p>
          </div>
        </div>

        <div className="table-scroll">
          <table className="data-table">
            <thead>
              <tr>
                <th>戦略プラン</th>
                <th className="num">平均点数</th>
                <th className="num">5/5 完全的中</th>
                <th className="num">4/5 惜敗 (率)</th>
                <th className="num">3/5以上通過率</th>
                <th className="num">理論的中率平均</th>
                <th className="num">総投資額</th>
                <th className="num">総払戻額</th>
                <th className="num">ROI (回収率)</th>
                <th className="num">最大連敗</th>
              </tr>
            </thead>
            <tbody>
              {(['uniform', 'balance', 'solid', 'high_payout'] as const).map((key) => {
                const s = report.strategy_summary[key]
                const delta = report.tilted_vs_uniform[key]
                if (!s) return null
                const isBest = key === 'balance' || key === 'solid'
                return (
                  <tr key={key} className={isBest ? 'row-selected' : ''}>
                    <td style={{ fontWeight: 700 }}>
                      {STRATEGY_LABELS[key] ?? key}
                      {delta && (
                        <span
                          style={{
                            marginLeft: 6,
                            fontSize: '0.72rem',
                            color: 'var(--positive-ink)',
                            fontWeight: 700,
                          }}
                        >
                          (理論的中 +{delta.predicted_hit_prob_lift_pct.toFixed(1)}%)
                        </span>
                      )}
                    </td>
                    <td className="num">{s.avg_tickets.toFixed(1)}点</td>
                    <td className="num" style={{ fontWeight: 700 }}>
                      {s.win5_hits}回 ({formatPct(s.win5_hit_rate, 1)})
                    </td>
                    <td className="num">
                      {s.near_miss_4of5}回 ({formatPct(s.near_miss_4of5_rate, 1)})
                    </td>
                    <td className="num">{formatPct(s.pass_3of5_plus_rate, 1)}</td>
                    <td className="num">{formatPct(s.avg_predicted_hit_prob, 2)}</td>
                    <td className="num">{formatYen(s.total_cost_yen)}</td>
                    <td className="num" style={{ fontWeight: 700 }}>
                      {formatYen(s.total_payout_yen)}
                    </td>
                    <td
                      className="num"
                      style={{
                        fontWeight: 800,
                        color: s.roi_pct >= 100 ? 'var(--positive-ink)' : 'var(--ink-primary)',
                      }}
                    >
                      {s.roi_pct.toFixed(1)}%
                    </td>
                    <td className="num">{s.max_losing_streak}開催</td>
                  </tr>
                )
              })}
            </tbody>
          </table>
        </div>
      </section>

      {/* Calibration Curve & Feature Importance */}
      <div className="audit-two-col section-gap">
        <section className="panel">
          <div className="section-header">
            <div>
              <h2 className="section-title">1着勝率 キャリブレーション曲線（確率校正）</h2>
              <p className="section-sub">
                破線（理想校正 y=x）に対するAI予測確率ビン別の実測1着率（ECE {ai.win_ece.toFixed(4)}）
              </p>
            </div>
          </div>

          <svg
            viewBox={`0 0 ${svgW} ${svgH}`}
            className="svg-chart"
            role="img"
            aria-label="1着勝率キャリブレーション曲線"
          >
            {/* Gridlines */}
            {calTicks.map((tick) => (
              <g key={tick}>
                <line
                  x1={padL}
                  y1={toY(tick)}
                  x2={svgW - padR}
                  y2={toY(tick)}
                  stroke="hsl(40, 14%, 89%)"
                  strokeWidth={1}
                />
                <text
                  x={padL - 8}
                  y={toY(tick) + 4}
                  textAnchor="end"
                  fontSize="10"
                  fill="hsl(212, 10%, 50%)"
                  fontFamily="JetBrains Mono, monospace"
                >
                  {(tick * 100).toFixed(0)}%
                </text>
                <text
                  x={toX(tick)}
                  y={svgH - 12}
                  textAnchor="middle"
                  fontSize="10"
                  fill="hsl(212, 10%, 50%)"
                  fontFamily="JetBrains Mono, monospace"
                >
                  {(tick * 100).toFixed(0)}%
                </text>
              </g>
            ))}

            {/* Diagonal perfect calibration */}
            <line
              x1={toX(0)}
              y1={toY(0)}
              x2={toX(maxCal)}
              y2={toY(maxCal)}
              stroke="hsl(212, 12%, 65%)"
              strokeDasharray="4 4"
              strokeWidth={1.5}
            />

            {/* AI calibrated polyline */}
            <polyline
              fill="none"
              stroke="hsl(154, 52%, 22%)"
              strokeWidth={2.5}
              points={calPoints}
            />

            {/* Bin dots */}
            {ai.calibration_bins.map((b, idx) => (
              <g key={idx}>
                <circle
                  cx={toX(b.mean_pred)}
                  cy={toY(b.mean_actual)}
                  r={Math.min(7, Math.max(3.5, Math.sqrt(b.count) * 0.18))}
                  fill="hsl(37, 82%, 44%)"
                  stroke="#fff"
                  strokeWidth={1.5}
                >
                  <title>{`予測 ${(b.mean_pred * 100).toFixed(1)}% / 実測 ${(b.mean_actual * 100).toFixed(1)}% (n=${b.count})`}</title>
                </circle>
              </g>
            ))}

            <text
              x={padL + plotW / 2}
              y={svgH - 1}
              textAnchor="middle"
              fontSize="10"
              fill="hsl(212, 14%, 40%)"
            >
              AI予測1着勝率（横軸） vs 実測1着率（縦軸）
            </text>
          </svg>
        </section>

        <section className="panel">
          <div className="section-header">
            <div>
              <h2 className="section-title">1着特化LightGBM 上位特徴量重要度</h2>
              <p className="section-sub">
                市場オッズ水準を除いた純粋な勝ち切り能力特徴量のGain寄与率
              </p>
            </div>
          </div>

          <div style={{ display: 'flex', flexDirection: 'column', gap: 9 }}>
            {report.model_metrics.top_features.slice(0, 8).map((f) => {
              const maxShare = report.model_metrics.top_features[0]?.share || 0.12
              return (
                <div key={f.feature}>
                  <div className="shap-bar-label">
                    <span style={{ fontWeight: 600 }}>
                      {f.label}{' '}
                      <span className="mono" style={{ fontSize: '0.7rem', color: 'var(--ink-muted)' }}>
                        ({f.feature})
                      </span>
                    </span>
                    <span className="mono" style={{ fontWeight: 700, color: 'var(--brand-emerald)' }}>
                      {(f.share * 100).toFixed(2)}%
                    </span>
                  </div>
                  <div className="shap-track">
                    <div
                      className="prob-bar-fill"
                      style={{ width: `${Math.min(100, (f.share / maxShare) * 100)}%` }}
                    />
                  </div>
                </div>
              )
            })}
          </div>
        </section>
      </div>

      {/* Per-Event Walk-Forward History */}
      <section className="panel section-gap">
        <div className="section-header">
          <div>
            <h2 className="section-title">開催日別 ウォークフォワード検証履歴（{filteredEvents.length}件表示）</h2>
            <p className="section-sub">過去の5/5的中・4/5惜敗（リーチ）・キャリーオーバー発生日を監査可能</p>
          </div>
          <div className="filter-pills">
            {(
              [
                ['all', `全${report.events.length}開催`],
                ['hit5', '5/5 的中のみ'],
                ['near4', '4/5 惜敗リーチ'],
                ['carryover', 'キャリーオーバー開催'],
              ] as Array<[HistoryFilter, string]>
            ).map(([k, lbl]) => (
              <button
                key={k}
                type="button"
                className={`preset-btn ${filter === k ? 'active' : ''}`}
                onClick={() => setFilter(k)}
              >
                {lbl}
              </button>
            ))}
          </div>
        </div>

        <div className="table-scroll" style={{ maxHeight: 420, overflowY: 'auto' }}>
          <table className="data-table">
            <thead>
              <tr>
                <th>開催日</th>
                <th>公式結果 / 払戻</th>
                <th>均等 (2×2×2×2×2)</th>
                <th>① バランス傾斜</th>
                <th>② 堅実傾斜</th>
                <th>③ 高配当傾斜</th>
                <th className="num">バランス払戻</th>
              </tr>
            </thead>
            <tbody>
              {filteredEvents.map((ev) => {
                const u = ev.strategies.uniform
                const b = ev.strategies.balance
                const s = ev.strategies.solid
                const h = ev.strategies.high_payout
                const anyHit =
                  b?.is_win5_hit === 1 || s?.is_win5_hit === 1 || h?.is_win5_hit === 1
                const renderStatus = (st?: { shape: string; legs_hit: number; is_win5_hit: number }) => {
                  if (!st) return '-'
                  const cls =
                    st.is_win5_hit === 1
                      ? 'badge-hit'
                      : st.legs_hit === 4
                        ? 'badge-near'
                        : 'badge-miss'
                  return (
                    <span style={{ display: 'inline-flex', alignItems: 'center', gap: 5 }}>
                      <span className={cls}>{st.legs_hit}/5</span>
                      <span className="mono" style={{ fontSize: '0.73rem', color: 'var(--ink-secondary)' }}>
                        {st.shape}
                      </span>
                    </span>
                  )
                }

                return (
                  <tr key={ev.event_id} className={anyHit ? 'row-hit' : ''}>
                    <td className="mono" style={{ fontWeight: 600, whiteSpace: 'nowrap' }}>
                      {ev.event_date}
                      {ev.carry_over_in_yen > 0 && (
                        <span
                          style={{
                            marginLeft: 5,
                            fontSize: '0.67rem',
                            color: 'var(--accent-gold)',
                            fontWeight: 700,
                          }}
                        >
                          CO
                        </span>
                      )}
                    </td>
                    <td style={{ whiteSpace: 'nowrap' }}>
                      <span className="mono">{ev.hit_combination ?? '-'}</span>
                      <span style={{ marginLeft: 8, color: 'var(--ink-secondary)', fontSize: '0.76rem' }}>
                        {ev.actual_payout_yen > 0 ? formatManYen(ev.actual_payout_yen) : '的中なし(CO)'}
                      </span>
                    </td>
                    <td>{renderStatus(u)}</td>
                    <td>{renderStatus(b)}</td>
                    <td>{renderStatus(s)}</td>
                    <td>{renderStatus(h)}</td>
                    <td className="num" style={{ fontWeight: b?.realized_payout_yen ? 700 : 400 }}>
                      {b?.realized_payout_yen ? formatYen(b.realized_payout_yen) : '—'}
                    </td>
                  </tr>
                )
              })}
            </tbody>
          </table>
        </div>
      </section>
    </div>
  )
}
