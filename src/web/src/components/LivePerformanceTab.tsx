import { useEffect, useMemo, useState, type FormEvent } from 'react'
import { Calendar, Download, PlusCircle, RotateCcw } from 'lucide-react'
import type { LivePerformanceData, LiveRecord } from '../types/win5'
import { formatPct, formatSignedYen, formatYen, STRATEGY_LABELS } from '../lib/format'

interface LivePerformanceTabProps {
  initialData: LivePerformanceData
}

const STORAGE_RECORDS_KEY = 'jemi_win_live_records_v1'
const STORAGE_SINCE_KEY = 'jemi_win_live_since_date_v1'

/** Non-destructive merge: keeps existing positive payouts and merges new records by record_id. */
function mergeLiveRecordsNonDestructive(base: LiveRecord[], additions: LiveRecord[]): LiveRecord[] {
  const map = new Map<string, LiveRecord>()
  for (const r of base) {
    map.set(r.record_id, r)
  }
  for (const inc of additions) {
    const prev = map.get(inc.record_id)
    if (!prev) {
      map.set(inc.record_id, inc)
    } else {
      map.set(inc.record_id, {
        ...prev,
        ...inc,
        payout_yen: inc.payout_yen > 0 ? inc.payout_yen : prev.payout_yen,
        legs_hit: inc.legs_hit !== null ? inc.legs_hit : prev.legs_hit,
        is_win5_hit: inc.is_win5_hit !== null ? inc.is_win5_hit : prev.is_win5_hit,
      })
    }
  }
  return Array.from(map.values()).sort((a, b) =>
    a.event_date !== b.event_date
      ? a.event_date.localeCompare(b.event_date)
      : a.record_id.localeCompare(b.record_id),
  )
}

export function LivePerformanceTab({ initialData }: LivePerformanceTabProps) {
  const [localAdditions, setLocalAdditions] = useState<LiveRecord[]>(() => {
    try {
      const raw = localStorage.getItem(STORAGE_RECORDS_KEY)
      return raw ? (JSON.parse(raw) as LiveRecord[]) : []
    } catch {
      return []
    }
  })

  const [sinceDate, setSinceDate] = useState<string>(() => {
    try {
      return localStorage.getItem(STORAGE_SINCE_KEY) ?? initialData.active_since_date ?? ''
    } catch {
      return initialData.active_since_date ?? ''
    }
  })

  // Form state for adding a weekly record non-destructively
  const [formDate, setFormDate] = useState<string>(() => new Date().toISOString().slice(0, 10))
  const [formStrategy, setFormStrategy] = useState<string>('balance')
  const [formShape, setFormShape] = useState<string>('1×2×4×2×2')
  const [formCost, setFormCost] = useState<number>(3200)
  const [formLegsHit, setFormLegsHit] = useState<number>(4)
  const [formPayout, setFormPayout] = useState<number>(0)
  const [formDryRun, setFormDryRun] = useState<number>(0)

  useEffect(() => {
    try {
      localStorage.setItem(STORAGE_RECORDS_KEY, JSON.stringify(localAdditions))
    } catch {
      // ignore storage quota errors
    }
  }, [localAdditions])

  useEffect(() => {
    try {
      if (sinceDate) {
        localStorage.setItem(STORAGE_SINCE_KEY, sinceDate)
      } else {
        localStorage.removeItem(STORAGE_SINCE_KEY)
      }
    } catch {
      // ignore
    }
  }, [sinceDate])

  const mergedAll = useMemo(
    () => mergeLiveRecordsNonDestructive(initialData.records, localAdditions),
    [initialData.records, localAdditions],
  )

  const availableDates = useMemo(
    () => Array.from(new Set(mergedAll.map((r) => r.event_date))).sort(),
    [mergedAll],
  )

  const activeRecords = useMemo(() => {
    const filtered = sinceDate ? mergedAll.filter((r) => r.event_date >= sinceDate) : mergedAll
    let cumCost = 0
    let cumPayout = 0
    return filtered.map((r) => {
      if (r.legs_hit !== null) {
        cumCost += r.cost_yen
        cumPayout += r.payout_yen
      }
      return {
        ...r,
        net_yen: r.legs_hit !== null ? r.payout_yen - r.cost_yen : 0,
        cum_cost_yen: cumCost,
        cum_payout_yen: cumPayout,
        cum_net_yen: cumPayout - cumCost,
        cum_roi_pct: cumCost > 0 ? (cumPayout / cumCost) * 100 : 0,
      }
    })
  }, [mergedAll, sinceDate])

  const summary = useMemo(() => {
    const settled = activeRecords.filter((r) => r.legs_hit !== null)
    const totalCost = settled.reduce((s, r) => s + r.cost_yen, 0)
    const totalPayout = settled.reduce((s, r) => s + r.payout_yen, 0)
    const hits5 = settled.filter((r) => r.is_win5_hit === 1).length
    const near4 = settled.filter((r) => r.legs_hit === 4).length
    let maxLose = 0
    let cur = 0
    for (const r of settled) {
      if (r.is_win5_hit === 1) {
        cur = 0
      } else {
        cur += 1
        maxLose = Math.max(maxLose, cur)
      }
    }
    return {
      settledEvents: settled.length,
      totalCost,
      totalPayout,
      netProfit: totalPayout - totalCost,
      roiPct: totalCost > 0 ? (totalPayout / totalCost) * 100 : 0,
      hits5,
      near4,
      maxLose,
    }
  }, [activeRecords])

  const handleResetToToday = () => {
    const tomorrow = new Date(Date.now() + 86_400_000).toISOString().slice(0, 10)
    setSinceDate(tomorrow)
  }

  const handleRestoreAll = () => {
    setSinceDate('')
  }

  const handleAddRecord = (e: FormEvent) => {
    e.preventDefault()
    const eventId = formDate.replace(/-/g, '')
    const numTickets = Math.max(1, Math.round(formCost / 100))
    const newRec: LiveRecord = {
      record_id: `${eventId}:${formStrategy}`,
      event_id: eventId,
      event_date: formDate,
      strategy: formStrategy,
      formation_shape: formShape.trim() || 'カスタム',
      num_tickets: numTickets,
      cost_yen: numTickets * 100,
      legs_hit: formLegsHit,
      is_win5_hit: formLegsHit === 5 ? 1 : 0,
      payout_yen: Math.max(0, Math.round(formPayout)),
      dry_run: formDryRun,
      notes: formDryRun === 1 ? '手動模擬記録' : '実戦購入記録',
    }
    setLocalAdditions((prev) => mergeLiveRecordsNonDestructive(prev, [newRec]))
    if (sinceDate && formDate < sinceDate) {
      setSinceDate(formDate)
    }
  }

  const handleExportJson = () => {
    const blob = new Blob(
      [JSON.stringify({ active_since_date: sinceDate || null, records: mergedAll }, null, 2)],
      { type: 'application/json' },
    )
    const url = URL.createObjectURL(blob)
    const a = document.createElement('a')
    a.href = url
    a.download = `jemi_win_live_records_${new Date().toISOString().slice(0, 10)}.json`
    a.click()
    URL.revokeObjectURL(url)
  }

  // Cumulative PnL SVG chart
  const svgW = 760
  const svgH = 210
  const padL = 62
  const padR = 18
  const padT = 16
  const padB = 28
  const plotW = svgW - padL - padR
  const plotH = svgH - padT - padB

  const pnlValues = activeRecords.map((r) => r.cum_net_yen ?? 0)
  const minY = Math.min(0, ...pnlValues) - 5000
  const maxY = Math.max(10000, ...pnlValues) + 5000
  const spanY = Math.max(1, maxY - minY)
  const toX = (i: number) =>
    activeRecords.length <= 1
      ? padL + plotW / 2
      : padL + (i / (activeRecords.length - 1)) * plotW
  const toY = (v: number) => padT + plotH - ((v - minY) / spanY) * plotH
  const zeroY = toY(0)
  const polyPts = activeRecords
    .map((r, i) => `${toX(i).toFixed(1)},${toY(r.cum_net_yen ?? 0).toFixed(1)}`)
    .join(' ')

  return (
    <div>
      {/* Reset & Date Restore Bar + KPI Strip */}
      <section className="panel">
        <div className="section-header">
          <div>
            <h2 className="section-title">実戦成績・収支管理（非破壊マージ蓄積）</h2>
            <p className="section-sub">
              全履歴は非破壊で保持され、累計リセット後も「日付指定復元」でいつでも過去基準日に戻せます。
            </p>
          </div>
          <button type="button" className="btn-outline" onClick={handleExportJson}>
            <Download size={14} />
            履歴JSONバックアップ
          </button>
        </div>

        <div className="live-controls-bar">
          <div style={{ display: 'flex', alignItems: 'center', gap: 10, flexWrap: 'wrap' }}>
            <Calendar size={15} color="var(--brand-emerald)" />
            <span style={{ fontWeight: 700, fontSize: '0.82rem' }}>集計基準日（日付指定復元）：</span>
            <select
              id="live-restore-select"
              value={sinceDate}
              onChange={(e) => setSinceDate(e.target.value)}
              style={{
                padding: '5px 10px',
                borderRadius: 6,
                border: '1px solid var(--border-strong)',
                background: '#fff',
              }}
            >
              <option value="">全期間（{mergedAll.length}件すべて復元）</option>
              {availableDates.map((d) => (
                <option key={d} value={d}>
                  {d} 以降を復元
                </option>
              ))}
            </select>
            <input
              id="live-restore-date"
              type="date"
              value={sinceDate}
              onChange={(e) => setSinceDate(e.target.value)}
              aria-label="任意の基準日を指定"
              style={{
                padding: '4px 8px',
                borderRadius: 6,
                border: '1px solid var(--border-strong)',
                background: '#fff',
              }}
            />
          </div>

          <div style={{ display: 'flex', gap: 8, flexWrap: 'wrap' }}>
            <button
              id="btn-live-reset"
              type="button"
              className="btn-outline"
              onClick={handleResetToToday}
            >
              <RotateCcw size={13} />
              累計を0からリセット
            </button>
            {sinceDate && (
              <button
                id="btn-live-restore-all"
                type="button"
                className="btn-primary"
                onClick={handleRestoreAll}
              >
                全履歴を復元
              </button>
            )}
          </div>
        </div>

        <div className="kpi-strip">
          <div className="kpi-tile highlight">
            <div className="kpi-label">通算回収率 (ROI)</div>
            <div className="kpi-val" id="live-roi-display">
              {summary.roiPct.toFixed(1)}%
            </div>
            <div className="kpi-sub">集計対象 {summary.settledEvents}開催日</div>
          </div>
          <div className="kpi-tile">
            <div className="kpi-label">累計投資額</div>
            <div className="kpi-val">{formatYen(summary.totalCost)}</div>
            <div className="kpi-sub">基準日：{sinceDate || '全期間'}</div>
          </div>
          <div className="kpi-tile">
            <div className="kpi-label">累計払戻額</div>
            <div className="kpi-val">{formatYen(summary.totalPayout)}</div>
            <div className="kpi-sub">
              収支{' '}
              <strong style={{ color: summary.netProfit >= 0 ? 'var(--positive-ink)' : 'var(--negative-ink)' }}>
                {formatSignedYen(summary.netProfit)}
              </strong>
            </div>
          </div>
          <div className="kpi-tile">
            <div className="kpi-label">5/5 的中 / 4/5 惜敗</div>
            <div className="kpi-val">
              {summary.hits5}回 / {summary.near4}回
            </div>
            <div className="kpi-sub">
              的中率 {summary.settledEvents > 0 ? formatPct(summary.hits5 / summary.settledEvents, 1) : '0.0%'}
            </div>
          </div>
          <div className="kpi-tile">
            <div className="kpi-label">最大連敗開催数</div>
            <div className="kpi-val">{summary.maxLose}開催</div>
            <div className="kpi-sub">非破壊マージ保護済</div>
          </div>
        </div>
      </section>

      {/* Cumulative PnL SVG Chart */}
      <section className="panel section-gap">
        <div className="section-header">
          <div>
            <h2 className="section-title">累計純収支推移グラフ</h2>
            <p className="section-sub">選択中の基準日（{sinceDate || '全期間'}）からの累積損益推移</p>
          </div>
        </div>

        {activeRecords.length === 0 ? (
          <div style={{ padding: '28px 0', textAlign: 'center', color: 'var(--ink-muted)' }}>
            選択された基準日以降の記録はありません（リセット状態）。上の「全履歴を復元」でいつでも戻せます。
          </div>
        ) : (
          <svg
            viewBox={`0 0 ${svgW} ${svgH}`}
            className="svg-chart"
            role="img"
            aria-label="累計純収支推移"
          >
            {/* Zero baseline */}
            <line
              x1={padL}
              y1={zeroY}
              x2={svgW - padR}
              y2={zeroY}
              stroke="hsl(212, 12%, 68%)"
              strokeDasharray="4 4"
              strokeWidth={1.2}
            />
            <text
              x={padL - 8}
              y={zeroY + 4}
              textAnchor="end"
              fontSize="10"
              fill="hsl(212, 10%, 45%)"
              fontFamily="JetBrains Mono, monospace"
            >
              0円
            </text>
            <text
              x={padL - 8}
              y={padT + 8}
              textAnchor="end"
              fontSize="10"
              fill="hsl(212, 10%, 45%)"
              fontFamily="JetBrains Mono, monospace"
            >
              {Math.round(maxY / 1000).toLocaleString()}k
            </text>
            <text
              x={padL - 8}
              y={padT + plotH}
              textAnchor="end"
              fontSize="10"
              fill="hsl(212, 10%, 45%)"
              fontFamily="JetBrains Mono, monospace"
            >
              {Math.round(minY / 1000).toLocaleString()}k
            </text>

            {activeRecords.length > 1 && (
              <polyline
                fill="none"
                stroke="hsl(154, 52%, 22%)"
                strokeWidth={2.5}
                points={polyPts}
              />
            )}

            {activeRecords.map((r, i) => (
              <g key={r.record_id}>
                <circle
                  cx={toX(i)}
                  cy={toY(r.cum_net_yen ?? 0)}
                  r={r.is_win5_hit === 1 ? 6 : 3.5}
                  fill={r.is_win5_hit === 1 ? 'hsl(37, 82%, 44%)' : 'hsl(154, 52%, 22%)'}
                  stroke="#fff"
                  strokeWidth={1.5}
                >
                  <title>{`${r.event_date}: 累計 ${formatSignedYen(r.cum_net_yen ?? 0)} (${r.legs_hit}/5)`}</title>
                </circle>
                {(i === 0 || i === activeRecords.length - 1 || i % Math.max(1, Math.floor(activeRecords.length / 5)) === 0) && (
                  <text
                    x={toX(i)}
                    y={svgH - 8}
                    textAnchor="middle"
                    fontSize="10"
                    fill="hsl(212, 10%, 48%)"
                    fontFamily="JetBrains Mono, monospace"
                  >
                    {r.event_date.slice(5)}
                  </text>
                )}
              </g>
            ))}
          </svg>
        )}
      </section>

      {/* Non-destructive Record Entry Form */}
      <section className="panel section-gap">
        <div className="section-header">
          <div>
            <h2 className="section-title">週次実戦記録の非破壊マージ追加</h2>
            <p className="section-sub">
              同一開催日・同一プランの既存払戻額は誤って0円で上書きされません（ブラウザローカル保存＋JSON出力対応）
            </p>
          </div>
        </div>

        <form className="form-grid" onSubmit={handleAddRecord}>
          <div className="field">
            <label htmlFor="f-date">開催日</label>
            <input
              id="f-date"
              type="date"
              value={formDate}
              onChange={(e) => setFormDate(e.target.value)}
              required
            />
          </div>
          <div className="field">
            <label htmlFor="f-strat">戦略プラン</label>
            <select
              id="f-strat"
              value={formStrategy}
              onChange={(e) => setFormStrategy(e.target.value)}
            >
              <option value="balance">バランス最適化</option>
              <option value="solid">堅実・的中優先</option>
              <option value="high_payout">高配当・一撃狙い</option>
            </select>
          </div>
          <div className="field">
            <label htmlFor="f-shape">フォーメーション</label>
            <input
              id="f-shape"
              type="text"
              value={formShape}
              onChange={(e) => setFormShape(e.target.value)}
            />
          </div>
          <div className="field">
            <label htmlFor="f-cost">投資額（円）</label>
            <input
              id="f-cost"
              type="number"
              min={100}
              max={20000}
              step={100}
              value={formCost}
              onChange={(e) => setFormCost(Number(e.target.value))}
            />
          </div>
          <div className="field">
            <label htmlFor="f-hit">的中レース数 / 払戻（円）</label>
            <div style={{ display: 'flex', gap: 6 }}>
              <select
                id="f-hit"
                value={formLegsHit}
                onChange={(e) => setFormLegsHit(Number(e.target.value))}
                style={{ width: 72 }}
              >
                {[0, 1, 2, 3, 4, 5].map((n) => (
                  <option key={n} value={n}>
                    {n}/5
                  </option>
                ))}
              </select>
              <input
                id="f-payout"
                type="number"
                min={0}
                step={10}
                value={formPayout}
                onChange={(e) => setFormPayout(Number(e.target.value))}
                style={{ flex: 1, minWidth: 80 }}
              />
            </div>
          </div>
          <div className="field">
            <label htmlFor="f-mode">区分</label>
            <div style={{ display: 'flex', gap: 6 }}>
              <select
                id="f-mode"
                value={formDryRun}
                onChange={(e) => setFormDryRun(Number(e.target.value))}
                style={{ flex: 1 }}
              >
                <option value={0}>実戦</option>
                <option value={1}>模擬</option>
              </select>
              <button type="submit" className="btn-primary">
                <PlusCircle size={14} />
                マージ
              </button>
            </div>
          </div>
        </form>
      </section>

      {/* Weekly Live Records Table */}
      <section className="panel section-gap">
        <div className="section-header">
          <h2 className="section-title">週次実戦履歴テーブル（{activeRecords.length}件）</h2>
        </div>
        <div className="table-scroll">
          <table className="data-table">
            <thead>
              <tr>
                <th>開催日</th>
                <th>区分</th>
                <th>プラン</th>
                <th>フォーメーション</th>
                <th className="num">投資額</th>
                <th>結果</th>
                <th className="num">払戻額</th>
                <th className="num">累計収支</th>
                <th>メモ</th>
              </tr>
            </thead>
            <tbody>
              {[...activeRecords].reverse().map((r) => (
                <tr key={r.record_id} className={r.is_win5_hit === 1 ? 'row-hit' : ''}>
                  <td className="mono" style={{ fontWeight: 600 }}>{r.event_date}</td>
                  <td>
                    <span className={r.dry_run === 1 ? 'badge-miss' : 'badge-near'}>
                      {r.dry_run === 1 ? '模擬' : '実戦'}
                    </span>
                  </td>
                  <td>{STRATEGY_LABELS[r.strategy] ?? r.strategy}</td>
                  <td className="mono">{r.formation_shape} ({r.num_tickets}点)</td>
                  <td className="num">{formatYen(r.cost_yen)}</td>
                  <td>
                    <span
                      className={
                        r.is_win5_hit === 1
                          ? 'badge-hit'
                          : r.legs_hit === 4
                            ? 'badge-near'
                            : 'badge-miss'
                      }
                    >
                      {r.legs_hit ?? '-'}/5
                    </span>
                  </td>
                  <td className="num" style={{ fontWeight: r.payout_yen > 0 ? 700 : 400 }}>
                    {r.payout_yen > 0 ? formatYen(r.payout_yen) : '—'}
                  </td>
                  <td
                    className="num"
                    style={{
                      fontWeight: 700,
                      color: (r.cum_net_yen ?? 0) >= 0 ? 'var(--positive-ink)' : 'var(--negative-ink)',
                    }}
                  >
                    {formatSignedYen(r.cum_net_yen ?? 0)}
                  </td>
                  <td style={{ fontSize: '0.76rem', color: 'var(--ink-secondary)' }}>
                    {r.notes ?? '-'}
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </section>
    </div>
  )
}
