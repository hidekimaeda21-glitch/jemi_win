import { useMemo, useState } from 'react'
import type { RunnerData, Win5PredictionData } from '../types/win5'
import { formatOdds, formatOverlay, formatPct } from '../lib/format'

interface RaceDetailTabProps {
  prediction: Win5PredictionData
  initialLegNo: number
}

const PACE_LANES: Array<{ key: RunnerData['running_style']; title: string; hint: string }> = [
  { key: '逃げ', title: '逃げ', hint: 'ハナ主張・単騎逃げ適性' },
  { key: '先行', title: '先行', hint: '好位2〜5番手抜け出し' },
  { key: '差し', title: '差し', hint: '中団待機・直線末脚' },
  { key: '追込', title: '追込', hint: '後方一気・ハイペース歓迎' },
]

type SortKey = 'win_prob' | 'overlay' | 'win_odds' | 'win_conversion_index' | 'horse_no'

export function RaceDetailTab({ prediction, initialLegNo }: RaceDetailTabProps) {
  const [selectedLegNo, setSelectedLegNo] = useState<number>(initialLegNo)
  const [selectedHorseNo, setSelectedHorseNo] = useState<number | null>(null)
  const [sortKey, setSortKey] = useState<SortKey>('win_prob')

  const leg = useMemo(
    () => prediction.legs.find((l) => l.leg_no === selectedLegNo) ?? prediction.legs[0],
    [prediction.legs, selectedLegNo],
  )

  const sortedRunners = useMemo(() => {
    const copy = [...leg.runners]
    copy.sort((a, b) => {
      if (sortKey === 'win_odds' || sortKey === 'horse_no') {
        return a[sortKey] - b[sortKey]
      }
      return b[sortKey] - a[sortKey]
    })
    return copy
  }, [leg.runners, sortKey])

  const focusedRunner = useMemo(() => {
    if (selectedHorseNo !== null) {
      const found = leg.runners.find((r) => r.horse_no === selectedHorseNo)
      if (found) return found
    }
    return leg.runners[0]
  }, [leg.runners, selectedHorseNo])

  const maxShap = useMemo(() => {
    const vals = [
      ...focusedRunner.shap_positives.map((s) => Math.abs(s.shap)),
      ...focusedRunner.shap_negatives.map((s) => Math.abs(s.shap)),
    ]
    return Math.max(0.05, ...vals)
  }, [focusedRunner])

  return (
    <div>
      {/* WIN1 - WIN5 Selector Strip */}
      <div className="leg-pill-bar" role="tablist" aria-label="対象レース切替">
        {prediction.legs.map((item) => (
          <button
            key={item.race_id}
            id={`detail-leg-pill-${item.leg_no}`}
            type="button"
            className={`leg-pill ${item.leg_no === leg.leg_no ? 'active' : ''}`}
            onClick={() => {
              setSelectedLegNo(item.leg_no)
              setSelectedHorseNo(null)
            }}
          >
            <span className="mono" style={{ fontWeight: 800 }}>
              WIN{item.leg_no}
            </span>
            <span>
              {item.venue_name} {item.race_name}
            </span>
            <span className={`chaos-badge ${item.chaos.rank}`}>{item.chaos.label_jp}</span>
          </button>
        ))}
      </div>

      {/* Top Two-Column Analysis: Pace Map + SHAP Rationale */}
      <div className="detail-two-col">
        {/* Pace & Running Style Map */}
        <section className="panel">
          <div className="section-header">
            <div>
              <h2 className="section-title">
                脚質・展開マップ（WIN{leg.leg_no} {leg.venue_name} {leg.race_name}）
              </h2>
              <p className="section-sub">
                {leg.surface}
                {leg.distance}m / {leg.field_size}頭 / 想定先行勢 {leg.front_runner_count}頭 →{' '}
                <strong>{leg.pace_label}</strong>
              </p>
            </div>
            <span className={`chaos-badge ${leg.chaos.rank}`}>
              エントロピー H={leg.chaos.normalized_entropy.toFixed(2)} / 有効頭数{' '}
              {leg.chaos.effective_contenders.toFixed(1)}
            </span>
          </div>

          <div className="pace-track">
            {PACE_LANES.map((lane) => {
              const laneRunners = leg.runners
                .filter((r) => r.running_style === lane.key)
                .sort((a, b) => b.win_prob - a.win_prob)
              return (
                <div key={lane.key} className="pace-lane">
                  <div className="pace-lane-head">
                    <span>{lane.title}</span>
                    <span className="mono">{laneRunners.length}頭</span>
                  </div>
                  {laneRunners.length === 0 ? (
                    <span style={{ fontSize: '0.72rem', color: 'var(--ink-muted)' }}>該当馬なし</span>
                  ) : (
                    laneRunners.map((r) => (
                      <button
                        key={r.horse_no}
                        type="button"
                        className={`pace-horse-chip ${
                          r.horse_no === focusedRunner.horse_no ? 'active' : ''
                        }`}
                        onClick={() => setSelectedHorseNo(r.horse_no)}
                      >
                        <span className={`waku-chip waku-${Math.min(8, Math.max(1, r.bracket))}`}>
                          {r.horse_no}
                        </span>
                        <span
                          style={{
                            flex: 1,
                            textAlign: 'left',
                            overflow: 'hidden',
                            textOverflow: 'ellipsis',
                            whiteSpace: 'nowrap',
                            fontWeight: 600,
                          }}
                        >
                          {r.horse_name}
                        </span>
                        <span className="mono" style={{ fontWeight: 700, color: 'var(--brand-emerald)' }}>
                          {formatPct(r.win_prob, 0)}
                        </span>
                      </button>
                    ))
                  )}
                </div>
              )
            })}
          </div>
        </section>

        {/* SHAP Explanation Card */}
        <section className="panel">
          <div className="section-header">
            <div>
              <h2 className="section-title">
                <span className={`waku-chip waku-${Math.min(8, Math.max(1, focusedRunner.bracket))}`}>
                  {focusedRunner.horse_no}
                </span>
                {focusedRunner.horse_name} — SHAP 勝ち切り根拠分析
              </h2>
              <p className="section-sub">
                {focusedRunner.jockey_name} / 単勝 {formatOdds(focusedRunner.win_odds)}倍（
                {focusedRunner.popularity}人気） / 勝ち切り指数{' '}
                <strong className="mono">{formatPct(focusedRunner.win_conversion_index, 1)}</strong>
              </p>
            </div>
            <div style={{ textAlign: 'right' }}>
              <div className="mono" style={{ fontSize: '1.15rem', fontWeight: 800, color: 'var(--brand-emerald)' }}>
                AI勝率 {formatPct(focusedRunner.win_prob, 1)}
              </div>
              <div className="mono" style={{ fontSize: '0.78rem', color: 'var(--ink-secondary)' }}>
                市場 {formatPct(focusedRunner.market_prob, 1)} / OV {formatOverlay(focusedRunner.overlay)}
              </div>
            </div>
          </div>

          <div className="shap-group">
            <div>
              <div className="shap-col-title pos">▲ 1着を取り切れる根拠（プラス要因）</div>
              {focusedRunner.shap_positives.length === 0 ? (
                <div style={{ fontSize: '0.78rem', color: 'var(--ink-muted)' }}>顕著なプラス要因なし</div>
              ) : (
                focusedRunner.shap_positives.map((f) => (
                  <div key={f.feature} className="shap-bar-row">
                    <div className="shap-bar-label">
                      <span>{f.label}</span>
                      <span className="mono" style={{ color: 'var(--positive-ink)', fontWeight: 700 }}>
                        +{f.shap.toFixed(3)}
                      </span>
                    </div>
                    <div className="shap-track">
                      <div
                        className="shap-fill-pos"
                        style={{ width: `${Math.min(100, (Math.abs(f.shap) / maxShap) * 100)}%` }}
                      />
                    </div>
                  </div>
                ))
              )}
            </div>

            <div>
              <div className="shap-col-title neg">▼ 勝ち切れない懸念（マイナス要因）</div>
              {focusedRunner.shap_negatives.length === 0 ? (
                <div style={{ fontSize: '0.78rem', color: 'var(--ink-muted)' }}>顕著なマイナス要因なし</div>
              ) : (
                focusedRunner.shap_negatives.map((f) => (
                  <div key={f.feature} className="shap-bar-row">
                    <div className="shap-bar-label">
                      <span>{f.label}</span>
                      <span className="mono" style={{ color: 'var(--negative-ink)', fontWeight: 700 }}>
                        {f.shap.toFixed(3)}
                      </span>
                    </div>
                    <div className="shap-track">
                      <div
                        className="shap-fill-neg"
                        style={{ width: `${Math.min(100, (Math.abs(f.shap) / maxShap) * 100)}%` }}
                      />
                    </div>
                  </div>
                ))
              )}
            </div>
          </div>

          <div
            style={{
              marginTop: 12,
              paddingTop: 10,
              borderTop: '1px solid var(--border-hairline)',
              display: 'grid',
              gridTemplateColumns: 'repeat(4, 1fr)',
              gap: 8,
              fontSize: '0.76rem',
            }}
          >
            <div>
              <div style={{ color: 'var(--ink-muted)' }}>通算勝率</div>
              <div className="mono" style={{ fontWeight: 700 }}>{formatPct(focusedRunner.horse_win_rate, 1)}</div>
            </div>
            <div>
              <div style={{ color: 'var(--ink-muted)' }}>近5走勝率</div>
              <div className="mono" style={{ fontWeight: 700 }}>{formatPct(focusedRunner.horse_recent5_win_rate, 1)}</div>
            </div>
            <div>
              <div style={{ color: 'var(--ink-muted)' }}>騎手1着率</div>
              <div className="mono" style={{ fontWeight: 700 }}>{formatPct(focusedRunner.jockey_win_rate, 1)}</div>
            </div>
            <div>
              <div style={{ color: 'var(--ink-muted)' }}>騎手勝負度</div>
              <div className="mono" style={{ fontWeight: 700 }}>{formatPct(focusedRunner.jockey_win_conversion, 1)}</div>
            </div>
          </div>
        </section>
      </div>

      {/* Full Runners Table */}
      <section className="panel">
        <div className="section-header">
          <div>
            <h2 className="section-title">全出走馬 1着特化スコア一覧（クリックでSHAP根拠を表示）</h2>
            <p className="section-sub">
              「勝ち切り指数＝1着数÷3着内数」により善戦マン（2〜3着止まり）と勝ち切り馬を分離評価
            </p>
          </div>

          <div className="filter-pills">
            {(
              [
                ['win_prob', 'AI勝率順'],
                ['overlay', 'オーバーレイ順'],
                ['win_conversion_index', '勝ち切り指数順'],
                ['win_odds', '人気順'],
                ['horse_no', '馬番順'],
              ] as Array<[SortKey, string]>
            ).map(([k, lbl]) => (
              <button
                key={k}
                type="button"
                className={`preset-btn ${sortKey === k ? 'active' : ''}`}
                onClick={() => setSortKey(k)}
              >
                {lbl}
              </button>
            ))}
          </div>
        </div>

        <div className="table-scroll">
          <table className="data-table">
            <thead>
              <tr>
                <th>馬番</th>
                <th>馬名</th>
                <th>性齢 / 斤量</th>
                <th>騎手</th>
                <th className="num">AI 1着勝率</th>
                <th className="num">単勝オッズ</th>
                <th className="num">市場支持率</th>
                <th className="num">オーバーレイ</th>
                <th className="num">勝ち切り指数</th>
                <th className="num">騎手勝負度</th>
                <th>脚質</th>
                <th>主根拠 (SHAP)</th>
              </tr>
            </thead>
            <tbody>
              {sortedRunners.map((r) => (
                <tr
                  key={r.horse_no}
                  className={r.horse_no === focusedRunner.horse_no ? 'row-selected' : ''}
                  style={{ cursor: 'pointer' }}
                  onClick={() => setSelectedHorseNo(r.horse_no)}
                >
                  <td>
                    <span className={`waku-chip waku-${Math.min(8, Math.max(1, r.bracket))}`}>
                      {r.horse_no}
                    </span>
                  </td>
                  <td style={{ fontWeight: 700, whiteSpace: 'nowrap' }}>
                    {r.horse_name}
                    {r.finish_pos === 1 && (
                      <span className="winner-dot" style={{ marginLeft: 6 }}>
                        1着
                      </span>
                    )}
                  </td>
                  <td style={{ whiteSpace: 'nowrap', color: 'var(--ink-secondary)' }}>
                    {r.sex}
                    {r.age ?? '-'} / {r.burden_weight?.toFixed(1) ?? '-'}
                  </td>
                  <td style={{ whiteSpace: 'nowrap' }}>{r.jockey_name}</td>
                  <td className="num" style={{ fontWeight: 700, color: 'var(--brand-emerald)' }}>
                    {formatPct(r.win_prob, 2)}
                  </td>
                  <td className="num">{formatOdds(r.win_odds)}</td>
                  <td className="num">{formatPct(r.market_prob, 2)}</td>
                  <td className="num">
                    <span className={`ov-badge ${r.overlay >= 1.03 ? 'hot' : ''}`}>
                      {formatOverlay(r.overlay)}
                    </span>
                  </td>
                  <td className="num">{formatPct(r.win_conversion_index, 1)}</td>
                  <td className="num">{formatPct(r.jockey_win_conversion, 1)}</td>
                  <td>{r.running_style}</td>
                  <td style={{ fontSize: '0.76rem', color: 'var(--ink-secondary)' }}>
                    {r.shap_positives[0]?.label ?? '-'}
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
