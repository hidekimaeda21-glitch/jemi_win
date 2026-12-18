import { useEffect, useState } from 'react'
import { Header } from './components/Header'
import { CommandRoomTab } from './components/CommandRoomTab'
import { RaceDetailTab } from './components/RaceDetailTab'
import { BacktestAuditTab } from './components/BacktestAuditTab'
import { LivePerformanceTab } from './components/LivePerformanceTab'
import type {
  BacktestReportData,
  HorseConstraintMap,
  LivePerformanceData,
  StrategyKey,
  TabKey,
  Win5PredictionData,
} from './types/win5'

const DEFAULT_BUDGET_YEN = 3200

export function App() {
  const [activeTab, setActiveTab] = useState<TabKey>('command')
  const [detailLegNo, setDetailLegNo] = useState<number>(1)

  const [prediction, setPrediction] = useState<Win5PredictionData | null>(null)
  const [backtest, setBacktest] = useState<BacktestReportData | null>(null)
  const [liveData, setLiveData] = useState<LivePerformanceData | null>(null)
  const [errorMsg, setErrorMsg] = useState<string | null>(null)

  // Interactive Command Room State (Default 3,200 yen = 32 tickets)
  const [budgetYen, setBudgetYen] = useState<number>(DEFAULT_BUDGET_YEN)
  const [selectedStrategy, setSelectedStrategy] = useState<StrategyKey>('balance')
  const [lockedHorses, setLockedHorses] = useState<HorseConstraintMap>({})
  const [excludedHorses, setExcludedHorses] = useState<HorseConstraintMap>({})

  useEffect(() => {
    let cancelled = false
    async function loadAll() {
      try {
        const [pRes, bRes, lRes] = await Promise.all([
          fetch('./data/win5_prediction.json'),
          fetch('./data/backtest_report.json'),
          fetch('./data/live_performance.json'),
        ])
        if (!pRes.ok || !bRes.ok || !lRes.ok) {
          throw new Error('ダッシュボードJSONデータの読み込みに失敗しました。')
        }
        const [pJson, bJson, lJson] = await Promise.all([
          pRes.json() as Promise<Win5PredictionData>,
          bRes.json() as Promise<BacktestReportData>,
          lRes.json() as Promise<LivePerformanceData>,
        ])
        if (!cancelled) {
          setPrediction(pJson)
          setBacktest(bJson)
          setLiveData(lJson)
        }
      } catch (err) {
        if (!cancelled) {
          setErrorMsg(err instanceof Error ? err.message : 'データ取得エラー')
        }
      }
    }
    loadAll()
    return () => {
      cancelled = true
    }
  }, [])

  const handleToggleLock = (legNo: number, horseNo: number) => {
    setLockedHorses((prev) => {
      const cur = new Set(prev[legNo] ?? [])
      if (cur.has(horseNo)) {
        cur.delete(horseNo)
      } else {
        cur.add(horseNo)
      }
      return { ...prev, [legNo]: Array.from(cur) }
    })
    // Ensure a locked horse is removed from excluded
    setExcludedHorses((prev) => ({
      ...prev,
      [legNo]: (prev[legNo] ?? []).filter((h) => h !== horseNo),
    }))
  }

  const handleToggleExclude = (legNo: number, horseNo: number) => {
    setExcludedHorses((prev) => {
      const cur = new Set(prev[legNo] ?? [])
      if (cur.has(horseNo)) {
        cur.delete(horseNo)
      } else {
        cur.add(horseNo)
      }
      return { ...prev, [legNo]: Array.from(cur) }
    })
    // Ensure an excluded horse is removed from locked
    setLockedHorses((prev) => ({
      ...prev,
      [legNo]: (prev[legNo] ?? []).filter((h) => h !== horseNo),
    }))
  }

  const handleClearConstraints = () => {
    setLockedHorses({})
    setExcludedHorses({})
  }

  const handleInspectLeg = (legNo: number) => {
    setDetailLegNo(legNo)
    setActiveTab('detail')
    window.scrollTo({ top: 0, behavior: 'smooth' })
  }

  return (
    <div className="app-shell">
      <Header activeTab={activeTab} onSelectTab={setActiveTab} prediction={prediction} />

      <main className="main-content">
        {errorMsg ? (
          <div className="panel" style={{ color: 'var(--negative-ink)' }}>
            <strong>エラー:</strong> {errorMsg}
          </div>
        ) : !prediction || !backtest || !liveData ? (
          <div className="panel loading-box">ジェミWIN 予想・検証データを読み込み中...</div>
        ) : (
          <>
            {activeTab === 'command' && (
              <CommandRoomTab
                prediction={prediction}
                budgetYen={budgetYen}
                onBudgetChange={setBudgetYen}
                selectedStrategy={selectedStrategy}
                onSelectStrategy={setSelectedStrategy}
                lockedHorses={lockedHorses}
                excludedHorses={excludedHorses}
                onToggleLock={handleToggleLock}
                onToggleExclude={handleToggleExclude}
                onClearConstraints={handleClearConstraints}
                onInspectLeg={handleInspectLeg}
              />
            )}

            {activeTab === 'detail' && (
              <RaceDetailTab prediction={prediction} initialLegNo={detailLegNo} />
            )}

            {activeTab === 'backtest' && <BacktestAuditTab report={backtest} />}

            {activeTab === 'live' && <LivePerformanceTab initialData={liveData} />}
          </>
        )}
      </main>

      <footer className="site-footer">
        <span>
          ジェミWIN (jemi_win) — 1着特化LightGBM＋Benter多項ロジット校正＋動的計画法傾斜配分
        </span>
        <span className="mono">
          最終生成: {prediction?.generated_at_jst ?? '—'} / 標準上限 3,200円 (1,000〜20,000円可変)
        </span>
      </footer>
    </div>
  )
}

export default App
