import { useCallback, useEffect, useState } from 'react'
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

function fetchNoCacheJson<T>(url: string, cacheBustToken: number): Promise<T> {
  const sep = url.includes('?') ? '&' : '?'
  return fetch(`${url}${sep}t=${cacheBustToken}`, {
    cache: 'no-store',
    headers: {
      'Cache-Control': 'no-cache',
      Pragma: 'no-cache',
    },
  }).then((res) => {
    if (!res.ok) {
      throw new Error(`ダッシュボードJSONデータの読み込みに失敗しました (${url}: HTTP ${res.status})`)
    }
    return res.json() as Promise<T>
  })
}

export function App() {
  const [activeTab, setActiveTab] = useState<TabKey>('command')
  const [detailLegNo, setDetailLegNo] = useState<number>(1)

  const [prediction, setPrediction] = useState<Win5PredictionData | null>(null)
  const [backtest, setBacktest] = useState<BacktestReportData | null>(null)
  const [liveData, setLiveData] = useState<LivePerformanceData | null>(null)
  const [refreshSeq, setRefreshSeq] = useState<number>(0)
  const [isRefreshing, setIsRefreshing] = useState<boolean>(false)
  const [errorMsg, setErrorMsg] = useState<string | null>(null)

  // Interactive Command Room State (Default 3,200 yen = 32 tickets)
  const [budgetYen, setBudgetYen] = useState<number>(DEFAULT_BUDGET_YEN)
  const [selectedStrategy, setSelectedStrategy] = useState<StrategyKey>('balance')
  const [lockedHorses, setLockedHorses] = useState<HorseConstraintMap>({})
  const [excludedHorses, setExcludedHorses] = useState<HorseConstraintMap>({})
  const [excludeWarning, setExcludeWarning] = useState<string | null>(null)

  useEffect(() => {
    let cancelled = false
    async function loadAll() {
      try {
        const bust = Date.now()
        const [pJson, bJson, lJson] = await Promise.all([
          fetchNoCacheJson<Win5PredictionData>('./data/win5_prediction.json', bust),
          fetchNoCacheJson<BacktestReportData>('./data/backtest_report.json', bust),
          fetchNoCacheJson<LivePerformanceData>('./data/live_performance.json', bust),
        ])
        if (!cancelled) {
          setPrediction(pJson)
          setBacktest(bJson)
          setLiveData(lJson)
          setErrorMsg(null)
        }
      } catch (err) {
        if (!cancelled) {
          setErrorMsg(err instanceof Error ? err.message : 'データ取得エラー')
        }
      } finally {
        if (!cancelled) {
          setIsRefreshing(false)
        }
      }
    }
    void loadAll()
    return () => {
      cancelled = true
    }
  }, [refreshSeq])

  const handleRefresh = useCallback(() => {
    setIsRefreshing(true)
    setRefreshSeq((n) => n + 1)
  }, [])

  const handleToggleLock = (legNo: number, horseNo: number) => {
    setExcludeWarning(null)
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
    const leg = prediction?.legs.find((l) => l.leg_no === legNo)
    const activeCount = leg ? leg.runners.filter((r) => !r.is_scratched).length : 0
    const curSet = new Set(excludedHorses[legNo] ?? [])
    if (!curSet.has(horseNo) && activeCount > 0 && curSet.size + 1 >= activeCount) {
      setExcludeWarning(`WIN${legNo} は最低1頭残す必要があるため、最後の1頭は除外できません。`)
      return
    }
    setExcludeWarning(null)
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
    setExcludeWarning(null)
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
      <Header
        activeTab={activeTab}
        onSelectTab={setActiveTab}
        prediction={prediction}
        isRefreshing={isRefreshing}
        onRefresh={handleRefresh}
      />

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
                excludeWarning={excludeWarning}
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
          最終生成: {prediction?.generated_at_jst ?? '—'}
          {prediction?.odds_updated_at_jst ? ` / オッズ: ${prediction.odds_updated_at_jst}` : ''} /
          標準上限 3,200円 (1,000〜20,000円可変)
        </span>
      </footer>
    </div>
  )
}

export default App
