import { BarChart3, Compass, Layers, RefreshCw, Wallet } from 'lucide-react'
import type { TabKey, Win5PredictionData } from '../types/win5'
import { formatManYen, PHASE_LABELS } from '../lib/format'

interface HeaderProps {
  activeTab: TabKey
  onSelectTab: (tab: TabKey) => void
  prediction: Win5PredictionData | null
  isRefreshing?: boolean
  onRefresh?: () => void
}

const TABS: Array<{ key: TabKey; label: string; icon: typeof Compass }> = [
  { key: 'command', label: '① WIN5司令室', icon: Compass },
  { key: 'detail', label: '② レース別・勝ち切り分析', icon: Layers },
  { key: 'backtest', label: '③ バックテスト & モデル監査', icon: BarChart3 },
  { key: 'live', label: '④ 実戦成績・収支管理', icon: Wallet },
]

export function Header({
  activeTab,
  onSelectTab,
  prediction,
  isRefreshing = false,
  onRefresh,
}: HeaderProps) {
  return (
    <header className="site-header">
      <div className="header-inner">
        <div className="header-top">
          <div className="brand-group">
            <h1 className="brand-title">
              <span className="brand-mark">W5</span>
              ジェミWIN
            </h1>
            <span className="brand-sub">JRA WIN5専用 1着特化AI＆傾斜配分オプティマイザ</span>
          </div>

          {prediction && (
            <div className="header-meta">
              <span className="meta-chip mono" id="header-event-date">
                {prediction.event_date}
                {prediction.first_leg_post_time ? ` / WIN1 ${prediction.first_leg_post_time}` : ''}
              </span>
              <span className="meta-chip">
                {PHASE_LABELS[prediction.phase] ?? prediction.phase}
                {prediction.draw_confirmed === false ? '（枠順確定前・暫定）' : ''}
              </span>
              {prediction.odds_status === 'unavailable' ? (
                <span className="meta-chip carryover">オッズ取得待ち</span>
              ) : prediction.odds_updated_at_jst ? (
                <span className="meta-chip mono" title="netkeiba公式オッズ取得時刻">
                  オッズ {prediction.odds_updated_at_jst.slice(5, 16)}
                </span>
              ) : null}
              <span className="meta-chip mono">Ver.2.1</span>
              {prediction.carry_over_in_yen > 0 && (
                <span className="meta-chip carryover mono">
                  CO {formatManYen(prediction.carry_over_in_yen)}
                </span>
              )}
              {onRefresh && (
                <button
                  id="btn-refresh-latest"
                  type="button"
                  className="meta-chip meta-refresh-btn"
                  onClick={onRefresh}
                  disabled={isRefreshing}
                  title="キャッシュを無視して最新予想JSONを再取得"
                >
                  <RefreshCw size={12} className={isRefreshing ? 'spin' : ''} />
                  <span>{isRefreshing ? '読込中' : '最新読込'}</span>
                </button>
              )}
            </div>
          )}
        </div>

        <nav className="tab-nav" aria-label="メインナビゲーション">
          {TABS.map(({ key, label, icon: Icon }) => (
            <button
              key={key}
              id={`tab-btn-${key}`}
              type="button"
              className={`tab-btn ${activeTab === key ? 'active' : ''}`}
              onClick={() => onSelectTab(key)}
              aria-current={activeTab === key ? 'page' : undefined}
            >
              <Icon size={15} />
              <span>{label}</span>
            </button>
          ))}
        </nav>
      </div>
    </header>
  )
}
