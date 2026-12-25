export function formatYen(value: number): string {
  return `${Math.round(value).toLocaleString('ja-JP')}円`
}

export function formatManYen(value: number): string {
  if (value >= 100_000_000) {
    return `${(value / 100_000_000).toFixed(2)}億円`
  }
  if (value >= 10_000) {
    return `${(value / 10_000).toFixed(1)}万円`
  }
  return formatYen(value)
}

export function formatSignedYen(value: number): string {
  const rounded = Math.round(value)
  const prefix = rounded > 0 ? '+' : ''
  return `${prefix}${rounded.toLocaleString('ja-JP')}円`
}

export function formatPct(ratio: number, digits = 1): string {
  return `${(ratio * 100).toFixed(digits)}%`
}

export function formatOdds(odds: number): string {
  return odds >= 100 ? odds.toFixed(0) : odds.toFixed(1)
}

export function formatOverlay(ov: number): string {
  return `${ov.toFixed(2)}×`
}

export function getTodayJstIso(): string {
  return new Intl.DateTimeFormat('en-CA', {
    timeZone: 'Asia/Tokyo',
    year: 'numeric',
    month: '2-digit',
    day: '2-digit',
  }).format(new Date())
}

export const PHASE_LABELS: Record<string, string> = {
  friday_initial: '金曜夕・枠順確定初期予想',
  saturday_preview: '土曜夜・前日予想',
  sunday_final: '日曜直前・最終フォーメーション',
  sunday_result: '日曜夜・公式結果反映済',
}

export const STRATEGY_LABELS: Record<string, string> = {
  balance: 'バランス最適化',
  solid: '堅実・的中優先',
  high_payout: '高配当・一撃狙い',
  uniform: '均等買い (2×2×2×2×2)',
}
