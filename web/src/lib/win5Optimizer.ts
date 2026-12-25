import type {
  HorseConstraintMap,
  OptimizedPlanResult,
  RunnerData,
  StrategyKey,
  Win5LegData,
} from '../types/win5'

const WIN5_UNIT_YEN = 100
const WIN5_PAYOUT_RATE = 0.7
const WIN5_MAX_PAYOUT_YEN = 600_000_000
const MAX_PICKS_PER_LEG = 8

export const STRATEGY_META: Record<StrategyKey, { name_jp: string; description: string }> = {
  balance: {
    name_jp: 'バランス最適化',
    description: '的中確率と期待値（EV）を両立。混戦度に応じて1〜5頭に傾斜配分。',
  },
  solid: {
    name_jp: '堅実・的中優先',
    description: '鉄板レースの1頭一点突破を積極活用し、指定予算内の5/5的中率を最大化。',
  },
  high_payout: {
    name_jp: '高配当・一撃狙い',
    description: 'オーバーレイ上位の勝ち切り穴馬を混ぜてWIN5期待値（EV）を最大化（キャリーオーバー時推奨）。',
  },
}

const OVERLAY_SHRINKAGE_K = 0.55
const OVERLAY_SHRUNK_MIN = 0.5
const OVERLAY_SHRUNK_MAX = 2.5

function clamp(v: number, lo: number, hi: number): number {
  return Math.max(lo, Math.min(hi, v))
}

export function shrinkOverlayRatio(
  rawOv: number,
  k = OVERLAY_SHRINKAGE_K,
  lo = OVERLAY_SHRUNK_MIN,
  hi = OVERLAY_SHRUNK_MAX,
): number {
  return clamp(1.0 + k * (rawOv - 1.0), lo, hi)
}

export function estimateComboPayout(
  marketShareProd: number,
  totalTickets: number,
  carryOverInYen: number,
): number {
  const nT = Math.max(1, Math.round(totalTickets))
  const pool = WIN5_PAYOUT_RATE * WIN5_UNIT_YEN * nT + Math.max(0, carryOverInYen)
  const lam = Math.max(0, nT * Math.max(1e-12, marketShareProd))
  let invExpectedWinners: number
  if (lam < 1e-7) {
    invExpectedWinners = 1.0
  } else if (lam > 50.0) {
    invExpectedWinners = 1.0 / lam
  } else {
    invExpectedWinners = (1.0 - Math.exp(-lam)) / lam
  }
  const capped = Math.min(WIN5_MAX_PAYOUT_YEN, pool * invExpectedWinners)
  return Math.max(WIN5_UNIT_YEN, Math.floor(capped / 10) * 10)
}

function rankRunnersForStrategy(
  runners: RunnerData[],
  strategy: StrategyKey,
  locked: Set<number>,
  excluded: Set<number>,
): RunnerData[] {
  const activeRunners = runners.filter((r) => !r.is_scratched)
  let eligible = activeRunners.filter((r) => !excluded.has(r.horse_no))
  if (eligible.length === 0) {
    eligible = [...activeRunners]
  }

  const scoreFn = (r: RunnerData): number => {
    const p = Math.max(1e-6, r.win_prob)
    const q = Math.max(1e-6, r.market_prob)
    const ovShrunk = shrinkOverlayRatio(p / q)
    if (strategy === 'solid') {
      return p
    }
    if (strategy === 'balance') {
      return p * Math.pow(ovShrunk, 0.85)
    }
    const viability = p >= 0.03 ? 1.0 : 0.2
    const midPayoutBoost = q >= 0.04 && q <= 0.22 && ovShrunk >= 1.0 ? 1.15 : 1.0
    return viability * midPayoutBoost * Math.pow(p, 0.55) * Math.pow(ovShrunk, 2.2)
  }

  // Deterministic tie-break: (score desc, win_prob desc, horse_no asc)
  const cmp = (a: RunnerData, b: RunnerData): number => {
    const sa = scoreFn(a)
    const sb = scoreFn(b)
    if (sb !== sa) return sb - sa
    if (b.win_prob !== a.win_prob) return b.win_prob - a.win_prob
    return a.horse_no - b.horse_no
  }

  const lockedList = eligible.filter((r) => locked.has(r.horse_no)).sort(cmp)
  const freeList = eligible.filter((r) => !locked.has(r.horse_no)).sort(cmp)
  return [...lockedList, ...freeList]
}

function legMarginalUtility(
  subset: RunnerData[],
  strategy: StrategyKey,
  carryOverInYen: number,
): number {
  const pSum = Math.max(
    1e-9,
    subset.reduce((acc, r) => acc + r.win_prob, 0),
  )
  if (strategy === 'solid') {
    return Math.log(pSum)
  }

  const ovPower = Math.max(
    1e-9,
    subset.reduce((acc, r) => {
      const ovShrunk = shrinkOverlayRatio(r.win_prob / Math.max(1e-6, r.market_prob))
      return acc + r.win_prob * Math.pow(ovShrunk, 1.4)
    }, 0),
  )

  if (strategy === 'balance') {
    return 0.6 * Math.log(pSum) + 0.4 * Math.log(ovPower)
  }

  const coBoost = carryOverInYen > 0 ? 0.1 : 0.0
  const ovW = 0.7 + coBoost
  return (1.0 - ovW) * Math.log(pSum) + ovW * Math.log(ovPower)
}

function evaluateSelectedPicks(
  selectedByLeg: RunnerData[][],
  totalTickets: number,
  carryOverInYen: number,
): {
  hitProb: number
  expectedReturnYen: number
  evRatio: number
  minPay: number
  medPay: number
  maxPay: number
  avgOv: number
  numTickets: number
  costYen: number
} {
  const shape = selectedByLeg.map((l) => l.length)
  const numTickets = shape.reduce((a, b) => a * b, 1)
  const costYen = numTickets * WIN5_UNIT_YEN

  const hitProb = selectedByLeg.reduce(
    (prod, leg) => prod * leg.reduce((s, r) => s + r.win_prob, 0),
    1.0,
  )

  if (numTickets <= 0) {
    return {
      hitProb: 0,
      expectedReturnYen: 0,
      evRatio: 0,
      minPay: 0,
      medPay: 0,
      maxPay: 0,
      avgOv: 0,
      numTickets: 0,
      costYen: 0,
    }
  }

  // Exact enumeration across all combinations (for budgets up to 20,000 yen = 200 tickets, < 0.3ms!)
  if (numTickets <= 4000) {
    const payouts: number[] = []
    let expReturn = 0
    let ovSum = 0

    const [l0, l1, l2, l3, l4] = selectedByLeg
    const ovShrunkLegs = selectedByLeg.map((leg) =>
      leg.map((r) => shrinkOverlayRatio(r.win_prob / Math.max(1e-6, r.market_prob))),
    )
    for (let i0 = 0; i0 < l0.length; i0++) {
      const q0 = Math.max(1e-6, l0[i0].market_prob)
      const o0 = ovShrunkLegs[0][i0]
      for (let i1 = 0; i1 < l1.length; i1++) {
        const q01 = q0 * Math.max(1e-6, l1[i1].market_prob)
        const o01 = o0 * ovShrunkLegs[1][i1]
        for (let i2 = 0; i2 < l2.length; i2++) {
          const q012 = q01 * Math.max(1e-6, l2[i2].market_prob)
          const o012 = o01 * ovShrunkLegs[2][i2]
          for (let i3 = 0; i3 < l3.length; i3++) {
            const q0123 = q012 * Math.max(1e-6, l3[i3].market_prob)
            const o0123 = o012 * ovShrunkLegs[3][i3]
            for (let i4 = 0; i4 < l4.length; i4++) {
              const q = q0123 * Math.max(1e-6, l4[i4].market_prob)
              const ovProd = o0123 * ovShrunkLegs[4][i4]
              const pEff = q * ovProd
              const pay = estimateComboPayout(q, totalTickets, carryOverInYen)
              payouts.push(pay)
              expReturn += pEff * pay
              ovSum += ovProd
            }
          }
        }
      }
    }

    payouts.sort((a, b) => a - b)
    const mid = Math.floor(payouts.length / 2)
    const medPay = payouts.length % 2 === 1 ? payouts[mid] : 0.5 * (payouts[mid - 1] + payouts[mid])

    return {
      hitProb,
      expectedReturnYen: expReturn,
      evRatio: costYen > 0 ? expReturn / costYen : 0,
      minPay: payouts[0],
      medPay,
      maxPay: payouts[payouts.length - 1],
      avgOv: ovSum / payouts.length,
      numTickets,
      costYen,
    }
  }

  // Analytic fallback if user manually locks >4,000 tickets
  const qMinProd = selectedByLeg.reduce(
    (prod, leg) => prod * Math.min(...leg.map((r) => Math.max(1e-6, r.market_prob))),
    1.0,
  )
  const qMaxProd = selectedByLeg.reduce(
    (prod, leg) => prod * Math.max(...leg.map((r) => Math.max(1e-6, r.market_prob))),
    1.0,
  )
  const avgOv = selectedByLeg.reduce(
    (prod, leg) =>
      prod *
      (leg.reduce(
        (s, r) => s + shrinkOverlayRatio(r.win_prob / Math.max(1e-6, r.market_prob)),
        0,
      ) /
        leg.length),
    1.0,
  )
  const minPay = estimateComboPayout(qMaxProd, totalTickets, carryOverInYen)
  const maxPay = estimateComboPayout(qMinProd, totalTickets, carryOverInYen)
  const medPay = Math.sqrt(minPay * maxPay)
  const poolBoost =
    1.0 + Math.max(0, carryOverInYen) / Math.max(1, WIN5_PAYOUT_RATE * WIN5_UNIT_YEN * totalTickets)
  const evRatio = WIN5_PAYOUT_RATE * poolBoost * avgOv
  return {
    hitProb,
    expectedReturnYen: evRatio * costYen,
    evRatio,
    minPay,
    medPay,
    maxPay,
    avgOv,
    numTickets,
    costYen,
  }
}

/**
 * Exact browser-side Dynamic Programming WIN5 formation optimizer.
 * Mirrors Python `jemi_win.optimizer.formation.optimize_formation_dp` 1-to-1.
 */
export function optimizeFormationDp(
  legs: Win5LegData[],
  strategy: StrategyKey,
  budgetYen: number,
  totalTickets: number,
  carryOverInYen: number,
  lockedHorses: HorseConstraintMap = {},
  excludedHorses: HorseConstraintMap = {},
): OptimizedPlanResult {
  const orderedLegs = [...legs].sort((a, b) => a.leg_no - b.leg_no)
  const maxTickets = Math.max(1, Math.floor(budgetYen / WIN5_UNIT_YEN))

  const rankedByLeg: RunnerData[][] = []
  const lockedSets: Set<number>[] = []
  const minKByLeg: number[] = []
  const maxKByLeg: number[] = []

  for (const leg of orderedLegs) {
    const locked = new Set(lockedHorses[leg.leg_no] ?? [])
    const excluded = new Set((excludedHorses[leg.leg_no] ?? []).filter((h) => !locked.has(h)))
    const ranked = rankRunnersForStrategy(leg.runners, strategy, locked, excluded)
    rankedByLeg.push(ranked)
    lockedSets.push(locked)

    const lockedInRanked = ranked.filter((r) => locked.has(r.horse_no)).length
    const minK = Math.max(1, lockedInRanked)
    const maxK = Math.min(ranked.length, Math.max(minK, MAX_PICKS_PER_LEG))
    minKByLeg.push(minK)
    maxKByLeg.push(maxK)
  }

  let minProd = minKByLeg.reduce((a, b) => a * b, 1)
  const budgetExceededByLocks = minProd > maxTickets
  const effectiveMaxTickets = Math.max(maxTickets, minProd)

  // Mirror Python chaotic-leg floor: avoid 1-horse bank on chaotic legs in balance/solid when budget permits
  if (strategy === 'balance' || strategy === 'solid') {
    const chaoticIndices = orderedLegs
      .map((leg, i) => ({
        i,
        rank: leg.chaos.rank,
        entropy: leg.chaos.normalized_entropy,
      }))
      .filter((x) => x.rank === 'chaotic' && minKByLeg[x.i] < 2 && maxKByLeg[x.i] >= 2)
      .sort((a, b) => (b.entropy !== a.entropy ? b.entropy - a.entropy : a.i - b.i))

    let curProd = minProd
    for (const item of chaoticIndices) {
      const nextProd = Math.floor(curProd / minKByLeg[item.i]) * 2
      if (nextProd <= effectiveMaxTickets) {
        minKByLeg[item.i] = 2
        curProd = nextProd
      }
    }
    minProd = curProd
  }

  const legUtils: Map<number, number>[] = rankedByLeg.map((ranked, i) => {
    const map = new Map<number, number>()
    for (let k = minKByLeg[i]; k <= maxKByLeg[i]; k++) {
      map.set(k, legMarginalUtility(ranked.slice(0, k), strategy, carryOverInYen))
    }
    return map
  })

  // Multiplicative DP over ticket product states
  let dp = new Map<number, { val: number; shape: number[] }>()
  dp.set(1, { val: 0, shape: [] })

  for (let i = 0; i < 5; i++) {
    const nextDp = new Map<number, { val: number; shape: number[] }>()
    const uMap = legUtils[i]
    const remMin = minKByLeg.slice(i + 1).reduce((a, b) => a * b, 1)

    for (const [prevProd, state] of dp.entries()) {
      for (const [k, uVal] of uMap.entries()) {
        const newProd = prevProd * k
        if (newProd * remMin > effectiveMaxTickets) continue
        const candVal = state.val + uVal
        const existing = nextDp.get(newProd)
        if (!existing || candVal > existing.val) {
          nextDp.set(newProd, { val: candVal, shape: [...state.shape, k] })
        }
      }
    }
    dp = nextDp
  }

  let bestShape: number[] = [...minKByLeg]
  if (dp.size > 0) {
    if (strategy === 'high_payout') {
      const minSensible = Math.min(
        effectiveMaxTickets,
        Math.max(minProd, Math.floor(effectiveMaxTickets * 0.45)),
      )
      let candidates = Array.from(dp.entries())
        .filter(([prod]) => prod >= minSensible)
        .map(([prod, st]) => ({
          key: st.val - 0.15 * Math.log(Math.max(1, prod)),
          shape: st.shape,
        }))
      if (candidates.length === 0) {
        candidates = Array.from(dp.values()).map((st) => ({ key: st.val, shape: st.shape }))
      }
      candidates.sort((a, b) => b.key - a.key)
      const topCands = candidates.slice(0, 25)
      let bestScore = -1e18
      for (const c of topCands) {
        const picks = c.shape.map((k, idx) => rankedByLeg[idx].slice(0, k))
        const ev = evaluateSelectedPicks(picks, totalTickets, carryOverInYen)
        const score = ev.evRatio * Math.pow(Math.max(1e-6, ev.hitProb), 0.2)
        if (score > bestScore) {
          bestScore = score
          bestShape = c.shape
        }
      }
    } else {
      let bestVal = -1e18
      for (const st of dp.values()) {
        if (st.val > bestVal) {
          bestVal = st.val
          bestShape = st.shape
        }
      }
    }
  }

  const selectedRunners = bestShape.map((k, idx) => rankedByLeg[idx].slice(0, k))
  const evalRes = evaluateSelectedPicks(selectedRunners, totalTickets, carryOverInYen)
  const meta = STRATEGY_META[strategy]

  return {
    strategy,
    name_jp: meta.name_jp,
    description: meta.description,
    budget_yen: budgetYen,
    shape: [bestShape[0], bestShape[1], bestShape[2], bestShape[3], bestShape[4]],
    shape_str: bestShape.join('×'),
    num_tickets: evalRes.numTickets,
    cost_yen: evalRes.costYen,
    hit_prob: evalRes.hitProb,
    expected_return_yen: evalRes.expectedReturnYen,
    ev_ratio: evalRes.evRatio,
    min_est_payout_yen: evalRes.minPay,
    median_est_payout_yen: evalRes.medPay,
    max_est_payout_yen: evalRes.maxPay,
    avg_overlay_prod: evalRes.avgOv,
    budget_exceeded_by_locks: budgetExceededByLocks,
    legs: orderedLegs.map((leg, i) => ({
      leg_no: leg.leg_no,
      pick_count: bestShape[i],
      horse_nos: selectedRunners[i].map((r) => r.horse_no),
      picks: selectedRunners[i],
      locked_nos: Array.from(lockedSets[i]),
    })),
  }
}

export function generateAllPlansClient(
  legs: Win5LegData[],
  budgetYen: number,
  totalTickets: number,
  carryOverInYen: number,
  lockedHorses: HorseConstraintMap = {},
  excludedHorses: HorseConstraintMap = {},
): Record<StrategyKey, OptimizedPlanResult> {
  return {
    balance: optimizeFormationDp(
      legs,
      'balance',
      budgetYen,
      totalTickets,
      carryOverInYen,
      lockedHorses,
      excludedHorses,
    ),
    solid: optimizeFormationDp(
      legs,
      'solid',
      budgetYen,
      totalTickets,
      carryOverInYen,
      lockedHorses,
      excludedHorses,
    ),
    high_payout: optimizeFormationDp(
      legs,
      'high_payout',
      budgetYen,
      totalTickets,
      carryOverInYen,
      lockedHorses,
      excludedHorses,
    ),
  }
}
