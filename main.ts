// Cross-sectional momentum rotation for hourly Solana bars (bars-replay/v1).
//
// Idea: every few hours, rank the seven assets by volatility-adjusted momentum
// over several lookbacks, then hold only the strongest names. A market-wide
// regime gate scales total exposure: when the median asset is falling, most
// capital sits in cash (which is how this beats a fully invested buy-and-hold
// in a down window); when the median asset rises, exposure goes near full so
// the leaders can outrun the equal-weight baseline. Position size is inverse
// to recent volatility, each name capped below the 25% weight limit, with a
// per-position stop, a trailing stop, and a portfolio drawdown brake.
//
// Deterministic: no clock, no environment, no randomness. Orders decided on
// bar k fill at bar k+1's open, so signals use closes up to bar k only.

import { runBars, type BarsState, type OrderInput } from './vendor/makefun-bars.ts';

// ---- tunables -------------------------------------------------------------
const REBALANCE_EVERY = 3; // bars between scheduled rebalances
const TOP_N = 4; // names held at once (4 x ~24% can reach full exposure)
const MAX_WEIGHT = 0.24; // per-name cap, under the 25% harness cap
const MIN_ORDER_USD = 6; // ignore dust orders (fee is 10 bps + 5 bps slip)
const TRADE_BAND = 0.025; // only trade when target differs by >2.5% of equity
const STOP_LOSS = 0.065; // exit a name down this much from average cost
const TRAIL_STOP = 0.08; // exit a name down this much from its peak close
const DD_HALVE = 0.1; // portfolio drawdown that halves exposure
const DD_EXIT = 0.16; // portfolio drawdown that exits everything
const COOLDOWN_BARS = 10; // bars to stay out after a drawdown exit
const SLIPPAGE_BPS = 400; // generous bound; modelled cost is what it is

// ---- per-symbol history ---------------------------------------------------
interface Series {
  closes: number[]; // float prices in USDC
  peakSinceEntry: number; // highest close while held (0 when flat)
}

const history = new Map<string, Series>();
let equityPeak = 0;
let cooldownUntil = -1;
let lastTargets = new Map<string, number>(); // symbol -> target weight

function seriesOf(symbol: string): Series {
  let s = history.get(symbol);
  if (!s) {
    s = { closes: [], peakSinceEntry: 0 };
    history.set(symbol, s);
  }
  return s;
}

function priceOf(state: BarsState, symbol: string): number | null {
  const bar = state.latest.get(symbol);
  const meta = state.symbols.get(symbol);
  if (!bar || !meta) return null;
  return Number(BigInt(bar.c)) / 10 ** meta.price_scale;
}

// ---- indicator helpers ----------------------------------------------------
function logReturn(closes: number[], lookback: number): number | null {
  const n = closes.length;
  if (n <= lookback) return null;
  const a = closes[n - 1 - lookback]!;
  const b = closes[n - 1]!;
  if (a <= 0 || b <= 0) return null;
  return Math.log(b / a);
}

function realizedVol(closes: number[], lookback: number): number {
  const rets: number[] = [];
  for (let i = Math.max(1, closes.length - lookback); i < closes.length; i++) {
    const a = closes[i - 1]!;
    const b = closes[i]!;
    if (a > 0 && b > 0) rets.push(Math.log(b / a));
  }
  if (rets.length < 3) return 0.01;
  const mean = rets.reduce((s, r) => s + r, 0) / rets.length;
  const variance = rets.reduce((s, r) => s + (r - mean) ** 2, 0) / rets.length;
  return Math.max(Math.sqrt(variance), 0.0015);
}

function ema(closes: number[], span: number): number | null {
  if (closes.length === 0) return null;
  const k = 2 / (span + 1);
  let value = closes[0]!;
  for (let i = 1; i < closes.length; i++) value = closes[i]! * k + value * (1 - k);
  return value;
}

function median(values: number[]): number {
  if (values.length === 0) return 0;
  const sorted = [...values].sort((a, b) => a - b);
  const mid = Math.floor(sorted.length / 2);
  return sorted.length % 2 === 1 ? sorted[mid]! : (sorted[mid - 1]! + sorted[mid]!) / 2;
}

function clamp(x: number, lo: number, hi: number): number {
  return Math.min(hi, Math.max(lo, x));
}

// ---- scoring --------------------------------------------------------------
interface Candidate {
  symbol: string;
  score: number;
  vol: number;
  mom12: number;
}

function scoreUniverse(state: BarsState): { ranked: Candidate[]; regimeMom: number } {
  const raw: Candidate[] = [];
  const moms: number[] = [];
  for (const symbol of state.symbols.keys()) {
    const { closes } = seriesOf(symbol);
    // Require a minimum history before ranking: on 3-4 bars the momentum
    // estimate is mostly noise and buys the first dip of a falling window.
    if (closes.length < 8) continue;
    const mom6 = logReturn(closes, Math.min(6, closes.length - 1)) ?? 0;
    const mom12 = logReturn(closes, Math.min(12, closes.length - 1)) ?? 0;
    const mom24 = logReturn(closes, Math.min(24, closes.length - 1)) ?? 0;
    const vol = realizedVol(closes, 24);
    const fast = ema(closes, 8);
    const slow = ema(closes, 26);
    const trend = fast !== null && slow !== null && slow > 0 ? Math.log(fast / slow) : 0;
    // Volatility-adjusted momentum: a steady climb outranks a jumpy one.
    // Note: an incumbent-hysteresis bonus was tried and removed — on the dev
    // window it kept fading names too long and cost more than the fees saved.
    const score =
      (0.45 * mom6 + 0.35 * mom12 + 0.2 * mom24) / (vol * Math.sqrt(12)) +
      0.6 * trend / Math.max(vol, 0.004);
    raw.push({ symbol, score, vol, mom12 });
    moms.push(mom12);
  }
  raw.sort((a, b) => b.score - a.score);
  return { ranked: raw, regimeMom: median(moms) };
}

// Total exposure from the market regime: the median asset's 12h momentum.
function regimeExposure(regimeMom: number, drawdown: number): number {
  let exposure: number;
  if (regimeMom > 0.012) exposure = 0.97;
  else if (regimeMom > 0.003) exposure = 0.85;
  else if (regimeMom > -0.004) exposure = 0.6;
  else if (regimeMom > -0.015) exposure = 0.35;
  else if (regimeMom > -0.03) exposure = 0.18;
  else exposure = 0.08;
  if (drawdown > DD_HALVE) exposure *= 0.5;
  return exposure;
}

// Target weights: top names with a positive score, sized by score and
// inverse volatility, capped per name, scaled to the regime exposure.
function computeTargets(ranked: Candidate[], exposure: number): Map<string, number> {
  const picks = ranked.filter((c) => c.score > 0).slice(0, TOP_N);
  const targets = new Map<string, number>();
  if (picks.length === 0 || exposure <= 0) return targets;
  const rawWeights = picks.map((c) => Math.max(c.score, 0.05) / c.vol);
  const total = rawWeights.reduce((s, w) => s + w, 0);
  picks.forEach((c, i) => {
    targets.set(c.symbol, Math.min(MAX_WEIGHT, (exposure * rawWeights[i]!) / total));
  });
  return targets;
}

// ---- order construction ---------------------------------------------------
function buildOrders(
  state: BarsState,
  targets: Map<string, number>,
  forceExit: Set<string>,
): OrderInput[] {
  const orders: OrderInput[] = [];
  const equity = Number(state.equity) / 10 ** state.hello.capital.quote_scale;
  const cash = Number(state.cash) / 10 ** state.hello.capital.quote_scale;
  if (equity <= 0) return orders;
  const minUnits = BigInt(Math.round(MIN_ORDER_USD * 10 ** state.hello.capital.quote_scale));

  // Sells first: exits, stops, and trims. (Sale proceeds cannot fund buys in
  // the same reply, so buys below are sized against cash on hand only; the
  // next rebalance tops positions up once proceeds land.)
  for (const [symbol, pos] of state.positions) {
    const value = Number(state.value(symbol, pos.qty)) / 10 ** state.hello.capital.quote_scale;
    const weight = value / equity;
    const target = targets.get(symbol) ?? 0;
    if (forceExit.has(symbol) || target === 0) {
      orders.push({ side: 'sell', symbol, qty: pos.qty, max_slippage_bps: SLIPPAGE_BPS });
    } else if (weight - target > TRADE_BAND) {
      const excessUsd = (weight - target) * equity;
      const price = priceOf(state, symbol);
      if (price !== null && price > 0) {
        const meta = state.symbols.get(symbol)!;
        const qty = BigInt(Math.floor((excessUsd / price) * 10 ** meta.qty_scale));
        if (qty > 0n && qty < pos.qty) {
          orders.push({ side: 'sell', symbol, qty, max_slippage_bps: SLIPPAGE_BPS });
        }
      }
    }
  }

  // Buys: fill underweight targets from available cash, strongest first.
  let spendable = cash * 0.985;
  const byTarget = [...targets.entries()].sort((a, b) => b[1] - a[1]);
  for (const [symbol, target] of byTarget) {
    if (forceExit.has(symbol)) continue;
    const pos = state.positions.get(symbol);
    const held = pos
      ? Number(state.value(symbol, pos.qty)) / 10 ** state.hello.capital.quote_scale
      : 0;
    const gapUsd = target * equity - held;
    if (gapUsd < MIN_ORDER_USD || gapUsd / equity < TRADE_BAND * 0.6) continue;
    const room = Number(state.weightRoom(symbol)) / 10 ** state.hello.capital.quote_scale;
    const spend = Math.min(gapUsd, room, spendable);
    if (spend < MIN_ORDER_USD) continue;
    const units = BigInt(Math.floor(spend * 10 ** state.hello.capital.quote_scale));
    if (units < minUnits) continue;
    orders.push({
      side: 'buy',
      symbol,
      notional_quote_units: units,
      max_slippage_bps: SLIPPAGE_BPS,
    });
    spendable -= spend;
  }
  return orders.slice(0, state.hello.caps.max_orders_per_bar);
}

// ---- main loop ------------------------------------------------------------
await runBars({
  onBatch(state, batch) {
    // Record this bar's closes and update trailing peaks for held names.
    for (const bar of batch.bars) {
      const price = priceOf(state, bar.symbol);
      if (price === null) continue;
      const s = seriesOf(bar.symbol);
      s.closes.push(price);
      if (s.closes.length > 200) s.closes.shift();
      if (state.positions.has(bar.symbol)) {
        s.peakSinceEntry = Math.max(s.peakSinceEntry, price);
      } else {
        s.peakSinceEntry = 0;
      }
    }
    if (state.warmingUp) return [];

    const equity = Number(state.equity) / 10 ** state.hello.capital.quote_scale;
    equityPeak = Math.max(equityPeak, equity);
    const drawdown = equityPeak > 0 ? 1 - equity / equityPeak : 0;

    // Portfolio drawdown brake: exit everything and cool down.
    if (drawdown > DD_EXIT && state.positions.size > 0) {
      cooldownUntil = state.seq + COOLDOWN_BARS;
      lastTargets = new Map();
      return buildOrders(state, new Map(), new Set(state.positions.keys()));
    }
    if (state.seq < cooldownUntil) return [];

    // Per-position stops, checked every bar.
    const forceExit = new Set<string>();
    for (const [symbol, pos] of state.positions) {
      const price = priceOf(state, symbol);
      const meta = state.symbols.get(symbol);
      if (price === null || !meta || pos.qty === 0n) continue;
      const avgCost =
        Number(pos.cost) / 10 ** state.hello.capital.quote_scale /
        (Number(pos.qty) / 10 ** meta.qty_scale);
      const s = seriesOf(symbol);
      if (avgCost > 0 && price < avgCost * (1 - STOP_LOSS)) forceExit.add(symbol);
      else if (s.peakSinceEntry > 0 && price < s.peakSinceEntry * (1 - TRAIL_STOP)) {
        forceExit.add(symbol);
      }
    }

    const isRebalance = state.seq % REBALANCE_EVERY === 0 || lastTargets.size === 0;
    if (!isRebalance && forceExit.size === 0) {
      // Between rebalances, still deploy idle cash toward standing targets
      // (sale proceeds land a bar after the sells that freed them).
      const cashWeight = equity > 0 ? Number(state.cash) / Number(state.equity) : 0;
      const targetExposure = [...lastTargets.values()].reduce((s, w) => s + w, 0);
      if (cashWeight > 0.12 && targetExposure > 0.3) {
        return buildOrders(state, lastTargets, forceExit);
      }
      return [];
    }

    const { ranked, regimeMom } = scoreUniverse(state);
    if (ranked.length === 0) return [];
    const exposure = regimeExposure(regimeMom, drawdown);
    lastTargets = computeTargets(ranked, exposure);
    return buildOrders(state, lastTargets, forceExit);
  },
});
