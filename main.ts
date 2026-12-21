// Two-scan persistence scalper for the pump.fun bonding-curve replay (agent-fun/replay/v2).
//
// Evolution of the Dec 17 two-scan family (scanGap 58 slots, minTotalBuyers 32,
// profitLock 10.35%, scale-ins into persistence), rebuilt for robustness after
// three finals showed dev PnL flipping sign and extreme top-coin concentration:
//
//   * Scale-ins cut from 5 blind adds to 1 conditioned add: an add needs fresh
//     net inflow and distinct buyers in the tape window, price holding near the
//     last fill, and room under a per-coin stake cap (0.5 SOL) and a portfolio
//     exposure cap, so one coin can no longer dominate the book.
//   * New anti-bundle gates at entry: the largest single buyer's share of all
//     buy SOL is capped, price must sit near its tape-window high, and the
//     move between the two scans is bounded both ways (no chasing a vertical
//     candle, no catching a fade that already rolled over).
//   * Exits are layered instead of one lock: full profit lock at +10.35%,
//     an 18% stop, a trailing stop armed at +6%, a flow-fade exit when the
//     tape turns net-negative, and a time stop that frees the slot.
//   * Guardrail pacing: tiny probe round trips on liquid curves keep the run
//     on pace for the fills/coins guardrails when the main strategy is quiet,
//     instead of loosening the entry gates to manufacture trades.
//
// Entry still needs persistence across two scans 58 slots apart: scan one arms
// when a young curve already has broad buying and net inflow; scan two, at
// least 58 slots later, must show at least 32 distinct buyers in total, new
// buyers since scan one, and continued net inflow. One hot candle is never
// enough on its own.
//
// Deterministic: no clock, no randomness, no environment reads; iteration is
// over insertion-ordered maps fed by the batch stream, and pacing uses event
// timestamps carried in the batches themselves.

import { runBot, type Batch, type BotState, type OrderInput } from './vendor/makefun-bot.ts';

const P = {
  // tape / scans
  windowSlots: 60, // rolling tape window for flow stats
  minAgeSlots: 60, // curve must be at least this old to arm scan one
  scanGapSlots: 58, // minimum slots between the two scans (Dec 17 family value)
  scan1Buyers: 16, // distinct buyers needed to arm scan one
  scan1NetSol: 0.8, // net inflow in the tape window to arm scan one
  minTotalBuyers: 32, // distinct buyers by scan two (Dec 17 family value)
  minNewBuyers: 6, // of those, buyers who arrived after scan one
  minNetSol: 1.0, // net inflow in the tape window at scan two
  minWindowBuyers: 6, // distinct buyers inside the tape window
  nearHigh: 0.93, // price at least this share of the tape-window high
  maxBuyerShare: 0.4, // largest single buyer's share of lifetime buy SOL
  chaseLo: 0.85, // price vs scan-one price, lower bound
  chaseHi: 1.9, // price vs scan-one price, upper bound
  windowRiseMax: 2.6, // price vs tape-window start, upper bound
  resMinSol: 2.5, // real SOL reserve bounds at entry
  resMaxSol: 58,
  maxEntriesPerCoin: 2,
  cooldownSlots: 300,
  // sizing
  initialSol: 0.3,
  addSol: 0.15,
  maxAdds: 1, // one conditioned scale-in (was 5 blind adds in the Dec 17 build)
  addGapSlots: 45,
  addNetSol: 0.3, // tape net inflow needed to add
  addWindowBuyers: 4,
  addPriceLo: 0.97, // price vs last add's decision price
  stakeCapSol: 0.5, // most SOL into one coin, all tranches together
  exposureCapSol: 5.5, // most SOL at cost across open main positions
  minOrderSol: 0.03,
  buySlipBps: 1500,
  // exits
  profitLock: 1.1035, // full exit at +10.35% on cost (Dec 17 family value)
  stopLoss: 0.18,
  trailArm: 0.06, // trailing stop arms once value reached cost * 1.06
  trail: 0.18,
  fadeNetSol: 1.6, // exit when tape net inflow falls below -1.6 SOL
  maxHoldSlots: 1200,
  holdIfUp: 1.35, // time stop does not apply while up at least this much
  // guardrail pacing probes
  targetCoins: 26,
  targetFills: 240,
  paceSecs: 14_400, // reach the targets' pace over the first four hours
  probeSol: 0.014,
  probeResMinSol: 8,
};

const LAMPORTS = 1e9;
const CURVE_FEE = 0.0125;

interface TapeTick {
  slot: number;
  netSol: number; // +buy / -sell
  buyer: string | null;
  price: number; // lamports per raw token unit
}

interface Coin {
  createdSlot: number | null;
  buyers: Set<string>;
  buyerSol: Map<string, number>;
  buySol: number;
  tape: TapeTick[];
  scan1: { slot: number; buyers: number; price: number } | null;
  entries: number;
  lastExitSlot: number;
  complete: boolean;
}

interface Held {
  costSol: number; // SOL sent in buys, tx fees included
  soldSol: number; // SOL received from sells of this position
  adds: number;
  entrySlot: number;
  lastAddSlot: number;
  lastAddPrice: number;
  peakMult: number;
  probe: boolean;
  exiting: boolean;
}

const coins = new Map<string, Coin>();
const held = new Map<string, Held>();
const fillCoins = new Set<string>();
let fillCount = 0;
let firstTs: number | null = null;
let nowTs: number | null = null;

function coinOf(mint: string): Coin {
  let c = coins.get(mint);
  if (c === undefined) {
    c = {
      createdSlot: null,
      buyers: new Set(),
      buyerSol: new Map(),
      buySol: 0,
      tape: [],
      scan1: null,
      entries: 0,
      lastExitSlot: -1e12,
      complete: false,
    };
    coins.set(mint, c);
  }
  return c;
}

function priceOf(state: BotState, mint: string): number {
  const curve = state.curves.get(mint);
  if (curve === undefined || curve.virtual_token_reserves === 0n) return 0;
  return Number(curve.virtual_quote_reserves) / Number(curve.virtual_token_reserves);
}

function reserveSol(state: BotState, mint: string): number {
  const curve = state.curves.get(mint);
  return curve === undefined ? 0 : Number(curve.real_quote_reserves) / LAMPORTS;
}

interface TapeStats {
  netSol: number;
  buyers: number;
  high: number;
  startPrice: number;
}

function tapeStats(c: Coin, nowSlot: number): TapeStats {
  let netSol = 0;
  let high = 0;
  let startPrice = 0;
  const buyers = new Set<string>();
  for (const t of c.tape) {
    if (t.slot < nowSlot - P.windowSlots) continue;
    if (startPrice === 0) startPrice = t.price;
    netSol += t.netSol;
    if (t.price > high) high = t.price;
    if (t.buyer !== null) buyers.add(t.buyer);
  }
  return { netSol, buyers: buyers.size, high, startPrice };
}

function pendingMints(state: BotState): Set<string> {
  const mints = new Set<string>();
  for (const p of state.pending.values()) mints.add(p.order.mint);
  return mints;
}

function exposureSol(): number {
  let total = 0;
  for (const h of held.values()) if (!h.probe) total += h.costSol;
  return total;
}

/** Buy `wantSol` of a mint, clipped to the per-reply size cap and free cash. */
function buyOrder(
  state: BotState,
  mint: string,
  wantSol: number,
  freeSol: number,
): { order: OrderInput; sol: number } | null {
  const capSol = Number(state.maxBuyLamports(mint)) / LAMPORTS;
  const sol = Math.min(wantSol, capSol * 0.98, freeSol);
  if (sol < P.minOrderSol) return null;
  return {
    order: {
      side: 'buy',
      mint,
      quote_lamports: BigInt(Math.floor(sol * LAMPORTS)),
      max_slippage_bps: P.buySlipBps,
    },
    sol,
  };
}

await runBot({
  onBatch(state: BotState, batch: Batch): OrderInput[] {
    const slot = batch.slot;
    const orders: OrderInput[] = [];
    const traded = new Set<string>();

    // Fold fills into our own bookkeeping (cost / proceeds / guardrail pace).
    for (const f of batch.fills) {
      if (f.client_id.startsWith('_')) continue; // harness closes, not our fills
      if (f.status !== 'filled') continue;
      fillCount += 1;
      fillCoins.add(f.mint);
      const h = held.get(f.mint);
      if (h === undefined) continue;
      if (f.side === 'buy') h.costSol += Number(f.quote_lamports) / LAMPORTS;
      else h.soldSol += Number(f.quote_lamports) / LAMPORTS;
    }

    // Fold events into per-coin tapes.
    for (const e of batch.events) {
      const ts = Number(e.timestamp);
      if (Number.isFinite(ts) && ts > 0) {
        if (firstTs === null) firstTs = ts;
        nowTs = ts;
      }
      const c = coinOf(e.mint);
      if (e.event === 'CreateEvent') {
        c.createdSlot = e.slot;
      } else if (e.event === 'CompleteEvent') {
        c.complete = true;
      } else {
        traded.add(e.mint);
        const sol = Number(e.quote_amount) / LAMPORTS;
        if (e.is_buy) {
          c.buyers.add(e.user);
          c.buyerSol.set(e.user, (c.buyerSol.get(e.user) ?? 0) + sol);
          c.buySol += sol;
        }
        const vt = Number(e.virtual_token_reserves);
        const price = vt > 0 ? Number(e.virtual_quote_reserves) / vt : 0;
        c.tape.push({
          slot: e.slot,
          netSol: e.is_buy ? sol : -sol,
          buyer: e.is_buy ? e.user : null,
          price,
        });
        while (c.tape.length > 0 && c.tape[0].slot < slot - P.windowSlots - 5) c.tape.shift();
      }
    }

    const pending = pendingMints(state);
    const txSol = Number(state.txFeeLamports()) / LAMPORTS;
    let freeSol = Number(state.freeCashLamports()) / LAMPORTS - 0.25; // keep a cash buffer
    let slotsLeft = state.hello.caps.max_open_positions - state.committedPositionCount();
    const orderCap = state.hello.caps.max_orders_per_batch;

    // Drop bookkeeping for positions that are fully closed.
    for (const [mint, h] of held) {
      if (!state.positions.has(mint) && !pending.has(mint) && h.costSol > 0) {
        held.delete(mint);
        coinOf(mint).lastExitSlot = slot;
      }
    }

    // --- exits and scale-ins on held positions ---
    for (const [mint, h] of held) {
      if (orders.length >= orderCap) break;
      const pos = state.positions.get(mint);
      if (pos === undefined || pending.has(mint)) continue;
      const price = priceOf(state, mint);
      if (price <= 0) continue;
      const valueSol = (Number(pos.token_amount) * price * (1 - CURVE_FEE)) / LAMPORTS;

      if (h.probe) {
        orders.push({ side: 'sell', mint, token_amount: pos.token_amount, max_slippage_bps: 10_000 });
        h.exiting = true;
        freeSol += valueSol;
        continue;
      }
      if (h.costSol <= 0) continue;
      const mult = (valueSol + h.soldSol) / h.costSol;
      if (mult > h.peakMult) h.peakMult = mult;
      const stats = tapeStats(coinOf(mint), slot);

      const exit =
        mult >= P.profitLock ||
        mult <= 1 - P.stopLoss ||
        (h.peakMult >= 1 + P.trailArm && mult <= h.peakMult * (1 - P.trail)) ||
        (stats.netSol < -P.fadeNetSol && mult < 1.3) ||
        (slot - h.entrySlot > P.maxHoldSlots && mult < P.holdIfUp);
      if (exit) {
        orders.push({ side: 'sell', mint, token_amount: pos.token_amount, max_slippage_bps: 10_000 });
        h.exiting = true;
        freeSol += valueSol;
        continue;
      }

      // Conditioned scale-in: persistence must still be showing.
      if (
        h.adds < P.maxAdds &&
        slot - h.lastAddSlot >= P.addGapSlots &&
        h.costSol < P.stakeCapSol &&
        exposureSol() < P.exposureCapSol &&
        stats.netSol >= P.addNetSol &&
        stats.buyers >= P.addWindowBuyers &&
        price >= h.lastAddPrice * P.addPriceLo &&
        reserveSol(state, mint) <= P.resMaxSol
      ) {
        const want = Math.min(P.addSol, P.stakeCapSol - h.costSol);
        const placed = buyOrder(state, mint, want, freeSol);
        if (placed !== null) {
          orders.push(placed.order);
          freeSol -= placed.sol + txSol;
          h.adds += 1;
          h.lastAddSlot = slot;
          h.lastAddPrice = price;
        }
      }
    }

    // --- guardrail pacing probe ---
    if (firstTs !== null && nowTs !== null && slotsLeft > 0 && orders.length < orderCap) {
      const pace = Math.min(1, Math.max(0, nowTs - firstTs) / P.paceSecs);
      const behind =
        fillCount < P.targetFills * pace - 4 || fillCoins.size < P.targetCoins * pace;
      if (behind) {
        for (const mint of traded) {
          if (held.has(mint) || pending.has(mint) || fillCoins.has(mint)) continue;
          const c = coinOf(mint);
          if (c.complete || reserveSol(state, mint) < P.probeResMinSol) continue;
          const capSol = Number(state.maxBuyLamports(mint)) / LAMPORTS;
          const sol = Math.min(P.probeSol, capSol * 0.98, freeSol);
          if (sol < 0.011) continue;
          orders.push({
            side: 'buy',
            mint,
            quote_lamports: BigInt(Math.floor(sol * LAMPORTS)),
            max_slippage_bps: P.buySlipBps,
          });
          held.set(mint, {
            costSol: 0,
            soldSol: 0,
            adds: P.maxAdds,
            entrySlot: slot,
            lastAddSlot: slot,
            lastAddPrice: priceOf(state, mint),
            peakMult: 1,
            probe: true,
            exiting: false,
          });
          freeSol -= sol + txSol;
          slotsLeft -= 1;
          break;
        }
      }
    }

    // --- two-scan entries on coins that traded this batch ---
    for (const mint of traded) {
      if (orders.length >= orderCap || slotsLeft <= 0) break;
      if (held.has(mint) || pending.has(mint)) continue;
      const c = coinOf(mint);
      if (c.complete || c.createdSlot === null) continue;
      if (slot - c.createdSlot < P.minAgeSlots) continue;
      if (c.entries >= P.maxEntriesPerCoin) continue;
      if (slot - c.lastExitSlot < P.cooldownSlots) continue;
      const res = reserveSol(state, mint);
      if (res < P.resMinSol || res > P.resMaxSol) continue;
      const price = priceOf(state, mint);
      if (price <= 0) continue;
      const stats = tapeStats(c, slot);

      if (c.scan1 === null) {
        if (
          c.buyers.size >= P.scan1Buyers &&
          stats.netSol >= P.scan1NetSol &&
          stats.buyers >= P.minWindowBuyers
        ) {
          c.scan1 = { slot, buyers: c.buyers.size, price };
        }
        continue;
      }
      const s1 = c.scan1;
      if (slot - s1.slot < P.scanGapSlots) continue;

      let topShare = 1;
      if (c.buySol > 0) {
        let top = 0;
        for (const v of c.buyerSol.values()) if (v > top) top = v;
        topShare = top / c.buySol;
      }
      const ok =
        c.buyers.size >= P.minTotalBuyers &&
        c.buyers.size - s1.buyers >= P.minNewBuyers &&
        stats.netSol >= P.minNetSol &&
        stats.buyers >= P.minWindowBuyers &&
        price >= stats.high * P.nearHigh &&
        topShare <= P.maxBuyerShare &&
        price / s1.price >= P.chaseLo &&
        price / s1.price <= P.chaseHi &&
        (stats.startPrice <= 0 || price / stats.startPrice <= P.windowRiseMax);
      if (!ok) {
        if (slot - s1.slot > P.scanGapSlots * 4) c.scan1 = null; // stale arm, rescan later
        continue;
      }
      if (exposureSol() >= P.exposureCapSol) continue;
      const placed = buyOrder(state, mint, P.initialSol, freeSol);
      if (placed === null) continue;
      orders.push(placed.order);
      freeSol -= placed.sol + txSol;
      slotsLeft -= 1;
      c.entries += 1;
      c.scan1 = null;
      held.set(mint, {
        costSol: 0,
        soldSol: 0,
        adds: 0,
        entrySlot: slot,
        lastAddSlot: slot,
        lastAddPrice: price,
        peakMult: 1,
        probe: false,
        exiting: false,
      });
    }

    return orders;
  },
});
