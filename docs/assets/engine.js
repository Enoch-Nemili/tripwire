/* Tripwire's engine, in JavaScript: the same memory, model and reasons as the Python in tripwire/.
   tests/parity.mjs checks that both give the same answers. */
const HOUR = 3600, DAY = 86400, WEEK = 7 * DAY, rad = Math.PI / 180;

export function miles(a, b, c, d) {
  return 3959 * Math.hypot((c - a) * rad, (d - b) * rad * Math.cos((a + c) / 2 * rad)); // straight-line: fine across one country
}

// Adds an item in time order, even if it arrived late.
function put(line, item) {
  let i = line.length;
  while (i && line[i - 1][0] > item[0]) i--;
  line.splice(i, 0, item);
}

const newCard = () => ({ n: 0, mean: 0, vari: 0, kinds: new Map(), recent: [], last: -1, hours: Array(24).fill(0), shops: new Set(), devices: new Map(), home: null, atHome: 0, place: null, since: 0, reports: 0, trusted: null });

export class Memory {
  constructor() { this.cards = new Map(); this.shops = new Map(); this.devices = new Map(); }
  card(id) { if (!this.cards.has(id)) this.cards.set(id, newCard()); return this.cards.get(id); }
  shop(id, t) { if (!this.shops.has(id)) this.shops.set(id, { first: t, n: 0, recent: [], reports: 0 }); return this.shops.get(id); }

  /** The 36 numbers the model sees. Looking changes nothing. */
  describe(p) {
    const c = this.cards.get(p.card) || newCard(), s = this.shops.get(p.shop) || { first: p.t, n: 0, recent: [], reports: 0 };
    const log = Math.log(p.amount + 1), usual = c.n ? c.mean : 3.4, spread = c.n > 3 ? Math.sqrt(c.vari) : 0.8, kind = (c.kinds.get(p.kind) || [0, usual])[1];
    let n10 = 0, n1 = 0, n24 = 0, n7 = 0, tiny = 0, s1 = 0, s24 = 0; const shops1 = new Set();
    for (let i = c.recent.length - 1; i >= 0; i--) {
      const [t, a, shop, small] = c.recent[i], age = p.t - t;
      if (age > WEEK) break;
      if (age < 0) continue;
      n7++;
      if (age <= DAY) { n24++; s24 += a; if (age <= HOUR) { n1++; s1 += a; tiny += small; shops1.add(shop); n10 += age <= 600; } }
    }
    const hour = Math.floor((p.t % DAY) / HOUR), near = c.hours[(hour + 23) % 24] + c.hours[hour] + c.hours[(hour + 1) % 24];
    let fromHome = 0, fromLast = 0, speed = 0, stay = 0;
    if (!p.online) {
      if (c.home) {
        fromHome = miles(c.home[0], c.home[1], p.lat, p.lon);
        if (c.trusted && p.t < c.trusted[2]) fromHome = Math.min(fromHome, miles(c.trusted[0], c.trusted[1], p.lat, p.lon));
      }
      if (c.place) {
        fromLast = miles(c.place[0], c.place[1], p.lat, p.lon);
        speed = fromLast / Math.max(Math.abs(p.t - c.place[2]) / HOUR, 0.1);
        stay = fromLast < 60 ? (p.t - c.since) / DAY : 0;
      }
    }
    let week = 0, fresh = 0, day = 0;
    for (let i = s.recent.length - 1; i >= 0; i--) {
      const [t, isNew] = s.recent[i];
      if (p.t - t > WEEK) break;
      if (t > p.t) continue;
      week++; fresh += isNew; day += p.t - t <= DAY;
    }
    const age = (p.t - s.first) / DAY, known = c.devices.has(p.device);
    return [
      p.amount, log, Math.exp(Math.min(log - usual, 6)), (log - usual) / Math.max(spread, 0.3), Math.exp(Math.min(log - kind, 6)),
      hour, +(hour < 6), c.n > 10 ? 1 - near / c.n : 0.5, +p.online,
      c.last >= 0 ? Math.max(p.t - c.last, 0) / 60 : 1e5, n10, n1, n24, n7, s1, s24, (s24 + p.amount) / Math.exp(usual), shops1.size, tiny,
      fromHome, fromLast, Math.min(speed, 5000), stay,
      +(p.online && !known), known ? (p.t - c.devices.get(p.device)) / DAY : 0, p.device ? (this.devices.get(p.device)?.size || 0) : 0,
      +!c.shops.has(p.shop), +!c.kinds.has(p.kind), c.n, age, day, week / Math.max(s.n / Math.max(age / 7, 1), 1), fresh / Math.max(week, 1),
      s.reports / (s.n + 20), s.reports, c.reports,
    ];
  }

  learn(p) {
    const c = this.card(p.card), s = this.shop(p.shop, p.t), log = Math.log(p.amount + 1), newHere = !c.shops.has(p.shop);
    c.n++;
    const w = Math.max(1 / c.n, 0.02), gap = log - c.mean; // slowly forgets, because people change
    c.mean += w * gap; c.vari = (1 - w) * (c.vari + w * gap * gap);
    const [k, m] = c.kinds.get(p.kind) || [0, 0]; c.kinds.set(p.kind, [k + 1, m + (log - m) / (k + 1)]);
    put(c.recent, [p.t, p.amount, p.shop, +(p.amount < 5)]);
    while (c.recent.at(-1)[0] - c.recent[0][0] > WEEK) c.recent.shift();
    c.last = Math.max(c.last, p.t); c.hours[Math.floor((p.t % DAY) / HOUR)]++; c.shops.add(p.shop);
    if (p.device) {
      if (!c.devices.has(p.device)) c.devices.set(p.device, p.t);
      if (!this.devices.has(p.device)) this.devices.set(p.device, new Set());
      this.devices.get(p.device).add(p.card);
    }
    if (!p.online) {
      const late = c.place && p.t < c.place[2];
      if (!late) { if (!c.place || miles(c.place[0], c.place[1], p.lat, p.lon) >= 60) c.since = p.t; c.place = [p.lat, p.lon, p.t]; }
      if (!c.home) { c.home = [p.lat, p.lon]; c.atHome = 1; }
      else if (miles(c.home[0], c.home[1], p.lat, p.lon) < 60) {
        c.atHome = Math.min(c.atHome + 1, 60);
        c.home = [c.home[0] + (p.lat - c.home[0]) / c.atHome, c.home[1] + (p.lon - c.home[1]) / c.atHome];
      } else if ((c.atHome -= 0.5) <= 0) { c.home = [p.lat, p.lon]; c.atHome = 1; }
    }
    s.n++; put(s.recent, [p.t, +newHere]);
    while (s.recent.at(-1)[0] - s.recent[0][0] > WEEK) s.recent.shift();
  }

  report(p) { if (this.shops.has(p.shop)) this.shops.get(p.shop).reports++; if (this.cards.has(p.card)) this.cards.get(p.card).reports++; }
  confirm(p) {
    const c = this.card(p.card);
    if (p.device) c.devices.set(p.device, Math.min(c.devices.get(p.device) ?? p.t, p.t - 30 * DAY));
    if (!p.online) c.trusted = [p.lat, p.lon, p.t + 10 * DAY];
  }
}

/** More than a hundred small decision trees. m = {fields, slope, shift, trees: [{f, t, l, r, v, c, w}]} */
export class Judge {
  constructor(m) { Object.assign(this, m); }
  chance(x) {
    let s = 0;
    for (const { f, t, l, r, v } of this.trees) { let i = 0; while (i >= 0) i = x[f[i]] <= t[i] ? l[i] : r[i]; s += v[~i]; }
    return 1 / (1 + Math.exp(-(this.slope * s + this.shift)));
  }

  /** How much each number pushed the answer up or down (TreeSHAP, Lundberg and others, 2018). */
  pushes(x) {
    const phi = new Float64Array(this.fields.length);
    for (const T of this.trees) if (T.f.length) shap(T, x, phi);
    return phi;
  }

  why(x, most = 3) {
    const push = this.pushes(x.map(Math.fround)), v = Object.fromEntries(this.fields.map((f, i) => [f, x[i]])), total = {};
    this.fields.forEach((f, i) => { total[TOPIC[f]] = (total[TOPIC[f]] || 0) + push[i]; });
    const out = [];
    for (const [topic, p] of Object.entries(total).sort((a, b) => b[1] - a[1])) {
      if (p <= 0.15 || out.length === most) break;
      const text = SAY[topic](v); if (text) out.push(text);
    }
    return out;
  }
}

function shap(T, x, phi) {
  const count = i => i >= 0 ? T.c[i] : T.w[~i];
  const extend = (m, zero, one, at) => {
    const d = m.length; m.push({ at, zero, one, w: d ? 0 : 1 });
    for (let i = d - 1; i >= 0; i--) { m[i + 1].w += one * m[i].w * (i + 1) / (d + 1); m[i].w = zero * m[i].w * (d - i) / (d + 1); }
  };
  const unwoundSum = (m, i) => {
    const d = m.length - 1, { one, zero } = m[i]; let next = m[d].w, total = 0;
    for (let j = d - 1; j >= 0; j--) {
      if (one) { const tmp = next * (d + 1) / ((j + 1) * one); total += tmp; next = m[j].w - tmp * zero * (d - j) / (d + 1); }
      else total += m[j].w / zero / ((d - j) / (d + 1));
    }
    return total;
  };
  const unwind = (m, i) => {
    const d = m.length - 1, { one, zero } = m[i]; let next = m[d].w;
    for (let j = d - 1; j >= 0; j--) {
      if (one) { const tmp = m[j].w; m[j].w = next * (d + 1) / ((j + 1) * one); next = tmp - m[j].w * zero * (d - j) / (d + 1); }
      else m[j].w = m[j].w * (d + 1) / (zero * (d - j));
    }
    for (let j = i; j < d; j++) { m[j].at = m[j + 1].at; m[j].zero = m[j + 1].zero; m[j].one = m[j + 1].one; }
    m.pop();
  };
  const walk = (i, path, zero, one, at) => {
    const m = path.map(o => ({ ...o })); extend(m, zero, one, at);
    if (i < 0) { for (let k = 1; k < m.length; k++) phi[m[k].at] += unwoundSum(m, k) * (m[k].one - m[k].zero) * T.v[~i]; return; }
    const f = T.f[i], hot = x[f] <= T.t[i] ? T.l[i] : T.r[i], cold = hot === T.l[i] ? T.r[i] : T.l[i];
    let z = 1, o = 1; const k = m.findIndex((e, j) => j > 0 && e.at === f);
    if (k > 0) { z = m[k].zero; o = m[k].one; unwind(m, k); }
    walk(hot, m, z * count(hot) / count(i), o, f); walk(cold, m, z * count(cold) / count(i), 0, f);
  };
  walk(0, [], 1, 1, -1);
}

export const COSTS = { fee: 15, ask: 0.5, ask_lost: 0.03, ask_beaten: 0.1, block: 20 };
export function choose(chance, amount, c = COSTS) {
  const loss = chance * (amount + c.fee), honest = 1 - chance;
  const cost = [loss, c.ask + c.ask_beaten * loss + c.ask_lost * honest * c.block, honest * c.block];
  return ["approve", "ask", "block"][cost.indexOf(Math.min(...cost))];
}

/** The live system for one payment. */
export function decide(memory, judge, p) {
  const x = memory.describe(p), chance = judge.chance(x.map(Math.fround)), shopReports = x[34];
  let action = choose(chance, p.amount), reasons = [];
  if (action === "approve" && shopReports >= 3 && x[33] > 0.05) { action = "ask"; reasons = [`${shopReports} customers have reported fraud at this shop, so every payment there is being checked.`]; }
  if (action !== "approve" && !reasons.length) reasons = judge.why(x);
  if (action !== "approve" && !reasons.length) reasons = ["Several small signs together, none of them strong alone."];
  return { action, chance, reasons, x };
}

const TOPIC = Object.fromEntries(Object.entries({
  size: "amount log_amount times_usual above_usual times_usual_here", burst_money: "spent_24h_ratio spent_1h spent_24h", time: "hour night unusual_hour", how: "online",
  burst: "minutes_since_last paid_10m paid_1h paid_24h paid_7d shops_1h", tiny: "tiny_1h", place: "miles_from_home miles_from_last days_in_area", speed: "speed",
  device: "new_device device_days device_cards", shop: "new_shop new_kind", history: "history", shop_young: "shop_days shop_paid_24h shop_growth shop_newcomers", shop_bad: "shop_fraud shop_reports", card_bad: "card_reports",
}).flatMap(([t, fs]) => fs.split(" ").map(f => [f, t])));

// Rounds halves to the even number, as Python does, so the sentences match exactly.
export const whole = v => { const f = Math.floor(v), d = v - f; return (d < 0.5 || (d === 0.5 && f % 2 === 0) ? f : f + 1).toLocaleString("en-US"); };
const nth = n => n + (n % 100 > 10 && n % 100 < 14 ? "th" : ["th", "st", "nd", "rd"][n % 10] || "th");
const away = v => { const h = v.miles_from_last / v.speed; return h < 1.5 ? `${whole(h * 60)} minutes` : `${whole(h)} hours`; };
const SAY = {
  size: v => v.times_usual >= 2.5 ? `It's ${whole(v.times_usual).replace(/,/g, "")} times what this customer usually spends.` : v.times_usual >= 1.8 ? "It's about twice what this customer usually spends." : v.times_usual < 0.35 ? `$${v.amount.toLocaleString("en-US", { minimumFractionDigits: 2, maximumFractionDigits: 2 })} is an unusual amount for this customer.` : "",
  time: v => v.night ? "It's in the middle of the night." : v.unusual_hour > 0.93 ? "This customer rarely pays at this hour." : "",
  how: () => "",
  burst: v => v.paid_1h >= 2 ? `The card was used ${whole(v.paid_1h)} times in the last hour.` : v.paid_24h >= 5 ? `It's the ${nth(v.paid_24h + 1)} payment in a day.` : "",
  burst_money: v => v.spent_24h_ratio > 4 && v.spent_24h > 0 ? `$${whole(v.spent_24h + v.amount)} has gone out in one day.` : "",
  tiny: v => v.tiny_1h >= 2 ? `${whole(v.tiny_1h)} tiny payments came just before it, a sign of someone testing a card.` : "",
  place: v => v.miles_from_home > 60 ? `It's ${whole(v.miles_from_home)} miles from where this customer usually shops.` : "",
  speed: v => v.speed > 400 && v.miles_from_last > 60 ? `The card was used ${whole(v.miles_from_last)} miles away only ${away(v)} earlier.` : "",
  device: v => v.new_device ? "It came from a device this customer has never used." : v.device_days > 0 && v.device_days < 1 ? `The device was first seen ${whole(v.device_days * 24)} hours ago.` : "",
  shop: v => v.new_shop ? "They've never paid this shop before." : "",
  history: v => v.history < 8 ? "There's very little history on this card." : "",
  shop_young: v => v.shop_days < 21 ? `The shop only appeared ${whole(v.shop_days)} days ago.` : v.shop_newcomers > 0.7 ? "Almost everyone paying this shop lately is new to it." : "",
  shop_bad: v => v.shop_reports >= 2 ? `${whole(v.shop_reports)} customers have reported fraud at this shop.` : "",
  card_bad: v => v.card_reports ? "This card has had fraud reported before." : "",
};
