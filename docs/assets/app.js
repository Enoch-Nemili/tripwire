import { WHO, TICKETS, MODEL } from "./data.js";
import { Memory, Judge, decide } from "./engine.js";

const $ = s => document.querySelector(s), $$ = s => [...document.querySelectorAll(s)];
const still = matchMedia("(prefers-reduced-motion: reduce)").matches;
const money = v => "$" + v.toLocaleString("en-US", { minimumFractionDigits: v % 1 ? 2 : 0, maximumFractionDigits: 2 });
const WORD = { approve: "Approved", ask: "Is this you?", block: "Refused" };
const el = (tag, cls, text) => { const e = document.createElement(tag); if (cls) e.className = cls; if (text !== undefined) e.textContent = text; return e; };

/* ---- the rail: tickets swing like hung paper as they move ---- */
(() => {
  const box = $("#tickets"), beam = $("#beam"), say = $("#hero-say"), GAP = 252, live = [];
  let at = 0, speed = still ? 0 : 74, want = speed, last = 0, paused = still, rush = false, on = true;
  const TRUTH = { "card testing": "a thief testing a stolen number", "stolen card": "a stolen card", "account takeover": "a stolen login", "cloned card": "a cloned card", "leaked details": "leaked card details", "slow drip": "a gang taking small amounts" };
  const LIFE = { holiday: "someone on holiday", "new phone": "someone with a new phone", splurge: "someone treating themselves" };
  const make = x => {
    const [shop, amount, city, action, , why, tactic, life, min] = TICKETS[at++ % TICKETS.length], e = el("div", `tk ${action}`);
    e.append(el("b", "", shop), el("span", "m", money(amount)), el("em", "", city || "Online"), el("em", "", `${String(min / 60 | 0).padStart(2, 0)}:${String(min % 60).padStart(2, 0)}`));
    if (why[0]) e.append(el("span", "why", why[0]));
    e.append(el("span", "stamp", WORD[action])); box.append(e);
    live.push({ e, x, angle: Math.random() * 4 - 2, spin: Math.random() * 30 - 15, done: false, action, tactic, life, shop });
  };
  const cross = t => {
    t.done = true; t.e.classList.add("done");
    if (t.action === "approve") { if (t.tactic) say.textContent = `That ${t.shop} payment was ${TRUTH[t.tactic]}, and it got through. No system catches everything.`; return; }
    t.spin += t.action === "block" ? 260 : 150; beam.classList.remove("hit"); void beam.offsetWidth; beam.classList.add("hit");
    say.textContent = t.tactic ? `Caught: ${TRUTH[t.tactic]}.` : `False alarm: ${LIFE[t.life] || "an honest customer"}. They answer a text and carry on.`;
    if (rush) { rush = false; want = 74; }
  };
  const draw = dt => {
    speed += (want - speed) * Math.min(1, dt * 4); const mid = innerWidth / 2, pull = (want - speed) * 0.05;
    for (const t of live) {
      t.x += speed * dt;
      t.spin += (-t.angle * 34 - t.spin * 0.9 - pull * 20 + 26 * Math.sin(t.x / 47)) * dt; t.angle += t.spin * dt; // a damped pendulum
      t.e.style.transform = `translate3d(${t.x}px,0,0) rotate(${t.angle}deg)`;
      if (!t.done && t.x + 106 > mid) cross(t);
    }
    while (live.length && live[0].x > innerWidth + 60) live.shift().e.remove();
    while (!live.length || live.at(-1).x > -GAP + 20) make((live.length ? live.at(-1).x : mid + 130) - GAP);
  };
  const tick = now => { const dt = Math.min(0.05, (now - last) / 1000); last = now; if (on && !paused) draw(dt); requestAnimationFrame(tick); };
  for (let x = innerWidth - 230; x > -GAP; x -= GAP) make(x);
  draw(0); requestAnimationFrame(t => { last = t; requestAnimationFrame(tick); });
  new IntersectionObserver(([e]) => { on = e.isIntersecting; }).observe($("#line"));
  const hold = $("#hold"), label = () => { hold.textContent = paused ? "Play" : "Pause"; }; label();
  hold.onclick = () => { paused = !paused; if (!paused && !speed) want = 74; label(); };
  $("#next").onclick = () => { paused = false; label(); rush = true; want = 900; };
  // Brushing past a ticket makes it swing.
  $("#line").addEventListener("pointermove", e => { const t = live.find(t => t.e.contains(e.target)); if (t) t.spin += Math.max(-30, Math.min(30, e.movementX * 1.6)); });
})();

/* ---- the till: the real engine ---- */
(() => {
  const judge = new Judge(MODEL), phone = WHO.history.find(r => r[7])[7], DAYS = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"];
  let memory, now, taken, role = "thief", shop = 0, stopped = false, tries = 0;
  const build = () => {
    const m = new Memory();
    for (const [t, s, k, a, o, lat, lon, d] of WHO.history) m.learn({ card: WHO.card, t, shop: s, kind: WHO.kinds[k], amount: a, online: !!o, lat, lon, device: d });
    for (const s of WHO.shops) m.shops.set(s.id, { first: s.first, n: s.n, reports: s.reports, recent: s.recent.map(r => [...r]) });
    return m;
  };
  const amount = () => { const top = Math.max(WHO.shops[shop].amount * 4, 20), v = 1 * Math.pow(top, $("#amt").value / 100); return v < 10 ? Math.round(v) : v < 200 ? Math.round(v / 5) * 5 : Math.round(v / 20) * 20; };
  const radio = n => $(`input[name=${n}]:checked`).value;
  const list = $("#shops");
  WHO.shops.forEach((s, i) => {
    const b = el("button"); b.type = "button"; b.setAttribute("role", "radio"); b.append(el("b", "", s.name), el("span", "", s.about)); b.onclick = () => choose(i); list.append(b);
    b.onkeydown = e => { const d = { ArrowRight: 1, ArrowDown: 1, ArrowLeft: -1, ArrowUp: -1 }[e.key]; if (d) { e.preventDefault(); const j = (i + d + WHO.shops.length) % WHO.shops.length; choose(j); list.children[j].focus(); } };
  });
  const choose = i => {
    shop = i; [...list.children].forEach((b, j) => { b.setAttribute("aria-checked", j === i); b.tabIndex = j === i ? 0 : -1; });
    $("#dev").disabled = !WHO.shops[i].online; const top = Math.max(WHO.shops[i].amount * 4, 20); $("#amt").value = Math.round(100 * Math.log(WHO.shops[i].amount) / Math.log(top)); show();
  };
  const show = () => { $("#amt-out").textContent = money(amount()); $("#amt").setAttribute("aria-valuetext", money(amount())); };
  $("#amt").oninput = show;
  const clock = () => { const d = new Date((now % 86400) * 1000); $("#clock").textContent = d.toISOString().slice(11, 16); $("#day").textContent = DAYS[Math.floor(now / 86400 - 139) % 7]; };

  const NAMES = [["Size", "amount log_amount times_usual above_usual times_usual_here"], ["Money in a day", "spent_24h_ratio spent_1h spent_24h"], ["How often", "minutes_since_last paid_10m paid_1h paid_24h paid_7d shops_1h tiny_1h"], ["Place", "miles_from_home miles_from_last days_in_area speed"], ["Device", "new_device device_days device_cards online"], ["New shop for her", "new_shop new_kind history"], ["Shop's record", "shop_days shop_paid_24h shop_growth shop_newcomers shop_fraud shop_reports"], ["Time of day", "hour night unusual_hour"]].map(([n, f]) => [n, f.split(" ").map(q => MODEL.fields.indexOf(q))]);
  const rows = NAMES.map(([n]) => { const r = el("div", "pr"), d = el("div"), i = el("i"); d.append(i); r.append(el("span", "", n), d); $("#push").append(r); return i; });
  $("#push").after(el("p", "key", "Red pushes towards fraud, green towards normal."));

  const slip = (d, p, s) => {
    const box = $("#slip"); box.replaceChildren(el("div", "", `${s.name}  ${money(p.amount)}`), el("strong", d.action, WORD[d.action]));
    box.append(el("div", "", `Chance of fraud: ${d.chance < 0.001 ? "under 0.1" : (100 * d.chance).toFixed(d.chance < 0.1 ? 1 : 0)}%`)); const g = el("div", "gauge"), n = el("i"); n.style.left = "0"; g.append(n); box.append(g);
    requestAnimationFrame(() => requestAnimationFrame(() => { n.style.left = `${Math.max(1, Math.min(99, 100 * Math.sqrt(d.chance)))}%`; }));
    if (d.reasons.length) { const u = el("ul"); d.reasons.forEach(r => u.append(el("li", "", r))); box.append(u); }
    box.classList.remove("print"); void box.offsetWidth; box.classList.add("print");
    if (innerWidth < 760) box.scrollIntoView({ block: "center", behavior: still ? "auto" : "smooth" });
    const push = judge.pushes(d.x.map(Math.fround)); NAMES.forEach(([, f], i) => { const v = f.reduce((a, q) => a + push[q], 0); rows[i].style.transform = `scaleX(${Math.max(-1, Math.min(1, v / 3))})`; rows[i].className = v < 0 ? "dn" : ""; });
    return box;
  };
  const log = (s, p, ok) => { const li = el("li", ok ? "" : "no"); li.append(el("span", "", s.name), el("span", "", money(p.amount))); $("#hist").prepend(li); };
  const got = v => { const from = taken; taken = v; const t0 = performance.now(), f = t => { const k = still ? 1 : Math.min(1, (t - t0) / 500); $("#got").textContent = money(Math.round(from + (v - from) * k)); if (k < 1) requestAnimationFrame(f); }; requestAnimationFrame(f); };

  $("#pay").onclick = () => {
    if (stopped) return reset();
    const s = WHO.shops[shop], w = +radio("wait") * 60; now += w; clock();
    const p = { card: WHO.card, t: now, shop: s.id, kind: s.kind, amount: amount(), online: s.online, lat: s.lat, lon: s.lon, device: s.online ? (radio("dev") === "hers" ? phone : 900000 + (role === "maya")) : 0 };
    const d = decide(memory, judge, p), box = slip(d, p, s); tries++;
    if (d.action === "approve") { memory.learn(p); got(taken + p.amount); log(s, p, true); if (role === "thief" && taken > 500) box.append(el("p", "t", "You're getting away with it. Real thieves do, sometimes.")); return; }
    if (role === "maya" && d.action === "ask") {
      const y = el("button", "yes", "Yes, that's me"); y.type = "button"; $("#pay").disabled = true; box.append(y);
      y.onclick = () => { memory.learn(p); memory.confirm(p); got(taken + p.amount); log(s, p, true); y.replaceWith(el("p", "t", `Paid. It will trust ${s.online ? "this device" : "this area"} more now. Try buying something else.`)); $("#pay").disabled = false; $("#pay").focus({ preventScroll: true }); }; return;
    }
    log(s, p, false);
    if (role === "maya") { box.append(el("p", "t", "That's a mistake: Maya is honest. Refusals like this are rare, but they happen.")); return; }
    stopped = true; $("#pay").textContent = "Try again"; box.append(el("p", "t", d.action === "ask" ? `Maya got the text and said no. Her card is cancelled. You got ${money(taken)} from ${tries} ${tries === 1 ? "try" : "tries"}.` : `The card is cancelled. You got ${money(taken)} from ${tries} ${tries === 1 ? "try" : "tries"}.`));
  };
  const reset = () => {
    memory = build(); now = WHO.now; taken = 0; stopped = false; tries = 0; $("#got").textContent = "$0"; $("#got-l").textContent = role === "thief" ? "you got away with" : "spent on holiday"; clock(); $("#hist").replaceChildren(); $("#pay").disabled = false; $("#pay").textContent = "Pay";
    const b = $("#slip"); b.replaceChildren(el("div", "", "TRIPWIRE"), el("strong", "", role === "thief" ? "Go on, then" : "Enjoy Miami"), el("p", "t", role === "thief" ? "Pick a shop, set an amount and pay. See how much you can take before the card is cancelled." : "You're honest, but you're 900 miles from home. Buy something at Palm Outlet, then buy something else."));
    rows.forEach(r => { r.style.transform = "scaleX(0)"; }); choose(role === "thief" ? 2 : 3);
  };
  $("#again").onclick = reset;
  $$(".tabs button").forEach(b => { b.onclick = () => { role = b.dataset.role; $$(".tabs button").forEach(q => q.setAttribute("aria-pressed", q === b)); $$("[data-thief]").forEach(s => { s.textContent = s.dataset[role]; }); reset(); }; });
  reset();
})();

const seen = new IntersectionObserver(es => es.forEach(e => { if (e.isIntersecting) { e.target.classList.add("in"); seen.unobserve(e.target); } }), { threshold: 0.35 });
$$(".chart").forEach(c => seen.observe(c));
