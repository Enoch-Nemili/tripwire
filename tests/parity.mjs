// Checks that the website's JavaScript engine gives the same answers as the Python one. Run: node tests/parity.mjs
import { readFileSync } from "node:fs";
import { Memory, Judge, decide } from "../docs/assets/engine.js";
import { MODEL } from "../docs/assets/data.js";
const judge = new Judge(MODEL), rows = JSON.parse(readFileSync(new URL("parity.json", import.meta.url))), m = new Memory();
let n = 0, bad = 0, far = 0;
for (const [a, what, x, chance, action, reasons, why] of rows) {
  const p = Object.fromEntries(["id", "t", "card", "shop", "kind", "amount", "online", "lat", "lon", "device"].map((k, i) => [k, a[i]]));
  if (x) {
    const d = decide(m, judge, p); n++;
    const off = d.x.findIndex((v, i) => Math.abs(v - x[i]) > 1e-4 * Math.max(1, Math.abs(x[i])));
    far = Math.max(far, Math.abs(d.chance - chance));
    if (off >= 0 || Math.abs(d.chance - chance) > 1e-6 || d.action !== action || d.reasons.join() !== reasons.join() || judge.why(d.x).join() !== why.join()) if (bad++ < 6) console.log(p.id, judge.fields[off], off >= 0 && [d.x[off], x[off]], d.chance, chance, d.action, action, judge.why(d.x), why);
  }
  m.learn(p); if (what === "report") m.report(p); if (what === "confirm") m.confirm(p);
}
console.log(`${n} payments compared, ${bad} different. Biggest gap in a chance: ${far.toExponential(1)}`);
process.exit(bad ? 1 : 0);
