// 用真的 Chrome＋真顯示卡跑「網站那一份」求解器，跟文獻與事先訂的標準核對。
// 用法：node scripts/web_check.mjs <網站 worktree 路徑> [cyl|bench|shot] ...
import { createServer } from "node:http";
import { readFileSync, writeFileSync, mkdirSync } from "node:fs";
import { join } from "node:path";
import { stripTypeScriptTypes, createRequire } from "node:module";
const [root, what = "bench", ...rest] = process.argv.slice(2);
const lib = join(root, "src/features/wind-tunnel/lib");
const { chromium } = createRequire(join(root, "../../../package.json"))("@playwright/test");
const srv = createServer((q, r) => {
  const u = new URL(q.url, "http://x").pathname;
  if (u === "/favicon.ico") return r.end();
  if (u === "/") return r.setHeader("content-type", "text/html").end("<!doctype html><canvas id=c width=960 height=540></canvas>");
  try {
    let s = stripTypeScriptTypes(readFileSync(join(lib, u.endsWith(".ts") ? u : u + ".ts"), "utf8"));
    r.setHeader("content-type", "text/javascript").end(s);
  } catch (e) { r.statusCode = 404; r.end(String(e)); }
}).listen(0, "127.0.0.1");
await new Promise((r) => srv.on("listening", r));
const b = await chromium.launch({ channel: "chrome", headless: true, args: ["--enable-unsafe-webgpu", "--enable-gpu", "--use-angle=d3d11", "--ignore-gpu-blocklist"] });
const page = await b.newPage();
page.on("console", (m) => console.log("[頁面]", m.text()));
page.on("pageerror", (e) => console.log("[錯誤]", e.message));
await page.goto(`http://127.0.0.1:${srv.address().port}/`);
const out = await page.evaluate(async ([what, rest]) => {
  const S = await import("/solver"), G = await import("/geometry"), P = await import("/physics"), C = await import("/config");
  const ad = await S.requestGpu();
  if (!ad) return { error: "no adapter" };
  const t = await S.WindTunnel.create(ad, document.getElementById("c"));
  t.device.addEventListener("uncapturederror", (e) => console.log("GPU", e.error.message));
  const idle = () => t.device.queue.onSubmittedWorkDone();
  const hex = (h) => [1, 3, 5].map((i) => parseInt(h.slice(i, i + 2), 16) / 255);
  const pal = { deep: hex("#1f4470"), mid: hex("#a8c2de"), light: hex("#fbfdff"), body: hex("#1a1a1a"), edge: hex("#fafaf8") };
  const res = { adapter: ad.info.vendor + " " + ad.info.architecture, limits: ad.limits.maxStorageBufferBindingSize };
  if (what === "bench") {
    t.setBody(G.presetBody("cylinder"), 100);
    await idle();
    for (const n of [16, 64, 256]) { const a = performance.now(); let k = 0; while (performance.now() - a < 1500) { t.advance(n); await idle(); k += n; } res["steps/s@" + n] = Math.round(k / ((performance.now() - a) / 1000)); }
    return res;
  }
  // 跑到 conv 個 D/U，收集受力
  const run = async (id, re, conv, shots = []) => {
    t.setBody(id === "blob" ? G.drawnBody(G.randomBlob(() => 0.5)).body : G.presetBody(id), re);
    const s = [], img = {}, steps = conv * C.STEPS_PER_D, a = performance.now();
    let settledAt = null, rest = 0;
    while (t.step < steps) {
      for (let i = 0; i < 4; i++) t.advance(200);
      await idle();
      s.push(...(await t.samples()));
      if (!settledAt && t.step % 1600 === 0 && P.settled(s)) settledAt = (t.step / C.STEPS_PER_D);
      if (!Number.isFinite(s.at(-1).cd)) return { id, re, blewUp: t.step };
      while (shots.length && (t.step / C.STEPS_PER_D) >= shots[0]) {
        const at = shots.shift();
        for (const m of ["vortex", "stream"]) { t.render(pal, m); img[`${id}-${re}-${at}-${m}`] = document.getElementById("c").toDataURL("image/png"); }
      }
    }
    return { id, re, conv, sec: +((performance.now() - a) / 1000).toFixed(1), settledAt, n: s.length, flow: P.measure(s), page: P.shapeVerdict(P.measure(s.slice(-1875))).title, tail: s.at(-1), img };
  };
  if (what === "cyl") res.runs = [];
  if (what === "cyl") for (const re of rest.map(Number)) res.runs.push(await run("cylinder", re, 300));
  if (what === "shot") { res.runs = []; for (const x of rest) { const [id, re, ...at] = x.split(":"); res.runs.push(await run(id, +re, +at.at(-1) + 1, at.map(Number))); } }
  t.destroy();
  return res;
}, [what, rest]);
mkdirSync("results/web", { recursive: true });
for (const r of out.runs ?? []) { for (const [k, v] of Object.entries(r.img ?? {})) writeFileSync(`results/web/${k}.png`, Buffer.from(v.split(",")[1], "base64")); delete r.img; }
console.log(JSON.stringify(out, null, 1));
if (what === "cyl") writeFileSync("results/web/cylinder.json", JSON.stringify(out, null, 1));
await b.close();
srv.close();
