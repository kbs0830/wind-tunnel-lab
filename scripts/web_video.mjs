// 用網站那一份求解器輸出手機版影片：每支 10 秒、30 fps、960×540、藍色系，深淺色各一。輸出 PNG 序列後交給 ffmpeg。
// 用法：node scripts/web_video.mjs <worktree> <ffmpeg.exe> <輸出資料夾> <re>
import { createServer } from "node:http";
import { readFileSync, mkdirSync } from "node:fs";
import { spawn } from "node:child_process";
import { join } from "node:path";
import { stripTypeScriptTypes, createRequire } from "node:module";
const [root, ffmpeg, out, re] = process.argv.slice(2);
mkdirSync(out, { recursive: true });
const lib = join(root, "src/features/wind-tunnel/lib");
const { chromium } = createRequire(join(root, "../../../package.json"))("@playwright/test");
const srv = createServer((q, r) => {
  const u = new URL(q.url, "http://x").pathname;
  if (u === "/favicon.ico") return r.end();
  if (u === "/") return r.setHeader("content-type", "text/html").end("<!doctype html><canvas id=c width=960 height=540></canvas>");
  r.setHeader("content-type", "text/javascript").end(stripTypeScriptTypes(readFileSync(join(lib, u + ".ts"), "utf8")));
}).listen(0, "127.0.0.1");
await new Promise((r) => srv.on("listening", r));
const b = await chromium.launch({ channel: "chrome", headless: true, args: ["--enable-unsafe-webgpu", "--enable-gpu", "--use-angle=d3d11", "--ignore-gpu-blocklist"] });
const page = await b.newPage();
await page.goto(`http://127.0.0.1:${srv.address().port}/`);
const ff = Object.fromEntries(["light", "dark"].map((th) => {
  const p = spawn(ffmpeg, ["-y", "-loglevel", "error", "-f", "image2pipe", "-framerate", "30", "-c:v", "png", "-i", "-", "-c:v", "libx264", "-preset", "slow", "-crf", "20", "-vf", "scale=out_color_matrix=bt709:out_range=tv", "-colorspace", "bt709", "-color_primaries", "bt709", "-color_trc", "bt709", "-pix_fmt", "yuv420p", "-threads", "4", "-an", "-movflags", "+faststart", join(out, `re${re}-${th}.mp4`)], { stdio: ["pipe", "inherit", "inherit"] });
  return [th, { p, done: new Promise((r) => p.on("close", r)) }];
}));
await page.exposeFunction("frame", async (th, b64) => { if (!ff[th].p.stdin.write(Buffer.from(b64, "base64"))) await new Promise((r) => ff[th].p.stdin.once("drain", r)); });
await page.evaluate(async (re) => {
  const S = await import("/solver"), G = await import("/geometry"), L = await import("/palette"), C = await import("/config");
  const c = document.getElementById("c");
  const t = await S.WindTunnel.create(await S.requestGpu(), c);
  const idle = () => t.device.queue.onSubmittedWorkDone();
  const calm = re < 45; // 沒有漩渦的那支從起風開始錄，看得到兩個小渦慢慢長出來；其他的從穩定後開始錄
  t.setBody(G.presetBody("cylinder"), re, undefined, calm ? 0 : 0.6);
  while (t.step < (calm ? 3 : 200) * C.STEPS_PER_D) { t.advance(200); await idle(); }
  for (let i = 0; i < 300; i++) {
    t.advance(24);
    for (const th of ["light", "dark"]) {
      t.render(L.PALETTES[th], "vortex");
      await window.frame(th, c.toDataURL("image/png").split(",")[1]);
    }
  }
  t.destroy();
}, +re);
for (const th of ["light", "dark"]) { ff[th].p.stdin.end(); await ff[th].done; }
await b.close();
srv.close();
