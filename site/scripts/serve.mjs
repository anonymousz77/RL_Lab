// Serves dist/ the way the production host does: the response headers from vercel.json,
// clean URLs, and 404.html with a 404 status. End-to-end and Lighthouse runs use it so they
// exercise the real Content-Security-Policy, not the dev server's permissive defaults.
import { createReadStream, existsSync, readFileSync, statSync } from "node:fs";
import { createServer } from "node:http";
import { extname, join, normalize, resolve } from "node:path";

const root = resolve(import.meta.dirname, "..");
const dist = join(root, "dist");
const config = JSON.parse(readFileSync(join(root, "vercel.json"), "utf8"));
const port = Number(process.env.PORT ?? 4111);

const TYPES = {
  ".html": "text/html; charset=utf-8",
  ".js": "text/javascript; charset=utf-8",
  ".mjs": "text/javascript; charset=utf-8",
  ".css": "text/css; charset=utf-8",
  ".json": "application/json; charset=utf-8",
  ".svg": "image/svg+xml",
  ".png": "image/png",
  ".woff2": "font/woff2",
  ".wasm": "application/wasm",
  ".onnx": "application/octet-stream",
  ".pdf": "application/pdf",
  ".txt": "text/plain; charset=utf-8",
  ".xml": "application/xml",
};

// vercel.json sources used here are "/prefix/(.*)" or "/(.*)": a literal prefix and a wildcard.
function matches(source, path) {
  const prefix = source.replace(/\(\.\*\)$/, "");
  return path.startsWith(prefix);
}

function headersFor(path) {
  const out = {};
  for (const rule of config.headers) {
    if (!matches(rule.source, path)) continue;
    for (const { key, value } of rule.headers) out[key] = value;
  }
  return out;
}

function resolveFile(path) {
  const clean = normalize(decodeURIComponent(path)).replace(/^([/\\])+/, "");
  if (clean.startsWith("..")) return null;
  const candidates = path.endsWith("/") ? [join(clean, "index.html")] : [clean, `${clean}.html`, join(clean, "index.html")];
  for (const c of candidates) {
    const file = join(dist, c);
    if (file.startsWith(dist) && existsSync(file) && statSync(file).isFile()) return file;
  }
  return null;
}

createServer((req, res) => {
  const url = new URL(req.url ?? "/", "http://localhost");
  const path = url.pathname;
  if (config.cleanUrls && path.endsWith(".html")) {
    const target = path.replace(/(index)?\.html$/, "") || "/";
    res.writeHead(308, { Location: target + url.search });
    res.end();
    return;
  }
  const file = resolveFile(path);
  const status = file ? 200 : 404;
  const body = file ?? join(dist, "404.html");
  res.writeHead(status, {
    "Content-Type": TYPES[extname(body)] ?? "application/octet-stream",
    ...headersFor(path),
  });
  if (req.method === "HEAD") {
    res.end();
    return;
  }
  createReadStream(body).pipe(res);
}).listen(port, "127.0.0.1", () => {
  console.log(`serving ${dist} at http://127.0.0.1:${port}`);
});
