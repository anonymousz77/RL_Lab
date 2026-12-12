// Progressive enhancement for the statically rendered article.
import { initCurves } from "./curves.ts";
import { DemoPlayer } from "./demo/player.ts";
import { assertManifest } from "./demo/types.ts";

function initNav(): void {
  const links = new Map(
    Array.from(document.querySelectorAll<HTMLAnchorElement>(".sections a")).map((a) => [a.hash.slice(1), a]),
  );
  const sections = Array.from(links.keys())
    .map((id) => document.getElementById(id))
    .filter((s): s is HTMLElement => s !== null);
  const seen = new Map<string, boolean>();
  const io = new IntersectionObserver(
    (entries) => {
      for (const e of entries) seen.set(e.target.id, e.isIntersecting);
      const current = sections.find((s) => seen.get(s.id));
      for (const [id, a] of links) {
        if (current && id === current.id) a.setAttribute("aria-current", "true");
        else a.removeAttribute("aria-current");
      }
    },
    { rootMargin: "-30% 0px -60% 0px" },
  );
  for (const s of sections) io.observe(s);
}

async function initDemo(): Promise<void> {
  const root = document.querySelector<HTMLElement>("[data-demo]");
  if (!root) return;
  const status = root.querySelector<HTMLElement>("[data-live-status]");
  try {
    const res = await fetch("/data/episodes.json");
    if (!res.ok) throw new Error(`HTTP ${res.status}`);
    const manifest: unknown = await res.json();
    assertManifest(manifest);
    const player = new DemoPlayer(root, manifest);
    const { initLive } = await import("./demo/live.ts");
    initLive(player, manifest);
  } catch (err) {
    if (status)
      status.textContent = `The recorded episodes could not be loaded (${err instanceof Error ? err.message : String(err)}); the first frame above is static.`;
  }
}

function whenNear(el: Element | null, fn: () => void): void {
  if (!el) return;
  const q = new URLSearchParams(location.search);
  if (q.has("task") || q.has("step")) return fn();
  const io = new IntersectionObserver(
    (entries) => {
      if (entries.some((e) => e.isIntersecting)) {
        io.disconnect();
        fn();
      }
    },
    { rootMargin: "600px 0px" },
  );
  io.observe(el);
}

initNav();
const curves = document.querySelector<HTMLElement>("[data-curves]");
if (curves) initCurves(curves);
whenNear(document.querySelector("[data-demo]"), () => void initDemo());
