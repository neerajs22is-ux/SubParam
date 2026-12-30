// Entry point: set up the theme, then hand every [data-scene] section to the director.
import "./scenes/landing.js?v=dc349ce2f5";   // the intro over the first screen, once per visit (the hero reel waits for it)
import "./core/share.js?v=91e9e3e4fe";
import { startDirector } from "./core/director.js?v=6bcf265522";
import { green, interim } from "./core/skin.js?v=de388bb66d";
import { theme } from "./core/theme.js?v=e158ab17a2";
import "./core/links.js?v=b39431dc3d";
import "./core/live.js?v=870905b7f3";
import "./core/deeplink.js?v=771fc8579a";
import { initSideNav } from "./core/sidenav.js?v=f721b994ac";

const reduced = window.matchMedia("(prefers-reduced-motion: reduce)").matches || new URLSearchParams(location.search).has("reduced");
document.documentElement.classList.toggle("reduced", reduced);
document.documentElement.classList.add("js");

const scenes = {
  hero: () => import("./scenes/hero.js?v=d15930efdf"),
  paradigm: () => import("./scenes/paradigm.js?v=951bcb0c28"),
  skills: () => import("./scenes/skills.js?v=561379beb9"),
  theater: () => import("./scenes/theater.js?v=c81b810b79"),
  abstain: () => import("./scenes/abstain.js?v=4772395727"),
  ocr3: () => import("./scenes/ocr3.js?v=2b559f5329"),
  benchdata: () => import("./scenes/benchdata.js?v=a71a22ab03"),
  benchtasks: () => import("./scenes/benchtasks.js?v=dfb542a552"),
  evaluation: () => import("./scenes/evaluation.js?v=28069ddab5"),
  solutions: () => import("./scenes/solutions.js?v=f1ca620c2b"),
  workflows: () => import("./scenes/workflows.js?v=7263d56de4"),
  close: () => import("./scenes/close.js?v=50e4b32ba4"),
};

const ctx = {
  reduced,
  theme,
  /** True on narrow screens; scenes use it to simplify layouts. */
  get mobile() { return window.innerWidth < 820; },
};

theme.init();

// reading time: the page's own words at a steady 220 a minute, plus a minute for every two scenes played
const readtime = document.querySelector("[data-readtime]");
if (readtime) {
  const words = (document.querySelector("main")?.textContent || "").trim().split(/\s+/).length;
  const played = document.querySelectorAll("[data-scene]").length;
  readtime.textContent = `${Math.max(1, Math.round(words / 220 + played / 2))} min read`;
}

// Canvas text needs the web fonts; wait briefly for them, but never block the page on it.
// The interim skin's display face is only fetched once something uses it, so ask for it up front.
const wanted = green ? ["500 16px 'Anek Latin'", "600 16px 'Anek Latin'"].map((f) => document.fonts?.load(f).catch(() => {})) : interim ? ["600 20px 'Bricolage Grotesque'", "500 20px 'Bricolage Grotesque'", "500 16px Inter", "600 16px Inter"].map((f) => document.fonts?.load(f).catch(() => {})) : [];
const fontsReady = Promise.race([Promise.all([document.fonts?.ready ?? Promise.resolve(), ...wanted]), new Promise((r) => setTimeout(r, 1500))]);
fontsReady.then(() => {
  window.__director = startDirector(scenes, ctx);
  // once the first screen is up, bring every thumbnail (then the full-size pages) into the cache
  import("./core/preload.js?lite=1&v=30f317dd2f").then((m) => m.warmImages()).catch(() => {});
});
