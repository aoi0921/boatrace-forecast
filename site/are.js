/* 荒れ度：3連単の予測の上位10組に正解が入らない確率。今の予測の確率から計算し、係数は are.json（過去のデータで決めた値）を使う。
   「1コースが逃げない確率」と理由は are/<日付>.json。予測の確率は変えない。
   荒れやすさは波の絵の数と色で示す（波2つ＝過去1年の上位2割、波3つ＝上位5%）。window.BoatApp（app.js）の部品を使う。 */
(function () {
  "use strict";
  const $ = (id) => document.getElementById(id);
  const A = () => window.BoatApp;
  let conf = null;            // are.json。読めないときは何も出さない
  let day = { date: null, races: {} };
  let listOpen = false, listSort = "high", listAll = false;
  let detailOpen = false, typesOpen = false;

  const p0 = (x) => `${Math.round(x * 100)}%`;
  const logit = (p) => { const q = Math.min(Math.max(p, 1e-4), 1 - 1e-4); return Math.log(q / (1 - q)); };
  const adjust = (c, p) => 1 / (1 + Math.exp(-(c[0] + c[1] * logit(p))));

  const WORDS = ["堅め", "ふつう", "荒れやすい", "かなり荒れやすい"];
  // 波の絵（n＝波の数）。絵だけの場所では、読み上げの言葉を呼び出し側で添える
  function waves(n) {
    const line = (y) => `<path d="M1.5 ${y}c2.4-3.4 4.8-3.4 7.2 0s4.8 3.4 7.2 0 4.8-3.4 7.2 0"/>`;
    const ys = n === 3 ? [4, 10, 16] : [7, 13];
    return `<svg class="are-waves" viewBox="0 0 24.6 20" aria-hidden="true" focusable="false">${ys.map(line).join("")}</svg>`;
  }

  // 1レースの荒れ度。出さないレース（欠場あり・中止・モデルが変わる前の日）は null
  function of(r, date, code) {
    if (!conf || !r || !r.p || !r.p.sanrentan || r.void || (r.scratched || []).length || date < conf.from) return null;
    const t = r.p.sanrentan, perms = A().BETS.sanrentan.boats;
    const win = [0, 0, 0, 0, 0, 0];
    perms.forEach((b, i) => { win[b[0] - 1] += t[i]; });
    const rank = [0, 1, 2, 3, 4, 5].sort((a, b) => win[b] - win[a] || a - b); // 1着の予測が高い順
    const place = rank.reduce((m, b, k) => { m[b] = k; return m; }, []);
    const isLow = (n) => place[n - 1] >= 3; // 評価の低い艇＝4〜6番目
    // 展示前は目安。展示の情報を抜いた過去の予測で決めた、展示前用の係数で直す
    const c = r.exhibition ? conf.coef : conf.coef_pre;
    const out = adjust(c.out10, 1 - [...t].sort((a, b) => b - a).slice(0, 10).reduce((a, b) => a + b, 0));
    const low1 = adjust(c.low1, win.reduce((s, p, i) => s + (isLow(i + 1) ? p : 0), 0));
    const low2 = adjust(c.low2, perms.reduce((s, b, i) => s + (b.filter(isLow).length >= 2 ? t[i] : 0), 0));
    // コース順の1着の予測（展示の進入。無ければ艇番）
    const f = r.f || [];
    const byCourse = [0, 1, 2, 3, 4, 5].sort((a, b) => ((f[a] && f[a][0]) || a + 1) * 10 + a - (((f[b] && f[b][0]) || b + 1) * 10 + b));
    const cw = byCourse.map((b) => win[b]);
    const types = []; // 型は展示の情報が入ってから判定する（境目を展示後の予測で決めたため）
    if (r.exhibition && win[rank[0]] < 0.41) types.push("mix");
    if (r.exhibition && cw[0] < 0.4) types.push("in");
    if (r.exhibition && cw[2] + cw[3] >= 0.4) types.push("center");
    if (r.exhibition && cw[1] >= 0.25) types.push("sashi");
    if (r.exhibition && low2 >= conf.low2_line) types.push("low");
    const level = out >= conf.top ? 3 : out >= conf.high ? 2 : out < conf.low ? 0 : 1;
    const more = date === day.date ? day.races[`${code}-${r.no}`] : null;
    return { out, low1, low2, types, level, word: WORDS[level], nige: more ? more.p : null, up: (more && more.up) || [], down: (more && more.down) || [],
      lows: rank.slice(3).map((b) => b + 1).sort() };
  }

  const TYPE = {
    mix: ["1着が混戦", "いちばん勝ちそうな艇でも、1着の予測が41%未満", "1着の予測がいちばん高い艇が負けた"],
    in: ["イン逃げが不安", "1コースの艇の1着の予測が40%未満", "逃げ以外で決まった"],
    center: ["3・4コースが強い", "3コースと4コースの1着の予測が、合わせて40%以上", "3・4コースのまくりか、まくり差しで決まった"],
    sashi: ["2コースの差し", "2コースの1着の予測が25%以上", "2コースの差しで決まった"],
    low: ["評価の低い艇が絡む", "評価の低い艇が2艇以上、3着以内に入る確率が高い", "実際に2艇以上入った"],
  };

  // ---- 選んだレースの欄 ----
  function scale(a) {
    return `<div class="are-scale" aria-hidden="true"><span class="are-fill" style="width:${a.out * 100}%"></span>` +
      `<span class="are-avg" style="left:${conf.avg.out10 * 100}%"></span></div>` +
      `<p class="are-scale-note" aria-hidden="true"><span style="margin-left:${conf.avg.out10 * 100}%">平均${p0(conf.avg.out10)}</span></p>`;
  }
  function past(a) {
    const k = Math.min(Math.max(Math.floor(a.out * 10) * 10, conf.bands.out10[0][0]), conf.bands.out10[conf.bands.out10.length - 1][0]);
    const b = conf.bands.out10.find((x) => x[0] === k), end = conf.bands.out10.at(-1)[0] === k, start = conf.bands.out10[0][0] === k;
    const name = end ? `${k}%以上` : start ? `${k + 10}%未満` : `${k}%台`;
    return `過去1年、荒れ度が${name}だった${b[3].toLocaleString("ja-JP")}レースでは、実際に${p0(b[2])}が上位10組の外で決まりました。`;
  }
  function result(r) {
    const w = r.res && r.res.sanrentan;
    if (!w || !w.length) return "";
    const t = r.p.sanrentan, k = Math.min(...w.map((i) => t.filter((x) => x > t[i]).length + 1));
    return `<p class="are-result"><b>結果</b>3連単の正解は予測の${k}位で、上位10組${k > 10 ? "の外でした" : "に入りました"}。${r.kt ? `決まり手は${A().esc(r.kt)}です。` : ""}</p>`;
  }
  const row = (label, p, avg) => `<div><dt>${label}</dt><dd><b>${p0(p)}</b><span>平均${p0(avg)}</span></dd></div>`;
  const items = (xs) => `<ul>${xs.map((x) => `<li>${A().esc(x)}</li>`).join("")}</ul>`;

  function render(r, v, date) {
    const box = $("are");
    const a = r && v ? of(r, date, v.code) : null;
    const gone = conf && r && (r.scratched || []).length > 0 && date >= conf.from && !r.void;
    box.hidden = !a && !gone;
    box.className = `are are--${a ? a.level : 1}`;
    // レース名の下の近道
    const jump = $("are-jump");
    jump.hidden = !a;
    if (!jump.hidden) {
      jump.className = `are-jump are-jump--${a.level}`;
      jump.innerHTML = `${a.level > 1 ? waves(a.level) : ""}<span>荒れ度 <b>${p0(a.out)}</b></span><span>${a.word}</span><span aria-hidden="true">↓</span>`;
    }
    if (!a) { $("are-body").innerHTML = gone ? '<p class="are-sub">欠場の艇がいるレースでは、荒れ度を出していません。</p>' : ""; return; }
    const types = a.types.map((k) => {
      const s = conf.types[k];
      return `<li><b>${TYPE[k][0]}</b><span>${TYPE[k][1]}</span><span>${TYPE[k][2]}割合：${p0(s.hit)}（ほかのレースは${p0(s.else)}）</span></li>`;
    }).join("");
    const lows = a.lows.map((n) => A().boat(n)).join("");
    $("are-body").innerHTML =
      `<p class="are-main">${a.level > 1 ? waves(a.level) : ""}<b class="are-num">${p0(a.out)}</b><span class="are-word">${a.word}</span></p><p class="sr-only">平均は${p0(conf.avg.out10)}です</p>` +
      scale(a) +
      `<p class="are-text">3連単で、予測の上位10組がすべて外れる確率です。${r.exhibition ? "" : "展示前の目安なので、展示の情報が入ると変わります。"}</p>` + result(r) +
      `<dl class="are-rows">` + (a.nige == null ? "" : row("1コースが逃げない", a.nige, conf.avg.nige)) +
      row(`評価の低い艇 <span class="are-lows">${lows}</span> <span class="are-nowrap">が1着</span>`, a.low1, conf.avg.low1) + row("評価の低い艇が2艇以上、3着以内", a.low2, conf.avg.low2) + `</dl>` +
      (a.up.length || a.down.length ? `<div class="are-why">` +
        (a.up.length ? `<div><h4>逃げにくくする条件</h4>${items(a.up)}</div>` : "") +
        (a.down.length ? `<div><h4>逃げやすくする条件</h4>${items(a.down)}</div>` : "") + `</div>` : "") +
      (types ? `<h4>荒れ方の型</h4><p>${a.types.map((k) => TYPE[k][0]).join("、")}</p>` +
        `<details class="are-more are-more--types"${typesOpen ? " open" : ""}><summary>型の説明と、過去1年の割合</summary><ul class="are-types">${types}</ul></details>` : "") +
      `<details class="are-more"${detailOpen ? " open" : ""}><summary>数字の見方</summary>${`${r.exhibition ? `<p>${past(a)}</p>` : ""}<p>波2つは荒れ度が過去1年の上位2割、波3つは上位5%に入るレースです。</p>`}` +
      `<p>評価の低い艇は、1着の予測が4〜6番目の艇です。平均は、過去1年（${conf.range[0]}〜${conf.range[1]}、${conf.races.toLocaleString("ja-JP")}レース）の実際の割合です。</p>` +
      (a.nige == null ? "" : `<p>「1コースが逃げない」は、選手やモーターなどの条件から別に計算しています。1着の予測とは数ポイント違うことがあります。</p>`) +
      `<p>条件は、過去のデータで逃げの決まりやすさに差があったものです。原因とは限りません。</p>` +
      `<p>下の「穴の候補」の「本命が負けそう」は、本命が2着以内に入るかだけで決めている別の判定です。</p></details>`;
  }

  // ---- その日の一覧 ----
  function races() {
    const S = A().state;
    if (!S.day) return [];
    return S.day.venues.flatMap((v) => v.races.map((r) => ({ v, r, a: of(r, S.date, v.code) }))).filter((x) => x.a);
  }
  function renderList() {
    const S = A().state, panel = $("are-panel");
    const all = races();
    panel.hidden = all.length === 0;
    if (!all.length) return;
    const today = S.date === new Date().toLocaleDateString("sv-SE", { timeZone: "Asia/Tokyo" });
    const ahead = all.filter(({ r }) => !A().isClosed(r) && !r.res);
    const pool = today && ahead.length ? ahead : all;
    const n3 = pool.filter((x) => x.a.level === 3).length, n2 = pool.filter((x) => x.a.level === 2).length;
    $("are-count").innerHTML = `<span>${pool === ahead ? "締切前の" : ""}${pool.length}レース中</span>` +
      (n3 ? `<span class="are-key are-key--3">${waves(3)}<span class="sr-only">かなり荒れやすい</span>${n3}レース</span>` : "") +
      (n2 ? `<span class="are-key are-key--2">${waves(2)}<span class="sr-only">荒れやすい</span>${n2}レース</span>` : "") +
      (n3 + n2 ? "" : "<span>荒れやすいレースはありません</span>");
    $("are-toggle").setAttribute("aria-expanded", String(listOpen));
    $("are-arrow").textContent = listOpen ? "閉じる ▴" : "開く ▾";
    const box = $("are-list");
    box.hidden = !listOpen;
    if (!listOpen) return;
    const active = document.activeElement, back = active && box.contains(active) ? active.dataset.key : null;
    const xs = [...pool].sort((x, y) => (listSort === "high" ? y.a.out - x.a.out : x.a.out - y.a.out) || (x.r.t || "").localeCompare(y.r.t || ""));
    const shown = listAll ? xs : xs.slice(0, 12);
    const btn = (k, t) => `<button type="button" data-key="sort-${k}" data-sort="${k}" aria-pressed="${listSort === k}"><span class="check" aria-hidden="true">✓</span>${t}</button>`;
    box.innerHTML = `<div class="sort-row are-sort" role="group" aria-label="荒れ度の並べ方">${btn("high", "荒れやすい順")}${btn("low", "堅い順")}</div>` +
      `<ol class="are-ol">${shown.map(({ v, r, a }) => {
        const key = `${v.code}-${r.no}`, name = `${A().esc(v.name)} <b>${r.no}R</b>`;
        const note = [A().isRec(r) ? "推奨" : "", r.res ? "結果あり" : A().isClosed(r) ? "締切" : r.exhibition ? "" : "展示前"].filter(Boolean).join("・");
        const say = `${r.t ? `${Number(r.t.slice(0, 2))}時${Number(r.t.slice(3))}分締切、` : ""}${v.name}${r.no}レース、荒れ度${p0(a.out)}、${a.word}${note ? `、${note}` : ""}`;
        return `<li><button type="button" class="are-row are-row--${a.level}" data-key="${key}" data-v="${v.code}" data-r="${r.no}" aria-label="${A().esc(say)}">` +
          `<span class="are-time">${r.t || ""}</span><span class="are-race">${name}</span><span class="are-pic">${a.level > 1 ? waves(a.level) : ""}</span>` +
          `<span class="are-p">${p0(a.out)}</span><span class="are-note">${note}</span></button></li>`;
      }).join("")}</ol>` +
      (xs.length > 12 ? `<button type="button" class="link-btn are-all" data-key="all" data-all="1">${listAll ? "12レースだけ表示する" : `残りの${xs.length - 12}レースも表示する`}</button>` : "") +
      `<p class="rl-note">荒れ度は、3連単で予測の上位10組がすべて外れる確率です。展示前のレースは目安です。推奨レースとは別に決めています。</p>`;
    const el = back && box.querySelector(`[data-key="${back}"]`);
    if (el) el.focus({ preventScroll: true });
  }

  $("are-jump").addEventListener("click", () => {
    const h = $("h-are");
    h.scrollIntoView({ block: "start" });
    h.focus({ preventScroll: true });
  });
  $("are-toggle").addEventListener("click", () => { listOpen = !listOpen; renderList(); });
  $("are-list").addEventListener("click", (e) => {
    const b = e.target.closest("button");
    if (!b) return;
    if (b.dataset.sort) { listSort = b.dataset.sort; renderList(); }
    else if (b.dataset.all) { listAll = !listAll; renderList(); }
    else { A().goRace(Number(b.dataset.v), Number(b.dataset.r)); $("result-title").focus({ preventScroll: true }); }
  });
  $("are-body").addEventListener("toggle", (e) => { if (!e.target.isConnected) return; if (e.target.classList.contains("are-more--types")) typesOpen = e.target.open; else detailOpen = e.target.open; }, true);

  const json = (u) => fetch(u, { cache: "no-cache" }).then((x) => (x.ok ? x.json() : null)).catch(() => null);
  // 日付を読み込むときに一緒に読む。読めなくても予測の表示は続ける
  async function load(date) {
    if (!conf) conf = await json("are.json");
    const d = conf && date >= conf.from ? await json(`are/${date}.json`) : null;
    day = { date, races: (d && d.races) || {} };
  }
  // 「2通りの予想」の過去の割合（波の数ごと。展示前は展示を抜いた予測で数えたもの）
  const two = (level, shown) => { const t = conf && (shown ? conf.two : conf.two_pre); return (t && t[level]) || null; };
  window.BoatAre = { load, of, waves, two, render, renderList };
})();
