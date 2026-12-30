/* 2通りの予想：荒れ度で波が付くレースだけ、3連単の「普通の予想」（予測の1〜10位）と「荒れたときの予想」（11〜20位）を並べる。
   1着の艇ごとにまとめ、その艇の勝ち方の傾向（tenkai.js）を添える。予測の確率は変えない。
   荒れ度は are.js、色の札などは app.js の部品を使う。 */
(function () {
  "use strict";
  const $ = (id) => document.getElementById(id);
  const A = () => window.BoatApp;
  const p0 = (x) => `${Math.round(x * 100)}%`;
  let now = null;

  // 予測の高い順に from〜to 位を取り、1着の艇ごとにまとめる。win＝その場合（10組の中／外で決まるとき）に1着になる確率
  function plan(r, from, to, inside) {
    const all = A().BETS.sanrentan.boats.map((b, i) => ({ b, i, p: r.p.sanrentan[i] })).sort((x, y) => y.p - x.p);
    const pool = inside ? all.slice(0, 10) : all.slice(10), sum = pool.reduce((s, x) => s + x.p, 0);
    const picks = all.slice(from, to), groups = [];
    picks.forEach((x) => {
      let g = groups.find((k) => k.n === x.b[0]);
      if (!g) groups.push(g = { n: x.b[0], win: pool.reduce((s, k) => s + (k.b[0] === x.b[0] ? k.p : 0), 0) / sum, rows: [] });
      g.rows.push(x);
    });
    // 組に出てこない艇の1着の確率（荒れたときの予想の最後に添える）
    const rest = [1, 2, 3, 4, 5, 6].filter((n) => !groups.some((g) => g.n === n))
      .map((n) => ({ n, win: pool.reduce((s, k) => s + (k.b[0] === n ? k.p : 0), 0) / sum })).filter((x) => x.win >= 0.005).sort((x, y) => y.win - x.win);
    return { groups: groups.sort((x, y) => y.win - x.win), rest, sum: picks.reduce((s, x) => s + x.p, 0), ids: picks.map((x) => x.i) };
  }

  function groupHtml(g, r, v, win) {
    const { boat, pct, esc } = A();
    const ways = window.BoatTenkai ? window.BoatTenkai.names(r, v, g.n) : [];
    const sep = '<span class="sep" aria-hidden="true">-</span>';
    return `<li><p class="tw-boat">${boat(g.n)}<span class="sr-only">が1着</span><b>${p0(g.win)}</b>${ways.length ? `<span class="tw-way">過去は${esc(ways.join("・"))}が多い</span>` : ""}</p>` +
      `<ul class="tw-picks">${g.rows.map((x) => `<li${win.has(x.i) ? ' class="hit"' : ""}><span class="pair">${x.b.map(boat).join(sep)}</span>` +
        `<span class="tw-p">${pct(x.p)}</span>${win.has(x.i) ? '<span class="hit-tag">正解</span>' : ""}</li>`).join("")}</ul></li>`;
  }

  function render(r, v, date) {
    const a = r && v && window.BoatAre ? window.BoatAre.of(r, date, v.code) : null;
    const box = $("two");
    now = a && a.level > 1 ? { r, v, date } : null;
    box.hidden = !now;
    if (!now) { $("two-body").innerHTML = ""; return; }
    const win = new Set((r.res && r.res.sanrentan) || []);
    const n = plan(r, 0, 10, true), w = plan(r, 10, 20, false);
    const past = window.BoatAre.two(a.level, r.exhibition);
    const has = (x) => x.ids.some((i) => win.has(i));
    const result = !win.size ? "" : `<p class="tw-result"><b>結果</b>${[...win].map((i) => A().BETS.sanrentan.boats[i].join("-")).join("、")}` +
      `（${has(n) ? "普通の予想の中" : has(w) ? "荒れたときの予想の中" : "どちらの予想にも入らず"}）</p>`;
    // 3つの確率。端数で合計がずれないよう、最後の行は残りから出す
    const three = (x, y) => { const s = Math.round(x * 100), t = Math.round(y * 100); return [s, t, 100 - s - t]; };
    const p = three(1 - a.out, w.sum), q = past && three(past.normal, past.rough);
    const table = `<table class="tw-table"><thead><tr><td></td><th scope="col">このレースの確率</th>${q ? '<th scope="col">過去1年の割合</th>' : ""}</tr></thead><tbody>` +
      ["普通の予想で決まる", "荒れたときの予想で決まる", "どちらにも入らない"].map((t, k) => `<tr><th scope="row">${t}</th><td><b>${p[k]}%</b></td>${q ? `<td>${q[k]}%</td>` : ""}</tr>`).join("") +
      `</tbody></table>${r.exhibition ? "" : '<p class="tw-note">展示前の目安なので、展示の情報が入ると変わります。</p>'}`;
    const side = (cls, title, note, extra, lead, pl, last) => `<section class="tw-side ${cls}"><h4>${title}</h4><p class="tw-note">${note}</p>${extra}` +
      `<p class="tw-lead">${lead}</p><ul class="tw-groups">${pl.groups.map((g) => groupHtml(g, r, v, win)).join("")}</ul>${last}</section>`;
    const f = n.groups[0].n, top = [...w.groups, ...w.rest].sort((x, y) => y.win - x.win)[0].n;
    const story = top === f ? `普通の予想が外れた場合も、1着は${f}号艇がいちばん多い見込みです。2着・3着が普通の予想と違う形です。`
      : `普通の予想が外れた場合、1着は${f}号艇より${top}号艇のほうが多い見込みです。`;
    const why = a.up.length ? `<div class="tw-why"><p>1コースが逃げにくい条件</p><ul>${a.up.map((x) => `<li>${A().esc(x)}</li>`).join("")}</ul></div>` : "";
    const rest = w.rest.length ? `<p class="tw-rest">ほかに1着がありうる艇：${w.rest.map((x) => `${x.n}号艇 ${p0(x.win)}`).join("、")}（上の10組には入っていません）</p>` : "";
    $("two-body").innerHTML = result + table +
      `<div class="tw-cols">${side("tw-side--normal", "普通の予想", "3連単の予測で、確率が高い10組です。", "", "この10組で決まる場合に、1着になる艇", n, "")}` +
      `${side("tw-side--rough", `${window.BoatAre.waves(a.level)}荒れたときの予想`, "普通の予想の次に確率が高い10組です。", `<p class="tw-story">${story}</p>${why}`, "普通の予想が外れた場合に、1着になる艇", w, rest)}</div>` +
      `<details class="are-more"><summary>数字の見方</summary>` +
      `<p>荒れたときの予想は、3連単の予測の11〜20位です。艇の横の％は、それぞれの場合に絞って計算し直した1着の確率です。組の横の％は、絞っていない予測の確率です。</p>` +
      `<p>「普通の予想で決まる」確率は、過去の結果に合わせて直した値です。10組の％を足した数とは、1〜2ポイント違うことがあります。</p>` +
      (past ? `<p>「過去1年の割合」は、波が同じ数だった${past.races.toLocaleString("ja-JP")}レースの結果です${r.exhibition ? "" : "（展示の情報を抜いて計算し直した、後半の半年分）"}。</p>` : "") +
      `<p>勝ち方は、そのコースの過去3年の傾向です。このレースの選手の違いは入っていません。</p>` +
      `<p>下の「穴の候補」は、本命の艇を含まない組から選びます。選び方が違うので、普通の予想と同じ組が入ることがあります。</p></details>`;
  }
  window.BoatTwo = { render, redraw: () => { if (now) render(now.r, now.v, now.date); } };
})();
