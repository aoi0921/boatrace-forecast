/* 1着の艇ごとの展開：選んだ艇が1着になった場合に、2着・3着に来る艇と、勝ち方（決まり手）の傾向を示す。
   2着・3着はそのレースの3連単の予測を「その艇が1着」に絞ったもの。勝ち方は過去3年の集計（tenkai.json）。
   予測の確率は変えない。window.BoatApp（app.js）の pct / boat / BETS を使う。 */
(function () {
  "use strict";
  const $ = (id) => document.getElementById(id);
  const A = () => window.BoatApp;
  let table = null;      // tenkai.json。読めないときは勝ち方の欄を出さない
  let now = null;        // 表示中のレース
  let picked = { key: null, n: null };
  let more = false;      // 折りたたみを開いたか（艇を切り替えても保つ）

  // 1着が first の場合に絞った並び（合計が1になるように割り直す）
  function given(r, first) {
    const gone = r.scratched || [];
    const rows = [];
    let sum = 0;
    A().BETS.sanrentan.boats.forEach((b, i) => {
      if (b.some((n) => gone.includes(n))) return;
      const p = r.p.sanrentan[i];
      if (b[0] === first) { rows.push({ b, i, p }); sum += p; }
    });
    rows.forEach((x) => { x.p = sum ? x.p / sum : 0; });
    return { win: sum, rows: rows.sort((x, y) => y.p - x.p) };
  }

  // 進入コース（展示の進入。6艇がきれいにそろわなければ艇番どおり）
  function courses(r) {
    const c = (r.f || []).map((x) => x && x[0]);
    return [...c].sort().join("") === "123456" ? c : [1, 2, 3, 4, 5, 6];
  }

  // 勝ち方の割合：場の回数に、全国の割合を shrink 回分混ぜる
  function ways(code, course) {
    const nat = table.nat[course - 1], ven = (table.venues[code] || [])[course - 1] || nat.map(() => 0);
    const sum = (a) => a.reduce((x, y) => x + y, 0);
    const nn = sum(nat), vn = sum(ven);
    return { n: vn, list: nat.map((x, t) => ({ t, p: (ven[t] + (table.shrink * x) / nn) / (vn + table.shrink) })).sort((a, b) => b.p - a.p) };
  }

  // 多い勝ち方の名前（25%以上のもの。2通りの予想で使う）
  const names = (r, v, n) => (table ? ways(v.code, courses(r)[n - 1]).list.filter((x) => x.p >= 0.25).map((x) => table.techs[x.t]) : []);

  function waysHtml(r, v, n) {
    if (!table) return { main: "", note: "" };
    const cs = courses(r), c = cs[n - 1], gone = r.scratched || [];
    const w = ways(v.code, c);
    const items = w.list.filter((x) => x.p >= 0.1).slice(0, 3).map((x) => {
      const s = table.second[c - 1][x.t];
      const all = s.reduce((a, b) => a + b, 0);
      const best = s.map((k, i) => ({ b: cs.indexOf(i + 1) + 1, p: k / all })).filter((k) => k.b !== n && !gone.includes(k.b)).sort((a, b) => b.p - a.p)[0];
      const at = cs[best.b - 1] === best.b ? "" : `（${cs[best.b - 1]}コース）`;
      return `<li><span class="tk-tech">${table.techs[x.t]}</span><span class="tk-num">${A().pct(x.p, 0)}</span>` +
        `<span class="tk-follow">過去は${best.b}号艇${at}が2着に多い（${A().pct(best.p, 0)}）</span></li>`;
    }).join("");
    const moved = c === n ? "" : `<p class="tk-sub">${n}号艇は展示で${c}コースに入ったため、${c}コースの成績で計算しています。</p>`;
    const early = (r.f || []).some((x) => x && x[0]) ? "" : "展示前のため、艇番どおりのコースに入るとして計算しています。";
    return {
      main: `<h4>${n}号艇の勝ち方（過去3年の傾向）</h4>${moved}<ul class="tk-ways">${items}</ul>`,
      note: `<p class="tk-sub">勝ち方：${v.name}の${c}コースが勝った過去3年の${w.n.toLocaleString("ja-JP")}レースと、全国の成績から計算。2着に多い艇は全国の成績で、選手の違いは入っていません。このレースの2着は、予測のほうを見てください。${early}</p>`,
    };
  }

  // 2着に来る確率（高い順）
  const secondOf = (r, n, g) => [1, 2, 3, 4, 5, 6].filter((k) => k !== n && !(r.scratched || []).includes(k))
    .map((k) => ({ k, p: g.rows.filter((x) => x.b[1] === k).reduce((a, x) => a + x.p, 0) })).sort((a, b) => b.p - a.p);

  function body(r, v, n) {
    const { pct, boat } = A();
    const g = given(r, n);
    const second = secondOf(r, n, g);
    const win = new Set((r.res && r.res.sanrentan) || []);
    const fin = r.fin || [];
    const sep = '<span class="sep" aria-hidden="true">-</span>';
    const actual = fin.length
      ? `<p class="tk-actual">${fin[0] === n ? `実際に${n}号艇が1着でした${r.kt ? `（決まり手：${r.kt}）` : ""}。` : `実際の1着は${fin[0]}号艇でした。`}</p>` : "";
    const row = (x) => `<li>${boat(x.k)}<span class="bar" aria-hidden="true"><span style="width:${x.p * 100}%"></span></span><span class="tk-num">${pct(x.p)}</span></li>`;
    const w = waysHtml(r, v, n);
    return `${actual}${w.main}<h4>このレースで2着に来る確率（予測）</h4><ul class="tk-second">${second.slice(0, 3).map(row).join("")}</ul>` +
      `<h4>このレースで出やすい並び（予測の上位3組）</h4><ol class="tk-orders">` +
      g.rows.slice(0, 3).map((x) => `<li${win.has(x.i) ? ' class="hit"' : ""}><span class="pair">${x.b.map(boat).join(sep)}</span><span class="tk-num">${pct(x.p)}</span>${win.has(x.i) ? '<span class="hit-tag">正解</span>' : ""}</li>`).join("") +
      `</ol><details class="tk-more"${more ? " open" : ""}><summary>2着の残りの艇と計算のしかたを見る</summary>` +
      `<ul class="tk-second">${second.slice(3).map(row).join("")}</ul>` +
      `<p class="tk-sub">予測：${n}号艇が1着の場合を100%とした確率です。` +
      (table ? `過去1年、${n}号艇が勝ったレースのうち、上位3組に正解が入ったのは${pct(table.hit3[n - 1], 0)}でした。` : "") + `</p>${w.note}</details>`;
  }

  // ボタンの中は幅が狭いので整数。1%未満は「<1%」
  const short = (p) => (p < 0.005 ? '<span aria-hidden="true">&lt;1%</span><span class="sr-only">1%未満</span>' : A().pct(p, 0));

  function draw() {
    const { r, v, key } = now;
    const gone = r.scratched || [];
    const wins = [1, 2, 3, 4, 5, 6].map((n) => given(r, n).win);
    const first = (r.fin || [])[0];
    if (picked.key !== key) picked = { key, n: null };
    const n = picked.n || first || wins.indexOf(Math.max(...wins)) + 1;
    $("tk-boats").innerHTML = wins.map((p, i) => `<button type="button" data-n="${i + 1}" aria-pressed="${i + 1 === n}"${gone.includes(i + 1) ? " disabled" : ""}>` +
      `${A().boat(i + 1)}<span>${gone.includes(i + 1) ? "欠場" : '<span class="sr-only">1着の確率 </span>' + short(p)}</span></button>`).join("");
    $("tk-body").innerHTML = body(r, v, n);
  }

  function render(r, v, date) {
    const ok = Boolean(r && r.p && r.p.sanrentan && !r.void);
    $("tenkai").hidden = !ok;
    now = ok ? { r, v, key: `${date}_${v.code}_${r.no}` } : null;
    if (ok) draw();
  }

  $("tk-boats").addEventListener("click", (e) => {
    const b = e.target.closest("button[data-n]");
    if (!b || !now) return;
    picked = { key: now.key, n: Number(b.dataset.n) };
    draw();
    const top = secondOf(now.r, picked.n, given(now.r, picked.n))[0];
    $("tk-live").textContent = `${picked.n}号艇が1着の場合を表示しました。2着は${top.k}号艇が${A().pct(top.p)}で最も高いです。`;
    $("tk-boats").querySelector(`[data-n="${picked.n}"]`).focus({ preventScroll: true });
  });

  $("tk-body").addEventListener("toggle", (e) => { if (e.target.isConnected) more = e.target.open; }, true);

  fetch("tenkai.json", { cache: "no-cache" }).then((x) => (x.ok ? x.json() : null)).then((x) => { table = x; if (now) draw(); if (window.BoatTwo) window.BoatTwo.redraw(); }).catch(() => {});
  window.BoatTenkai = { render, names };
})();
