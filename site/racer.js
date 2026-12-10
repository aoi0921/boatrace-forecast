/* 選手の成績（選手名をタップすると開く。CLAUDE.md「選手の成績」）
   data/racers/<日付>.json（src/boatrace/racer_stats.py が、過去の競走成績から自分で数えた数字）を読む。
   公式の出走表の数字（全国勝率・モーター2連率など）は扱わない。
   window.BoatApp（app.js）の state / esc / pct を使う。 */
(function () {
  "use strict";
  const $ = (id) => document.getElementById(id);
  const A = () => window.BoatApp;
  const cache = new Map(); // 日付 → データ（読み込み中は Promise）
  const FEW = 10;          // これより少ない出走数は割合でなく回数で示す（「参考」）
  let openerBoat = null; // 閉じたときにフォーカスを戻す号艇（毎分の描き直しでボタンが作り直されても探し直せるように）

  function load(day) {
    if (!cache.has(day)) {
      cache.set(day, fetch(`data/racers/${day}.json`, { cache: "no-cache" })
        .then((r) => (r.ok ? r.json() : null)).catch(() => null));
    }
    return cache.get(day);
  }

  const ymd = (iso) => `${iso.slice(0, 4)}年${Number(iso.slice(5, 7))}月${Number(iso.slice(8, 10))}日`;
  const rate = (k, n) => (!n ? "—" : k === 0 ? "0%" : A().pct(k / n, 1));
  // 数が少ないとき（FEW 未満）は割合を出さず回数で書く（「1走で100%」のような誤解を避ける）
  const cell = (k, n, unit) => (n > 0 && n < FEW ? `<span class="rs-cnt">${k}回</span>` : rate(k, n));
  const SIGN = { F: "フライング", L: "出遅れ", S: "失格", K: "欠場" };

  function body(d, x, boatNo, venue) {
    const { esc } = A();
    const s = d && d.racers[String(x.t)];
    if (!s) return `<p class="rs-empty">直近1年の成績がまだありません（データに無い選手です）。</p>`;
    const [n, w, t2, st] = s.s;
    let html = `<h4 class="rs-h rs-h--first">直近1年の成績<small>このサイトの集計</small></h4>` +
      `<p class="rs-warn">※公式の「勝率」（着順の得点の平均）とは別の数字です。</p>` +
      `<dl class="rs-sum">` +
      `<div><dt>出走</dt><dd>${n}<small>走</small></dd></div>` +
      `<div><dt>1着率</dt><dd>${rate(w, n)}</dd></div>` +
      `<div><dt>2着以内率</dt><dd>${rate(t2, n)}</dd></div>` +
      `<div><dt>スタート</dt><dd>${st != null ? `${st.toFixed(2)}<small>秒</small>` : "—"}</dd><dd class="rs-sub">平均。0に近いほど早い</dd></div></dl>`;
    const small = s.c.some(([cn]) => cn > 0 && cn < FEW);
    html += `<h4 class="rs-h">進入コース別<small>スタート時に内側から何番目に並んだか</small></h4>` +
      `<table class="rs-table"><caption class="sr-only">進入コース別の成績</caption>` +
      `<thead><tr><th scope="col">コース</th><th scope="col">出走</th><th scope="col">1着率</th><th scope="col">2着以内率</th></tr></thead><tbody>` +
      s.c.map(([cn, cw, ct], i) => `<tr${i + 1 === boatNo ? ' class="rs-mine"' : ""}><th scope="row">${i + 1}コース` +
        `${i + 1 === boatNo ? `<small>今回の${boatNo}号艇</small>` : ""}${cn > 0 && cn < FEW ? '<span class="rs-tag">参考</span>' : ""}</th>` +
        `<td>${cn}</td><td>${cell(cw, cn)}</td><td>${cell(ct, cn)}</td></tr>`).join("") +
      `</tbody></table><p class="rs-note">ふつうは号艇と同じコースに入りますが、変わることもあります。` +
      (small ? `出走が${FEW}走未満のコースは「参考」とし、割合ではなく回数で示しています。` : "") + `</p>`;
    const [vn, vw, vt] = s.v;
    html += `<h4 class="rs-h">${esc(venue)}での成績</h4>` +
      (!vn ? `<p class="rs-line">直近1年は${esc(venue)}での出走がありません。</p>`
        : vn < FEW ? `<p class="rs-line">${vn}走して1着${vw}回・2着以内${vt}回<span class="rs-tag">参考</span></p>`
          : `<p class="rs-line">出走 ${vn}・1着率 ${rate(vw, vn)}・2着以内率 ${rate(vt, vn)}</p>`);
    if (s.l10.length) {
      const signs = [...new Set(s.l10.filter((m) => !/\d/.test(m)))].filter((m) => SIGN[m]);
      html += `<h4 class="rs-h">直近${s.l10.length}走の着順<small>左が新しい・1着＝塗り、2着＝枠</small></h4><ol class="rs-last">` +
        s.l10.map((m) => `<li class="${m === "1" ? "rs-1" : m === "2" ? "rs-2" : /\d/.test(m) ? "" : "rs-x"}">${esc(m)}</li>`).join("") + "</ol>" +
        (signs.length ? `<p class="rs-note">${signs.map((m) => `${m}＝${SIGN[m]}`).join("、")}</p>` : "");
    }
    const mo = d.motors[`${A().state.venue}-${x.m}`];
    html += `<h4 class="rs-h">モーター（${x.m != null ? `${x.m}号機` : "番号なし"}）<small>${esc(venue)}・直近90日</small></h4>` +
      (!(mo && mo[0]) ? `<p class="rs-line">直近90日の成績がありません。</p>`
        : (mo[0] < FEW ? `<p class="rs-line">${mo[0]}走して2着以内${mo[1]}回<span class="rs-tag">参考</span>`
          : `<p class="rs-line">出走 ${mo[0]}・2着以内率 ${rate(mo[1], mo[0])}`) +
          `<small class="rs-ref">6艇のうち2艇が2着以内なので、平均は約33%</small></p>`);
    html += `<p class="rs-note">期間：${ymd(d.from)}〜${ymd(d.to)}。フライングなどは出走に数え、1着・2着以内には入れていません。</p>`;
    return html;
  }

  async function open(boatNo) {
    const { state, esc } = A();
    const v = state.day && state.day.venues.find((x) => x.code === state.venue);
    const r = v && v.races.find((x) => x.no === state.race);
    const x = r && r.boats && r.boats[boatNo - 1];
    if (!x) return;
    openerBoat = boatNo;
    const dlg = $("racer-dlg");
    $("rs-title").innerHTML = `<span class="boat b${boatNo}">${boatNo}</span><span class="sr-only">号艇</span>${esc(x.n || "—")}` +
      (x.c ? `<span class="rcls">${esc(x.c)}</span>` : "");
    $("rs-body").innerHTML = '<p class="rs-empty">読み込み中…</p>';
    if (!dlg.open) dlg.showModal();
    const d = await load(state.date);
    $("rs-body").innerHTML = d ? body(d, x, boatNo, v.name) : '<p class="rs-empty">この日の選手の成績はまだありません。</p>';
  }

  function init() {
    const dlg = $("racer-dlg");
    if (!dlg) return;
    $("racers").addEventListener("click", (e) => {
      const b = e.target.closest(".rbtn");
      if (b) open(Number(b.dataset.boat));
    });
    $("rs-close").addEventListener("click", () => dlg.close());
    $("rs-close2").addEventListener("click", () => dlg.close());
    dlg.addEventListener("click", (e) => { if (e.target === dlg) dlg.close(); }); // 外側をタップしたら閉じる
    dlg.addEventListener("close", () => {
      const b = $("racers").querySelector(`.rbtn[data-boat="${openerBoat}"]`);
      if (b) b.focus();
      else { const h = $("h-racers"); h.setAttribute("tabindex", "-1"); h.focus(); }
    });
  }

  window.BoatRacer = { open };
  if (document.readyState === "loading") document.addEventListener("DOMContentLoaded", init);
  else init();
})();
