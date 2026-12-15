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
  let back = null; // 閉じたときにフォーカスを戻す先を探す関数（毎分の描き直しでボタンが作り直されても探し直せるように）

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

  const VNAME = (d, code) => (d.vn && d.vn[code]) || `場${code}`;
  const AFF = 5; // 全体との差がこのポイント以上なら「良いほう／よくないほう」

  // レース場との相性：この場の成績と全体の2着以内率の差。全場の一覧は開いて見る
  function affinity(d, s, venue) {
    const { esc } = A();
    const [n, , t2] = s.s;
    const base = n ? t2 / n : 0;
    const code = String(A().state.venue);
    const vs = s.vs || {};
    const diff = (x) => Math.round((x[2] / x[0] - base) * 1000) / 10;
    const sign = (v) => `${v > 0 ? "+" : v < 0 ? "−" : "±"}${Math.abs(v).toFixed(1)}`;
    const word = (v) => (v >= AFF ? "良いほう" : v <= -AFF ? "よくないほう" : "ふつう");
    const here = vs[code] || [0, 0, 0];
    let html = `<h4 class="rs-h">レース場との相性<small>この選手の全場平均（2着以内率 ${rate(t2, n)}）と比べる</small></h4>`;
    if (!here[0]) html += `<p class="rs-line">直近1年は${esc(venue)}での出走がありません。</p>`;
    else if (here[0] < FEW) html += `<p class="rs-line">${esc(venue)}：${here[0]}走して1着${here[1]}回・2着以内${here[2]}回<span class="rs-tag">参考</span></p>`;
    else {
      const v = diff(here);
      html += `<p class="rs-line">${esc(venue)}：出走 ${here[0]}・1着率 ${rate(here[1], here[0])}・2着以内率 ${rate(here[2], here[0])}` +
        `<span class="rs-aff rs-aff--${v >= AFF ? "good" : v <= -AFF ? "bad" : "mid"}">${v >= AFF ? "▲" : v <= -AFF ? "▼" : ""}相性：${word(v)}（この場では平均より${sign(v)}ポイント）</span></p>`;
    }
    const rows = Object.entries(vs).map(([c, x]) => ({ c, x }));
    if (rows.length > 1) {
      rows.sort((a, b) => (b.x[0] >= FEW) - (a.x[0] >= FEW) || (a.x[0] >= FEW ? b.x[2] / b.x[0] - a.x[2] / a.x[0] : b.x[0] - a.x[0]));
      html += `<details class="rs-more"><summary>走った全${rows.length}場との相性を見る</summary><div class="rs-scroll" role="region" aria-label="場ごとの成績">` +
        `<table class="rs-table"><caption class="sr-only">場ごとの成績（2着以内率の高い順）</caption><thead><tr><th scope="col">場</th><th scope="col">走</th>` +
        `<th scope="col">1着率</th><th scope="col">2着内</th><th scope="col">差</th></tr></thead><tbody>` +
        rows.map(({ c, x }) => `<tr${c === code ? ' class="rs-mine"' : ""}><th scope="row">${esc(VNAME(d, c))}${c === code ? "<small>今回</small>" : ""}` +
          `</th><td>${x[0]}${x[0] < FEW ? '<span class="rs-tag rs-tag--s">参考</span>' : ""}</td><td>${cell(x[1], x[0])}</td><td>${cell(x[2], x[0])}</td>` +
          `<td>${x[0] < FEW ? "—" : sign(diff(x))}</td></tr>`).join("") +
        `</tbody></table></div><p class="rs-note">走＝出走数、2着内＝2着以内率、差＝この選手の全場平均との差（ポイント）。2着以内率の高い順。出走が${FEW}走未満の場は回数で示し、下にまとめています。</p></details>`;
    }
    return html;
  }

  // 場の傾向：その場の進入コース別、級別×進入コースの1着率（全国と比べる）
  const MIN_K = 30; // これより少ない欄は割合を出さない
  function kTable(k, label, marks) {
    const cls = ["A1", "A2", "B1", "B2"];
    marks = marks || {}; // "級別-コース" → 印の文字（今回の号艇・最高）
    return `<div class="rs-scroll" role="region" aria-label="${label}"><table class="rs-table rs-table--k"><caption class="sr-only">${label}</caption>` +
      `<thead><tr><th scope="col">級別</th>${[1, 2, 3, 4, 5, 6].map((c) => `<th scope="col">${c}コース</th>`).join("")}</tr></thead><tbody>` +
      cls.map((c) => `<tr><th scope="row">${c}</th>` + k[c].map(([n, w], i) => {
        const m = marks[`${c}-${i + 1}`];
        const tag = m ? `<span class="rs-mark">${m}</span>` : "";
        if (n < MIN_K) return `<td class="rs-zero${m ? " rs-marked" : ""}">${tag}—</td>`;
        const r = w / n;
        return `<td class="${m ? "rs-marked" : ""}" style="background:color-mix(in srgb, var(--hit) ${Math.min(45, Math.round(r * 60))}%, transparent)">${tag}${Math.round(r * 100)}%</td>`;
      }).join("") + "</tr>").join("") + `</tbody></table></div>`;
  }
  function best(k, skip1) {
    let top = null;
    for (const c of ["A1", "A2", "B1", "B2"]) k[c].forEach(([n, w], i) => {
      if (n >= MIN_K && !(skip1 && i === 0) && (!top || w / n > top.r)) top = { c, i: i + 1, r: w / n };
    });
    return top;
  }
  function venueBody(d, venue) {
    const { esc } = A();
    const v = d.venues && d.venues[String(A().state.venue)];
    if (!v) return `<p class="rs-empty">この場の集計がまだありません。</p>`;
    const N = d.nation;
    const b1 = best(v.k, false), b2 = best(v.k, true);
    const diffs = v.c.map(([n, w], i) => (n ? (w / n - N.c[i][1] / N.c[i][0]) * 100 : 0));
    let mi = 0;
    diffs.forEach((x, i) => { if (Math.abs(x) > Math.abs(diffs[mi])) mi = i; });
    const p0 = (x) => Math.round(x * 100);
    const hi = diffs.map((x, i) => (x >= 3 && i !== mi ? i + 1 : 0)).filter(Boolean);
    const lo = diffs.map((x, i) => (x <= -3 && i !== mi ? i + 1 : 0)).filter(Boolean);
    const lead = Math.abs(diffs[mi]) < 3 ? `${esc(venue)}のコース別の1着率は、全国とほぼ同じです。`
      : `${esc(venue)}は<b>${mi + 1}コースが${diffs[mi] < 0 ? "勝ちにくい" : "勝ちやすい"}場</b>です（1着率${p0(v.c[mi][1] / v.c[mi][0])}%、` +
        `全国${p0(N.c[mi][1] / N.c[mi][0])}%より${Math.abs(Math.round(diffs[mi]))}ポイント${diffs[mi] < 0 ? "低い" : "高い"}）。` +
        (hi.length ? `${hi.join("・")}コースは全国より高め。` : "") + (lo.length ? `${lo.join("・")}コースは全国より低め。` : "");
    let html = `<p class="rs-lead">${lead}</p>` + (b1 ? `<p class="rs-line">級別で見ると、いちばん1着率が高いのは${b1.c}級の${b1.i}コース（${p0(b1.r)}%）` +
      (b2 ? `、1コース以外では${b2.c}級の${b2.i}コース（${p0(b2.r)}%）` : "") + `です。</p>` : "");
    html += `<h4 class="rs-h">進入コース別<small>スタート時に内側から何番目に並んだか</small></h4><table class="rs-table"><caption class="sr-only">進入コース別の1着率と2着以内率</caption>` +
      `<thead><tr><th scope="col">コース</th><th scope="col">1着率</th><th scope="col">全国の1着率</th><th scope="col">2着以内率</th></tr></thead><tbody>` +
      v.c.map(([n, w, t], i) => {
        const g = N.c[i], dv = n ? Math.round((w / n - g[1] / g[0]) * 1000) / 10 : 0;
        return `<tr><th scope="row">${i + 1}コース</th><td>${rate(w, n)}` +
          (Math.abs(dv) >= 3 ? `<small class="rs-diff">${dv > 0 ? "▲" : "▼"}${Math.abs(dv).toFixed(1)}<span class="sr-only">ポイント全国より${dv > 0 ? "高い" : "低い"}</span></small>` : "") +
          `</td><td>${rate(g[1], g[0])}</td><td>${rate(t, n)}</td></tr>`;
      }).join("") + `</tbody></table><p class="rs-note">▲▼＝全国より3ポイント以上高い・低い（数字はその差）。</p>`;
    const marks = {};
    const race = A().state.day.venues.find((x) => x.code === A().state.venue).races.find((x) => x.no === A().state.race);
    if (b1) marks[`${b1.c}-${b1.i}`] = "★";
    ((race && race.boats) || []).forEach((bt, i) => { if (bt.c) marks[`${bt.c}-${i + 1}`] = String(i + 1); });
    html += `<h4 class="rs-h">級別×コースの1着率<small>級別：A1がいちばん上、B2がいちばん下</small></h4>` + kTable(v.k, `${venue}の級別×コースの1着率`, marks) +
      `<p class="rs-note">色が濃いほど1着率が高い。枠の数字＝このレースの号艇（その級の選手が号艇と同じコースに入った場合）、★＝いちばん高い欄。` +
      `—＝出走が${MIN_K}走未満で、割合を出していない欄。</p>`;
    html += tideBlock(race);
    const n1 = best(N.k, false), n2 = best(N.k, true);
    html += `<details class="rs-more"><summary>全国の級別×コースの1着率を見る</summary>` +
      `<p class="rs-line">全国でいちばん高いのは${n1.c}級の${n1.i}コース（${Math.round(n1.r * 100)}%）、1コース以外では${n2.c}級の${n2.i}コース（${Math.round(n2.r * 100)}%）。</p>` +
      kTable(N.k, "全国の級別×コースの1着率") + `</details>`;
    html += `<p class="rs-note">期間：${ymd(d.from)}〜${ymd(d.to)}。このサイトが過去の結果から数えた数字です（公式の「勝率」とは別）。` +
      `級別はそのレースの番組表のもの、コースは実際に入ったコースです。</p>`;
    return html;
  }

  // 潮の状態別の1コースの成績（大村だけ。tide_info.py が日のデータに書き足す）
  function tideBlock(race) {
    const { state, esc } = A();
    const vv = state.day.venues.find((x) => x.code === state.venue);
    const t = vv && vv.tide;
    if (!t) return "";
    const now = race && race.tide ? race.tide.s : "";
    return `<h4 class="rs-h">潮の状態別の1コースの成績<small>締切予定のころの潮で分けた</small></h4><table class="rs-table"><caption class="sr-only">潮の状態別の1コースの1着率と2着以内率</caption>` +
      `<thead><tr><th scope="col">潮</th><th scope="col">レース数</th><th scope="col">1着率</th><th scope="col">2着以内率</th></tr></thead><tbody>` +
      t.states.map(([s, n, w, t2]) => `<tr${s === now ? ' class="rs-mine"' : ""}><th scope="row">${esc(s)}${s === now ? '<span class="rs-tag">このレース<span class="sr-only">の締切のころの潮</span></span>' : ""}</th>` +
        `<td>${n}</td><td>${rate(w, n)}</td><td>${rate(t2, n)}</td></tr>`).join("") +
      `<tr><th scope="row">潮を問わず</th><td>${t.all[0]}</td><td>${rate(t.all[1], t.all[0])}</td><td>${rate(t.all[2], t.all[0])}</td></tr></tbody></table>` +
      `<p class="rs-note">満潮付近・干潮付近＝満潮・干潮の前後1時間半。上げ潮＝満ちていく途中、下げ潮＝引いていく途中。期間：${ymd(t.from)}〜${ymd(t.to)}。予測には使っていない参考の数字です。` +
      `潮は気象庁の佐世保の推算潮位をもとに、大村は佐世保より30分遅れとして計算した目安です（出典：気象庁）。</p>`;
  }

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
    if (s.cf) {
      html += `<h4 class="rs-h">コース別の着順<small>何着が何回か</small></h4><div class="rs-scroll" role="region" aria-label="コース別の着順の回数">` +
        `<table class="rs-table rs-table--fin"><caption class="sr-only">コース別の着順の回数</caption><thead><tr><th scope="col">コース</th>` +
        [1, 2, 3, 4, 5, 6].map((k) => `<th scope="col"${k < 3 ? ' class="rs-good"' : ""}>${k}着</th>`).join("") + `<th scope="col">失格など</th></tr></thead><tbody>` +
        s.cf.map((row, i) => `<tr${i + 1 === boatNo ? ' class="rs-mine"' : ""}><th scope="row">${i + 1}コース</th>` +
          row.map((k, j) => `<td${k && j < 2 ? ' class="rs-good"' : ""}>${k || '<span class="rs-zero">0</span>'}</td>`).join("") + "</tr>").join("") +
        `</tbody></table></div><p class="rs-note">1着・2着の列は太字。</p>`;
    }
    html += affinity(d, s, venue);
    const mo = d.motors[`${A().state.venue}-${x.m}`];
    html += `<h4 class="rs-h">モーター（${x.m != null ? `${x.m}号機` : "番号なし"}）<small>${esc(venue)}・直近90日</small></h4>` +
      (!(mo && mo[0]) ? `<p class="rs-line">直近90日の成績がありません。</p>`
        : (mo[0] < FEW ? `<p class="rs-line">${mo[0]}走して2着以内${mo[1]}回<span class="rs-tag">参考</span>`
          : `<p class="rs-line">出走 ${mo[0]}・2着以内率 ${rate(mo[1], mo[0])}`) +
          `<small class="rs-ref">6艇のうち2艇が2着以内なので、平均は約33%</small></p>`);
    // 直近1年の全着順（新しい順）。1行＝10走、1行目が直近10走。古い形のデータ（la が無い）は直近10走だけ
    const all = s.la ? s.la.split("") : s.l10;
    if (all.length) {
      const isNum = (m) => /\d/.test(m);
      const signs = [...new Set(all.filter((m) => !isNum(m)))].filter((m) => SIGN[m]);
      const cnt = (m) => all.filter((x) => x === m).length;
      const other = all.filter((m) => !isNum(m)).length;
      const word = (m) => (isNum(m) ? `${m}着` : SIGN[m] || m);
      const chip = (m) => `<li class="${m === "1" ? "rs-1" : m === "2" ? "rs-2" : isNum(m) ? "" : "rs-x"}">${esc(m)}</li>`;
      const rows = [];
      for (let i = 0; i < all.length; i += 10) rows.push(all.slice(i, i + 10));
      html += `<h4 class="rs-h">直近1年の全着順（${all.length}走）</h4>` +
        `<table class="rs-table rs-table--cnt"><caption class="sr-only">着順ごとの回数</caption><thead><tr>` +
        [1, 2, 3, 4, 5, 6].map((k) => `<th scope="col"${k < 3 ? ' class="rs-good"' : ""}>${k}着</th>`).join("") + `<th scope="col">失格など</th></tr></thead>` +
        `<tbody><tr>${[1, 2, 3, 4, 5, 6].map((k) => `<td${k < 3 ? ' class="rs-good"' : ""}>${cnt(String(k))}</td>`).join("")}<td>${other}</td></tr></tbody></table>` +
        `<p class="sr-only">直近10走は新しい順に${all.slice(0, 10).map(word).join("、")}。</p>` +
        `<p class="rs-legend" aria-hidden="true"><span class="rs-sw rs-1">1</span>1着　<span class="rs-sw rs-2">2</span>2着　<span class="rs-sw rs-x">F</span>失格など　左上が新しい</p>` +
        `<div class="rs-grid" aria-hidden="true">` +
        rows.map((r, i) => (i === 0 ? '<p class="rs-sep rs-sep--first">直近10走</p>' : i === 1 ? '<p class="rs-sep">それより前</p>' : "") +
          `<div class="rs-row"><span class="rs-idx">${i * 10 + 1}〜${i * 10 + r.length}</span><ol class="rs-last rs-last--all">${r.map(chip).join("")}</ol></div>`).join("") +
        `</div>` + (signs.length ? `<p class="rs-note">${signs.map((m) => `${m}＝${SIGN[m]}`).join("、")}</p>` : "");
    }
    html += `<p class="rs-note">期間：${ymd(d.from)}〜${ymd(d.to)}。フライングなどは出走に数え、1着・2着以内には入れていません。</p>`;
    return html;
  }

  function shown() {
    const body = $("rs-body");
    body.removeAttribute("aria-busy");
    const fit = () => body.querySelectorAll(".rs-scroll").forEach((el) => {
      if (el.scrollWidth > el.clientWidth) el.setAttribute("tabindex", "0"); else el.removeAttribute("tabindex");
    });
    fit();
    body.querySelectorAll("details").forEach((dt) => dt.addEventListener("toggle", fit));
    $("rs-title").focus();
  }
  function loading() {
    $("rs-body").setAttribute("aria-busy", "true");
    $("rs-body").innerHTML = '<p class="rs-empty">読み込み中…</p>';
  }

  async function open(boatNo) {
    const { state, esc } = A();
    const v = state.day && state.day.venues.find((x) => x.code === state.venue);
    const r = v && v.races.find((x) => x.no === state.race);
    const x = r && r.boats && r.boats[boatNo - 1];
    if (!x) return;
    back = () => $("racers").querySelector(`.rbtn[data-boat="${boatNo}"]`);
    const dlg = $("racer-dlg");
    $("rs-title").innerHTML = `<span class="boat b${boatNo}">${boatNo}</span><span class="sr-only">号艇</span>${esc(x.n || "—")}` +
      (x.c ? `<span class="rcls">${esc(x.c)}</span>` : "");
    loading();
    if (!dlg.open) dlg.showModal();
    const d = await load(state.date);
    $("rs-body").innerHTML = d ? body(d, x, boatNo, v.name) : '<p class="rs-empty">この日の選手の成績はまだありません。</p>';
    shown();
  }

  async function openVenue() {
    const { state, esc } = A();
    const v = state.day && state.day.venues.find((x) => x.code === state.venue);
    if (!v) return;
    back = () => $("venue-trend-btn");
    const dlg = $("racer-dlg");
    $("rs-title").textContent = `${v.name}の傾向`;
    loading();
    if (!dlg.open) dlg.showModal();
    dlg.scrollTop = 0;
    const d = await load(state.date);
    $("rs-body").innerHTML = d ? venueBody(d, v.name) : '<p class="rs-empty">この日の集計はまだありません。</p>';
    shown();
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
    $("venue-trend-btn").addEventListener("click", openVenue);
    dlg.addEventListener("click", (e) => { if (e.target === dlg) dlg.close(); }); // 外側をタップしたら閉じる
    dlg.addEventListener("close", () => {
      const b = back && back();
      if (b) b.focus();
      else { const h = $("h-racers"); h.setAttribute("tabindex", "-1"); h.focus(); }
    });
  }

  window.BoatRacer = { open, openVenue };
  if (document.readyState === "loading") document.addEventListener("DOMContentLoaded", init);
  else init();
})();
