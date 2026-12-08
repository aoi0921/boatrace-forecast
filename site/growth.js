/* 予想AI 段階4：成長記録（docs/yoso_ai.md）
   data/growth.json（記録＝反省・対策・学び直し・決まりの変更、推移＝公開後の答え合わせの月別集計）を表示する。
   比べる基準として、過去1年の答え合わせ（index.json）を表の先頭に置く。払戻・回収率は扱わない。
   window.BoatApp（app.js）の state / esc / pct / BETS を使う。 */
(function () {
  "use strict";
  const $ = (id) => document.getElementById(id);
  const A = () => window.BoatApp;
  let data = null;

  const STATUS = { 採用: "ok", 不採用: "ng", 反映待ち: "wait", 見送り: "ng", 記録: "note" };
  const SMALL = 300; // これより少ないレース数の月は、割合より件数を主に見せる（ぶれが大きいため）
  // 月の中は「反省 → 対策（採用 → 反映待ち → 不採用） → 決まりの変更 → 学び直し」の流れで読めるように並べる
  const KIND = { 反省: 0, 対策: 1, 決まりの変更: 2, 学び直し: 3 };
  const ST = { 採用: 0, 反映待ち: 1, 不採用: 2, 見送り: 3, 記録: 4 };

  const monthText = (m) => `${m.slice(0, 4)}年${Number(m.slice(5, 7))}月`;
  const md = (iso) => `${Number(iso.slice(5, 7))}月${Number(iso.slice(8, 10))}日`;
  const sl = (iso) => `${Number(iso.slice(5, 7))}/${Number(iso.slice(8, 10))}`;
  const span = (m) => (m.days === 1 ? `${sl(m.from)}の1日分` : `${sl(m.from)}〜${sl(m.to)}の${m.days}日分`);
  const rate = (hit, n) => (n ? A().pct(hit / n, 1) : "—");
  // 数が少ないときは件数を主に、割合を小さく
  const cell = (hit, n, few) => (!n ? "—" : few ? `${hit}/${n}<small>${rate(hit, n)}</small>` : `${rate(hit, n)}<small>${hit}/${n}</small>`);

  function tableRows(bt) {
    const { state, pct } = A();
    const info = state.index && state.index.bet_types.find((b) => b.key === bt);
    const ana = state.index && state.index.ana && state.index.ana.bet_types[bt];
    const rows = [];
    if (info) {
      rows.push(`<tr class="growth-base"><th scope="row">過去1年の検証<small>公開前／${info.valid.races.toLocaleString("ja-JP")}R</small></th>` +
        `<td>${info.recommended && info.recommended.hit_rate != null ? pct(info.recommended.hit_rate, 1) : "—"}</td>` +
        `<td>${pct(info.valid.top1, 1)}</td><td>${ana ? pct(ana.all.ana_hit, 1) : "—"}</td></tr>`);
    }
    for (const m of data.months.slice().reverse()) {
      const b = m.bets[bt];
      if (!b) continue;
      const few = b.races < SMALL;
      rows.push(`<tr><th scope="row">${monthText(m.month)}<small>${span(m)}／${b.races.toLocaleString("ja-JP")}R</small></th>` +
        `<td>${cell(b.rec_hit, b.rec_races, few)}</td><td>${cell(b.top1, b.races, few)}</td><td>${cell(b.ana_hit, b.ana_races, few)}</td></tr>`);
    }
    return rows;
  }

  function item(e) {
    const esc = A().esc;
    const line = (label, text) => (text ? `<span class="growth-line"><b>${label}</b>${esc(text)}</span>` : "");
    const items = (e.items || []).length ? `<ul class="growth-items">${e.items.map((x) => `<li>${esc(x)}</li>`).join("")}</ul>` : "";
    const reflect = e.kind === "反省";
    // 札は状態（反省は種類そのものを札にする）。日付は1回だけ
    const tag = reflect ? "反省" : e.status;
    const when = e.adopted && e.adopted !== e.date ? `${md(e.date)}に記録・${md(e.adopted)}に採用`
      : e.adopted ? `${md(e.date)}に採用` : `${md(e.date)}`;
    const more = line("きっかけ：", e.why) + line("対策：", e.what) + items +
      line(reflect ? "結果：" : "検証：", e.check) + line("数字：", e.detail);
    return `<li class="growth-item"><span class="growth-head">` +
      `<span class="growth-status growth-status--${reflect ? "note" : STATUS[e.status] || "note"}">${esc(tag)}</span>` +
      `${reflect ? "" : `<span class="growth-kind">${esc(e.kind)}</span>`}${esc(e.title)}</span>` +
      `<span class="growth-date">${esc(when)}</span>` +
      (reflect ? "" : line("判断：", e.reason)) +
      (more ? `<details class="growth-more"${reflect ? " open" : ""}><summary>くわしく</summary>${more}</details>` : "") + `</li>`;
  }

  function renderLog() {
    const sorted = data.log.slice().sort((a, b) => b.date.slice(0, 7).localeCompare(a.date.slice(0, 7))
      || (KIND[a.kind] - KIND[b.kind]) || (ST[a.status] - ST[b.status]) || a.date.localeCompare(b.date));
    const byMonth = new Map();
    for (const e of sorted) {
      const m = e.date.slice(0, 7);
      if (!byMonth.has(m)) byMonth.set(m, []);
      byMonth.get(m).push(e);
    }
    // どの月も同じ作り（開閉できる）。最新の月だけ開いておく
    let html = "";
    let first = true;
    for (const [m, list] of byMonth) {
      html += `<details class="reflect-more growth-month"${first ? " open" : ""}><summary>${monthText(m)}の記録（${list.length}件）</summary>` +
        `<ol class="growth-list">${list.map(item).join("")}</ol></details>`;
      first = false;
    }
    $("growth-log").innerHTML = html;
  }

  function render() {
    const box = $("growth");
    if (!box || !data || !A() || !A().state.index) return;
    box.hidden = false;
    const { state, BETS } = A();
    const plans = data.log.filter((e) => e.kind === "対策");
    const n = (s) => plans.filter((e) => e.status === s).length;
    $("growth-sub").textContent = "反省ノートのずれから対策を考え、過去のデータで確かめて、良くなったものだけを採り入れます。" +
      `これまでに確かめた対策は${plans.length}件（採用${n("採用")}・反映待ち${n("反映待ち")}・不採用${n("不採用")}）です。`;
    $("growth-bet").textContent = BETS[state.bet].short;
    $("growth-tbody").innerHTML = tableRows(state.bet).join("");
    const m = data.months[data.months.length - 1];
    const b = m && m.bets[state.bet];
    const info = state.index.bet_types.find((x) => x.key === state.bet);
    const few = Boolean(b && b.races < SMALL && info && info.recommended);
    $("growth-few").hidden = !few;
    if (few) {
      $("growth-few").textContent = `公開後の答え合わせは、まだ${span(m)}（推奨は${b.rec_races}レース）です。` +
        `実力が過去1年と同じ${A().pct(info.recommended.hit_rate, 0)}でも、この数なら大きく上下するのがふつうなので、件数（当たり/レース数）で見てください。`;
    }
    $("growth-table-note").textContent = "公開後＝このサイトで公開した予測（締切時点）の答え合わせ。推奨＝推奨レースで予測1位の組が当たった割合。" +
      "1位＝全レースで予測1位の組が当たった割合。穴の候補＝本命を含まない上位3組のどれかが当たった割合。" +
      "対策を採用した日より前の予測には、その対策は入っていません。";
    renderLog();
  }

  // 予想AIの会話用：成長記録のまとめ（数字は件数で。少ないうちは割合を比べない）
  function answer() {
    if (!data) return ["成長記録はまだ読み込めていません。"];
    const esc = A().esc;
    const plans = data.log.filter((e) => e.kind === "対策");
    const ok = plans.filter((e) => e.status === "採用");
    const lines = [`これまでに対策を${plans.length}件確かめ、${ok.length}件を採用しました。`];
    if (ok.length) lines.push(`最近採用したもの：<b>${esc(ok[0].title)}</b>。${esc(ok[0].reason)}。`);
    const ng = plans.filter((e) => e.status === "不採用");
    if (ng.length) lines.push(`採用しなかったもの：${ng.slice(0, 2).map((e) => esc(e.title)).join("、")}${ng.length > 2 ? " など" : ""}。確かめて良くならなかった対策も、記録に残しています。`);
    const wait = data.log.filter((e) => e.status === "反映待ち");
    if (wait.length) lines.push(`反映待ち（検証では合格、本番への切り替えはこれから）：${wait.map((e) => esc(e.title)).join("、")}。`);
    const m = data.months[data.months.length - 1];
    const b = m && m.bets[A().state.bet];
    if (b) {
      lines.push(`${monthText(m.month)}の公開後の答え合わせ（${A().BETS[A().state.bet].short}・${span(m)}）：推奨は${b.rec_races}レース中${b.rec_hit}レース、` +
        `1位の組は${b.races}レース中${b.top1}レースが当たりました。` +
        (b.races < SMALL ? "まだ数が少ないので、過去1年の数字と比べられる段階ではありません。" : ""));
    }
    lines.push(`<button type="button" class="ai-jump" data-jump="h-growth">成長記録を見る</button>`);
    return lines;
  }

  async function load() {
    try {
      const res = await fetch("data/growth.json", { cache: "no-cache" });
      if (!res.ok) return;
      data = await res.json();
      render();
    } catch (e) { /* 成長記録が無くても、ほかの機能は動かす */ }
  }

  window.BoatGrowth = { render, answer, load };
  load();
})();
