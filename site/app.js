// ボートレース 確率予測サイト：data/index.json と data/<日付>.json を読み、選んだ券種・レースの全組み合わせを
// 予測確率の高い順に表示する。選択状態は URL の # に入れる（例: #d=2026-11-06&t=sanrentan&v=1&r=2）。
(function () {
  "use strict";

  const $ = (id) => document.getElementById(id);
  const fmt = (n) => n.toLocaleString("ja-JP");
  const reduceMotion = window.matchMedia("(prefers-reduced-motion: reduce)").matches;
  const FEW_RACES = 300; // 公開後の推奨レースがこれ未満の間は「参考値」と添える

  // 確率の表示：小さい値は桁を増やし、0.05%未満は「0.1%未満」とまとめる
  function pct(x, digits = 1) {
    if (x > 0 && x < 0.0005) return "0.1%未満";
    if (x >= 0.9995) return "100%";
    if (x < 0.01 && digits === 1) return (x * 100).toFixed(2) + "%";
    return (x * 100).toFixed(digits) + "%";
  }

  // 組み合わせの並びは、データ側（Python の itertools）と同じ辞書順
  function combinations(k) {
    const out = [];
    const rec = (start, acc) => {
      if (acc.length === k) return out.push(acc);
      for (let i = start; i <= 6; i++) rec(i + 1, acc.concat(i));
    };
    rec(1, []);
    return out;
  }
  function permutations3() {
    const out = [];
    for (let a = 1; a <= 6; a++)
      for (let b = 1; b <= 6; b++)
        for (let c = 1; c <= 6; c++) if (a !== b && b !== c && a !== c) out.push([a, b, c]);
    return out;
  }

  // 券種ごとの表示ルール。sep は公式の書き方（順不同は「=」、順番どおりは「-」）
  const BETS = {
    nirenpuku: {
      boats: combinations(2), sep: "=", short: "2連複",
      desc: "1着と2着になる2艇を当てる買い方です（順番は問いません）。",
      hint: "1=3 は「1号艇と3号艇が1着・2着（順番は問わない）」という意味です。",
      baseline: "1=2",
    },
    sanrenpuku: {
      boats: combinations(3), sep: "=", short: "3連複",
      desc: "1〜3着になる3艇を当てる買い方です（順番は問いません）。",
      hint: "1=2=4 は「1号艇・2号艇・4号艇が1〜3着（順番は問わない）」という意味です。",
      baseline: "1=2=3",
    },
    sanrentan: {
      boats: permutations3(), sep: "-", short: "3連単",
      desc: "1着・2着・3着を順番どおりに当てる買い方です。",
      hint: "1-3-2 は「1着が1号艇、2着が3号艇、3着が2号艇」という意味です。",
      baseline: "1-2-3",
    },
  };
  const BET_KEYS = Object.keys(BETS);

  const state = { date: null, bet: "nirenpuku", venue: null, race: null, day: null, index: null };

  function readHash() {
    const p = new URLSearchParams(location.hash.slice(1));
    return { d: p.get("d"), t: p.get("t"), v: Number(p.get("v")) || null, r: Number(p.get("r")) || null };
  }

  function writeHash() {
    const p = new URLSearchParams();
    if (state.date) p.set("d", state.date);
    p.set("t", state.bet);
    if (state.venue) p.set("v", state.venue);
    if (state.race) p.set("r", state.race);
    history.replaceState(null, "", "#" + p.toString());
  }

  // 「2026-12-07T00:20」→「12月7日 0:20」
  function formatStamp(s) {
    const [d, t] = s.split("T");
    const [, m, day] = d.split("-").map(Number);
    const [hh, mm] = t.split(":");
    return `${m}月${day}日 ${Number(hh)}:${mm}`;
  }
  // 一覧の確率：画面は短く「<0.1%」、読み上げは「0.1%未満」
  const pctCell = (x) => (x > 0 && x < 0.0005 ? '<span aria-hidden="true">&lt;0.1%</span><span class="sr-only">0.1%未満</span>' : pct(x));

  function formatDate(iso) {
    const d = new Date(iso + "T00:00:00");
    const w = "日月火水木金土"[d.getDay()];
    const y = d.getFullYear() === new Date().getFullYear() ? "" : `${d.getFullYear()}年`; // 今年なら年を省く
    return `${y}${d.getMonth() + 1}月${d.getDate()}日（${w}）`;
  }

  async function getJSON(path) {
    const res = await fetch(path, { cache: "no-cache" });
    if (!res.ok) throw new Error(path + " を読めませんでした");
    return res.json();
  }

  function boat(n) {
    return `<span class="boat b${n}" aria-hidden="true">${n}</span><span class="sr-only">${n}号艇</span>`;
  }

  function scrollToEl(el, block) {
    el.scrollIntoView({ behavior: reduceMotion ? "auto" : "smooth", block });
  }

  // 荒れ度（are.js）。出さない日・レースは null
  const areOf = (r) => (window.BoatAre ? window.BoatAre.of(r, state.date, state.venue) : null);

  // ---- 並べ替え（CLAUDE.md「並べ替え」。選んだ並べ方は端末に覚えておく） ----
  const SORTS = {
    race: { key: "boat.sort.race", def: "no", opts: [["no", "番号順"], ["rec", "推奨を先に"], ["firm", "1位の確率順"], ["are", "荒れ度順"]] },
    combo: { key: null, def: "p", opts: [["p", "予測の高い順"], ["boat", "艇番の順"]] },
  };
  const memo = {}; // 覚えない並べ方（組み合わせ）はページを開いている間だけ持つ
  const sortOf = (k) => {
    if (!SORTS[k].key) return memo[k] || SORTS[k].def;
    try { const v = localStorage.getItem(SORTS[k].key); return SORTS[k].opts.some((o) => o[0] === v) ? v : SORTS[k].def; }
    catch (e) { return SORTS[k].def; }
  };
  function renderSortRow(id, k, onChange) {
    const box = document.getElementById(id);
    if (!box) return;
    const cur = sortOf(k);
    if (!box.dataset.ready) {
      box.innerHTML = '<span class="sort-label" aria-hidden="true">並べ方</span>' + SORTS[k].opts
        .map(([v, t]) => `<button type="button" data-sort="${v}"><span class="check" aria-hidden="true">✓</span>${t}</button>`).join("");
      box.addEventListener("click", (e) => {
        const b = e.target.closest("button[data-sort]");
        if (!b) return;
        if (!SORTS[k].key) memo[k] = b.dataset.sort;
        else try { localStorage.setItem(SORTS[k].key, b.dataset.sort); } catch (err) { /* 覚えられなくても並べ替えはする */ }
        onChange();
        b.focus();
      });
      box.dataset.ready = "1";
    }
    box.querySelectorAll("button").forEach((b) => b.setAttribute("aria-pressed", String(b.dataset.sort === cur)));
  }
  // 選んだ並べ方を読み上げ欄で知らせる
  function sayed(t) { const el = $("sort-live"); if (el) { el.textContent = ""; setTimeout(() => { el.textContent = t; }, 50); } }
  // レースのボタンの並び。硬い順＝予測1位の組の確率が高い順（選んでいる券種で）
  function sortedRaces(list) {
    const how = sortOf("race");
    if (how === "no") return list;
    if (how === "are") {
      const p = (r) => { const a = areOf(r); return a ? a.out : -1; };
      return [...list].sort((a, b) => p(b) - p(a) || a.no - b.no);
    }
    const top = (r) => { try { return rankedRows(r)[0].p; } catch (e) { return 0; } };
    return [...list].sort((a, b) => how === "rec" ? (isRec(b) - isRec(a)) || (a.no - b.no) : top(b) - top(a));
  }

  const esc = (t) => String(t).replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" })[c]);

  // ---- 答え合わせ（1レース・選んだ券種） ----
  // 予測の高い順に並べた組（欠場を除く）。i は券種の並び（LABELS 順）での位置
  function rankedRows(r) {
    const gone = r.scratched || [];
    return BETS[state.bet].boats
      .map((boats, i) => ({ boats, i, p: r.p[state.bet][i] }))
      .filter((x) => !x.boats.some((n) => gone.includes(n)))
      .sort((a, b) => b.p - a.p);
  }
  // 正解の組の予測順位（同着で正解が複数なら最も上の順位）。答え合わせの対象外なら null
  function outcomeOf(r) {
    if (!r.res || r.void) return null;
    const win = r.res[state.bet];
    if (!win || win.length === 0) return null;
    const rows = rankedRows(r);
    const rank = Math.min(...win.map((i) => rows.findIndex((x) => x.i === i) + 1).filter((k) => k > 0));
    return { win, rank: Number.isFinite(rank) ? rank : null, total: rows.length };
  }
  const isHit = (r) => {
    const o = outcomeOf(r);
    return Boolean(o && o.rank === 1);
  };

  // 日本時間の今日（YYYY-MM-DD）
  const todayJST = () => new Date().toLocaleDateString("sv-SE", { timeZone: "Asia/Tokyo" });

  // 日本時間の今の時刻（HH:MM）
  const nowJST = () =>
    new Date().toLocaleTimeString("ja-JP", { timeZone: "Asia/Tokyo", hour12: false, hour: "2-digit", minute: "2-digit" });
  const spokenTime = (t) => `${Number(t.slice(0, 2))}時${Number(t.slice(3))}分`;
  // 締切を過ぎたレース（当日だけ。過去の日は振り返りのため選べる）
  const isClosed = (r) => Boolean(r.t) && state.date === todayJST() && nowJST() >= r.t;

  // ---- 穴予想 ----
  // 本命＝予測でいちばん1着に近い艇。穴の候補＝本命を含まない組み合わせの上位3組。
  // 本命が負けそう＝本命が2着以内に入る確率が index.ana.rough_line（55%）未満（展示の情報が入ってから判定。推奨と同じ）
  // 本命が負けそうの判定ライン（index.ana.rough_line。読み込み前は既定の55%）
  const roughLine = () => (state.index && state.index.ana && state.index.ana.rough_line) || 0.55;
  function anaOf(r) {
    if (!r.p || !r.p.sanrentan) return null;
    const gone = r.scratched || [];
    const win = [0, 0, 0, 0, 0, 0];
    BETS.sanrentan.boats.forEach((b, i) => { if (!b.some((n) => gone.includes(n))) win[b[0] - 1] += r.p.sanrentan[i]; });
    const fav = win.indexOf(Math.max(...win)) + 1;
    let favTop2 = 0;
    BETS.nirenpuku.boats.forEach((b, i) => { if (b.includes(fav)) favTop2 += r.p.nirenpuku[i]; });
    const ana = state.index && state.index.ana;
    const line = roughLine();
    const rows = rankedRows(r);
    const picks = rows.map((x, k) => ({ ...x, rank: k + 1 })).filter((x) => !x.boats.includes(fav)).slice(0, (ana && ana.n_ana) || 3);
    return { fav, favWin: win[fav - 1], favTop2, rough: Boolean(r.exhibition) && favTop2 < line, picks };
  }
  const isRough = (r) => { const a = anaOf(r); return Boolean(a && a.rough); };
  // 穴の候補3組のどれかが正解か（o＝結果。結果が無ければ false）
  const isAnaHit = (r, o) => { const a = o && anaOf(r); return Boolean(a && a.picks.some((x) => o.win.includes(x.i))); };

  const betInfo = () => (state.index ? state.index.bet_types.find((b) => b.key === state.bet) : null);
  const isRec = (r) => Boolean(r.rec && r.rec[state.bet]);

  // ---- 券種 ----
  // 券種ボタン：ページ上部と、結果の見出しの下（結果を見ながら切り替えられるように）の2か所
  function renderBets() {
    for (const [id, mini] of [["bets", false], ["bets-mini", true]]) {
      const box = $(id);
      box.innerHTML = "";
      for (const key of BET_KEYS) {
        const on = key === state.bet;
        const b = document.createElement("button");
        b.type = "button";
        b.className = "bet";
        b.setAttribute("aria-pressed", String(on));
        const mark = on ? '<span class="check" aria-hidden="true">✓</span>' : "";
        b.innerHTML = mini
          ? `<span>${mark}${BETS[key].short}</span>`
          : `<span>${mark}${BETS[key].short}</span><small>${BETS[key].boats.length}通り</small>`;
        b.addEventListener("click", () => selectBet(key, mini));
        box.appendChild(b);
      }
    }
    $("bet-desc").textContent = BETS[state.bet].desc;
  }

  // ---- 答え合わせ（検証期間＋公開後） ----
  function renderModel() {
    const m = betInfo();
    if (!m) return;
    const bet = BETS[state.bet];
    $("m-bet").textContent = bet.short;
    if (window.BoatGrowth) window.BoatGrowth.render(); // 成長記録の表も選んだ券種に合わせる
    $("m-range").textContent = `${state.index.valid_range[0]}〜${state.index.valid_range[1]}`;
    $("m-races").textContent = fmt(m.valid.races);
    $("m-top1").textContent = pct(m.valid.top1);
    $("m-top10").textContent = pct(m.valid.top10);
    $("m-top10-sub").textContent = `${m.count}通りのうち上位10通り`;
    $("m-base").textContent = `参考：毎回「${bet.baseline}」を選ぶと ${pct(m.valid.baseline)}`;
    let legend = `＝推奨レース（${bet.short}。展示の情報が入ったレースで、1位の組の予測確率が${pct(m.threshold)}以上`;
    if (m.recommended) {
      $("m-rec").textContent = pct(m.recommended.hit_rate);
      $("m-rec-sub").textContent = `${fmt(m.recommended.races)}レース（全体の${pct(m.recommended.share, 0)}）が推奨`;
      legend += `。過去1年では1位の組の的中率が${pct(m.recommended.hit_rate)}`;
    }
    $("legend-text").textContent = legend + "）";
    const a = state.index.ana && state.index.ana.bet_types[state.bet];
    $("m-ana-box").hidden = !a;
    if (a) {
      $("m-ana").textContent = pct(a.all.ana_hit);
      $("m-ana-sub").textContent = `本命が絡まない組なので、当たりにくいのが前提です。本命が負けそう（本命が2着以内に入る確率${pct(roughLine(), 0)}未満）と判定したレース（全体の約${pct(state.index.ana.rough_share, 0)}）に絞ると、当たった割合は${pct(a.rough.ana_hit)}`;
    }
    renderLive(m);
  }

  // 公開後の答え合わせ（翌朝の結果と照合した集計）。記録がまだ無ければ出さない
  function renderLive(m) {
    const s = m.live;
    $("live").hidden = !s;
    if (!s) return;
    const days = (new Date(s.to) - new Date(s.from)) / 86400000 + 1;
    const n = state.index.live_days;
    $("l-range").textContent = (days >= n ? `直近${n}日：` : "") + `${s.from}〜${s.to}`;
    $("l-races").textContent = fmt(s.races);
    $("l-top1").textContent = pct(s.top1);
    $("l-top10").textContent = pct(s.top10);
    $("l-top10-sub").textContent = `${m.count}通りのうち上位10通り`;
    $("l-base").textContent = `参考：過去1年で毎回「${BETS[state.bet].baseline}」を選ぶと ${pct(m.valid.baseline)}`;
    if (s.recommended) {
      $("l-rec").textContent = pct(s.recommended.hit_rate);
      const few = s.recommended.races < FEW_RACES ? "・まだ少数のため参考値" : "";
      $("l-rec-sub").textContent = `推奨 ${fmt(s.recommended.races)}レース${few}`;
    } else {
      $("l-rec").textContent = "—";
      $("l-rec-sub").textContent = "推奨レースはまだありません";
    }
    const a = s.ana; // 穴の記録は 2026-12-07 分から
    $("l-ana-box").hidden = !a || !a.races;
    if (a && a.races) {
      $("l-ana").textContent = pct(a.hit_rate);
      const few = a.races < FEW_RACES ? "・まだ少数のため参考値" : "";
      $("l-ana-sub").textContent = `${fmt(a.races)}レース${few}` +
        (a.rough ? `。本命が負けそうなレースでは ${a.rough.races < FEW_RACES ? `${a.rough.races}レース中${Math.round(a.rough.hit_rate * a.rough.races)}レース（参考）` : `${fmt(a.rough.races)}レース中 ${pct(a.rough.hit_rate)}`}` : "。本命が負けそうなレースはまだありません");
    }
  }

  // ---- この日の振り返り（答え合わせが済んだ日だけ） ----
  function renderReview() {
    const day = state.day;
    const has = Boolean(day && (day.results || day.live_results)); // live_results＝当日の途中までの結果
    $("review").hidden = !has;
    $("review-wait").hidden = has || !day || state.date >= todayJST();
    $("legend-hit").hidden = !has;
    if (!has) return;
    const bet = BETS[state.bet];
    $("rv-bet").textContent = bet.short;
    let n = 0, top1 = 0, top10 = 0, recN = 0, recHit = 0, anaHit = 0, roughN = 0, roughHit = 0;
    for (const v of day.venues)
      for (const r of v.races) {
        const o = outcomeOf(r);
        if (!o) continue;
        n++;
        if (o.rank === 1) top1++;
        if (o.rank && o.rank <= 10) top10++;
        if (isRec(r)) {
          recN++;
          if (o.rank === 1) recHit++;
        }
        const a = anaOf(r), hit = isAnaHit(r, o);
        if (hit) anaHit++;
        if (a && a.rough) { roughN++; if (hit) roughHit++; }
      }
    const ratio = (a, b) => (b ? `（${pct(a / b, 0)}）` : "");
    // 画面は「14 / 21」、読み上げは「21レース中14レース」
    const count = (a, b, label) =>
      `<span aria-hidden="true">${a} / ${b}</span><span class="sr-only">${label}${b}レース中${a}レース</span>`;
    const [m, dd] = state.date.split("-").slice(1).map(Number);
    $("rv-day").textContent = !day.results ? "今日（ここまで）" : `${m}月${dd}日`;
    $("rv-rec").innerHTML = recN ? count(recHit, recN, "推奨") : "推奨なし";
    $("rv-rec-sub").textContent = recN ? `推奨${recN}レース中${recHit}レース${ratio(recHit, recN)}` : (day.results ? "この日の推奨レースはありませんでした" : "ここまでに結果の出た推奨レースはありません");
    $("rv-top1").innerHTML = count(top1, n, "");
    $("rv-top1-sub").textContent = `${n}レース中${top1}レース${ratio(top1, n)}`;
    $("rv-top10").innerHTML = count(top10, n, "");
    $("rv-ana").innerHTML = count(anaHit, n, "");
    $("rv-ana-sub").textContent = `${n}レース中${anaHit}レースで、本命を含まない3組のどれかが正解${ratio(anaHit, n)}。` +
      (roughN ? `本命が負けそうなレースでは${roughN}レース中${roughHit}レースで的中` : "本命が負けそうなレースはありませんでした");
    renderReviewList();
    $("rv-top10-sub").textContent = `${n}レース中${top10}レースで、正解が上位10組（${bet.boats.length}通り中）に入った${ratio(top10, n)}`;
  }

  // 振り返りの数字をタップ → そのレースの一覧（場ごと。押すとそのレースへ）
  function renderReviewList() {
    const box = $("rv-list");
    const match = (k, r, o) => o && (k === "rec" ? isRec(r) : k === "ana" ? isAnaHit(r, o) : k === "top1" ? o.rank === 1 : o.rank && o.rank <= 10);
    const has = (k) => Boolean(state.day) && state.day.venues.some((v) => v.races.some((r) => match(k, r, outcomeOf(r))));
    if (state.rvKind && !has(state.rvKind)) state.rvKind = null; // 券種を変えて0件になったら閉じる
    const kind = state.rvKind;
    document.querySelectorAll(".stat-btn").forEach((b) => {
      const open = b.dataset.kind === kind;
      const off = !has(b.dataset.kind); // 該当0件のときは押せない
      b.setAttribute("aria-expanded", String(open));
      b.setAttribute("aria-disabled", String(off));
      b.querySelector(".stat-more").textContent = off ? "" : b.dataset.kind === "rec" ? "一覧へ ↑" : open ? "閉じる ▴" : "レースを見る ▾";
    });
    box.hidden = !kind;
    if (!kind || !state.day) return;
    const label = { rec: "推奨レース（✓＝1位が的中）", top1: "1位が的中したレース", top10: "正解が上位10組に入ったレース", ana: "穴の候補が的中したレース（「負けそう」＝本命が負けそうと判定したレース）" }[kind];
    let total = 0;
    const groups = state.day.venues
      .map((v) => {
        const items = v.races
          .map((r) => ({ r, o: outcomeOf(r) }))
          .filter(({ r, o }) => match(kind, r, o))
          .map(({ r, o }) => {
            total++;
            const mark = kind === "rec" ? (o.rank === 1 ? "✓ " : "✗ ") : kind === "ana" && isRough(r) ? '<span class="rv-rough" aria-hidden="true">負けそう</span>' : "";
            return `<button type="button" class="rv-race${o.rank === 1 ? " rv-race--hit" : ""}" data-v="${v.code}" data-r="${r.no}"` +
              ` aria-label="${v.name}${r.no}レース、${kind === "ana" && isRough(r) ? "本命が負けそうと判定、" : ""}正解は予測の${o.rank}位">${mark}${r.no}R<small>予測${o.rank}位</small></button>`;
          });
        return items.length ? `<div class="rv-venue"><b>${v.name}</b><div class="rv-races">${items.join("")}</div></div>` : "";
      })
      .join("");
    box.innerHTML = `<p class="rv-list-title">${label}：${total}レース（${BETS[state.bet].short}）<small>下の小さい文字＝正解が予測の何位だったか。押すとそのレースへ移ります。</small></p>` +
      (groups || '<p class="empty">該当するレースはありません。</p>');
    box.querySelectorAll(".rv-race").forEach((b) =>
      b.addEventListener("click", () => {
        selectVenue(Number(b.dataset.v));
        state.backTo = "rv";
        selectRace(Number(b.dataset.r), true);
        $("result-title").focus({ preventScroll: true }); // 移った先から読み始められるように
      })
    );
  }

  function showError(message) {
    $("venues").innerHTML = `<p class="empty">${message}</p>`;
    $("races").innerHTML = "";
    $("result").hidden = true;
  }

  // ---- レース場・レース ----
  // 全国24場を毎日同じ順で並べる。開催のない場は押せない状態で「本日開催なし」と示す
  // ---- 推奨レースの一覧（その日・選んだ券種。締切後も推奨と結果を残す） ----
  function recRaces() {
    if (!state.day) return [];
    return state.day.venues
      .flatMap((v) => v.races.filter(isRec).map((r) => ({ v, r })))
      .sort((a, b) => (a.r.t || "").localeCompare(b.r.t || "") || a.v.code - b.v.code);
  }
  function recStatus(r) {
    const o = outcomeOf(r);
    if (r.void) return { cls: "void", text: "中止" };
    if (o) return o.rank === 1 ? { cls: "hit", text: "✓ 的中", spoken: "的中" } : { cls: "miss", text: `外れ・正解は予測${o.rank}位` };
    if (isClosed(r) || (r.t && state.date < todayJST())) return { cls: "wait", text: "結果待ち" };
    return { cls: "open", text: "締切前" };
  }
  function renderRecList() {
    const items = recRaces();
    const open = items.filter(({ r }) => !isClosed(r) && !r.res).length;
    const hit = items.filter(({ r }) => isHit(r)).length;
    const done = items.filter(({ r }) => outcomeOf(r)).length;
    const when = state.date === todayJST() ? "本日" : "この日";
    $("rec-toggle-count").textContent = items.length
      ? `${when} ${items.length}レース` + (open ? `・締切前 ${open}` : "") + (done ? `・的中 ${hit}/${done}` : "")
      : `${when}はまだありません`;
    $("rec-toggle-sr").textContent = items.length
      ? `${when}の推奨 ${items.length}レース。` + (open ? `締切前 ${open}レース。` : "") + (done ? `結果の出た${done}レース中${hit}レースが的中。` : "")
      : `${when}の推奨はまだありません。`;
    $("rec-toggle").setAttribute("aria-expanded", String(Boolean(state.recOpen)));
    $("rec-toggle-arrow").textContent = state.recOpen ? "閉じる ▴" : "開く ▾";
    const box = $("rec-list");
    box.hidden = !state.recOpen;
    if (!state.recOpen) return;
    const focusKey = document.activeElement && document.activeElement.dataset ? document.activeElement.dataset.key : null;
    const sepHtml = `<span class="sep" aria-hidden="true">${BETS[state.bet].sep}</span>`;
    const seq = BETS[state.bet].sep === "-";
    const row = ({ v, r }) => {
      const top = rankedRows(r)[0];
      const st = recStatus(r);
      const spokenPick = seq ? `${top.boats.join("-")}の順` : `${top.boats.join("と")}の組`;
      return `<li><button type="button" class="rl-row rl-row--${st.cls}" data-v="${v.code}" data-r="${r.no}" data-key="${v.code}-${r.no}"` +
        ` aria-label="${r.t ? spokenTime(r.t) + "締切、" : ""}${v.name}${r.no}レース、予測1位は${spokenPick}、${pct(top.p)}、${st.spoken || st.text}">` +
        `<span class="rl-time">${r.t || ""}</span><span class="rl-race">${v.name} <b>${r.no}R</b></span>` +
        `<span class="rl-pick"><span class="pair">${top.boats.map(boat).join(sepHtml)}</span><span class="rl-p">${pctCell(top.p)}</span></span>` +
        `<span class="rl-status">${st.text}</span></button></li>`;
    };
    // 当日は「これから（締切前）」を先に、終わったレースを後に分けて並べる
    const ahead = items.filter(({ r }) => !isClosed(r) && !r.res && !r.void);
    const past = items.filter((x) => !ahead.includes(x));
    const list = (xs) => `<ol class="rl" data-bet="${state.bet}">${xs.map(row).join("")}</ol>`;
    let html = "";
    if (!items.length) html = '<p class="empty">推奨レースはまだありません。</p>';
    else if (state.date === todayJST()) {
      html = `<h3 class="rl-h">これから（締切前 ${ahead.length}）</h3>` +
        (ahead.length ? list(ahead) : '<p class="rl-empty">締切前の推奨レースは今はありません。</p>') +
        (past.length ? `<h3 class="rl-h">終わったレース（${past.length}）</h3>` + list(past) : "");
    } else html = list(items);
    box.innerHTML = html +
      `<p class="rl-note">${BETS[state.bet].short}の推奨です。推奨は展示の情報が入ってから判定するため、締切前のレースは後から加わることがあります。<br>締切後も推奨と結果はここに残ります。</p>`;
    box.querySelectorAll(".rl-row").forEach((b) =>
      b.addEventListener("click", () => {
        selectVenue(Number(b.dataset.v));
        state.backTo = "rec";
        selectRace(Number(b.dataset.r), true);
        $("result-title").focus({ preventScroll: true });
      })
    );
    const back = focusKey && box.querySelector(`[data-key="${focusKey}"]`);
    if (back) back.focus({ preventScroll: true });
  }

  function renderVenues() {
    renderRecList();
    if (window.BoatAre) window.BoatAre.renderList();
    const box = $("venues");
    box.innerHTML = "";
    const held = new Map(state.day.venues.map((v) => [v.code, v]));
    const when = state.date === todayJST() ? "本日" : "この日"; // 過去の日を見ているときは「この日」
    $("venue-count").textContent = held.size ? `${when} ${held.size}場開催` : `${when}の開催はありません`;
    const all = (state.index && state.index.venues) || state.day.venues; // 一覧が古い場合は開催場だけ
    for (const { code, name } of all) {
      const v = held.get(code);
      const b = document.createElement("button");
      b.type = "button";
      if (!v) {
        b.className = "venue venue--off";
        b.disabled = true;
        b.setAttribute("aria-label", `${name}（${when}開催なし）`);
        b.innerHTML = `<span>${name}</span><small aria-hidden="true">開催なし</small>`;
        box.appendChild(b);
        continue;
      }
      // 当日は締切前のレースだけで推奨を数える。全レース締切済みの場は「本日終了」（中身は見られる）
      const open = v.races.filter((r) => !isClosed(r));
      const rec = open.filter(isRec).length;
      const done = open.length === 0;
      b.className = "venue" + (done ? " venue--done" : "");
      b.setAttribute("aria-pressed", String(code === state.venue));
      b.setAttribute("aria-label", `${name}${done ? "（本日のレースはすべて締切）" : rec ? `（推奨${rec}レース）` : ""}`);
      b.innerHTML = `<span>${name}</span>` +
        (done ? '<small class="venue-done">本日終了</small>' : rec ? `<small>推奨 ${rec}</small>` : "");
      b.addEventListener("click", () => selectVenue(code));
      box.appendChild(b);
    }
  }

  function currentVenue() {
    return (state.day && state.day.venues.find((v) => v.code === state.venue)) || null;
  }

  function renderRaces() {
    const box = $("races");
    box.innerHTML = "";
    const v = currentVenue();
    if (!v) {
      box.innerHTML = '<p class="empty">先にレース場を選んでください。</p>';
      return;
    }
    let closedAny = false;
    let roughAny = false;
    renderSortRow("race-sort", "race", () => { renderRaces(); sayed(`レースを${SORTS.race.opts.find((o) => o[0] === sortOf("race"))[1]}に並べました`); });
    const recBtn = $("race-sort").querySelector('[data-sort="rec"]');
    if (recBtn) recBtn.disabled = !v.races.some(isRec);
    const areBtn = $("race-sort").querySelector('[data-sort="are"]');
    if (areBtn) areBtn.disabled = !v.races.some(areOf);
    for (const r of sortedRaces(v.races)) {
      const rec = isRec(r);
      const hit = isHit(r);
      const b = document.createElement("button");
      b.type = "button";
      const time = r.t ? `<span class="race-time">${r.t}</span>` : "";
      // 荒れやすいレースは、波の絵と色で示す（文字は出さず、読み上げでは言葉で伝える）
      const are = areOf(r), wave = are && are.level > 1 ? are.level : 0;
      if (wave) roughAny = true;
      const waveCls = wave ? ` race--wave${wave}` : "", waveSay = wave ? `、${are.word}` : "";
      const num = `<span class="race-no">${r.no}R${wave ? window.BoatAre.waves(wave) : ""}</span>`;
      // 締切を過ぎたレースも選べる。結果が入るまでは「締切」、入ったら「結果」（予測1位が当たれば「的中」）
      const closed = isClosed(r);
      if (closed) closedAny = true;
      if (closed || r.res) {
        const st = r.void ? "中止" : hit ? '<span class="race-tag--hit">的中</span>' : r.res ? "結果" : "締切";
        const said = r.void ? "中止" : hit ? "結果あり、予測1位が的中" : r.res ? "結果あり" : "締切済み、結果待ち";
        // 結果待ちは点線で沈ませ、結果ありはふつうの背景に（的中は面の緑、推奨は枠のオレンジ）
        b.className = "race race--closed" + (r.res ? " race--done" : " race--wait") + (hit ? " race--hit" : "") + (rec ? " race--rec" : "") + waveCls;
        b.dataset.no = r.no;
        b.setAttribute("aria-pressed", String(r.no === state.race));
        b.setAttribute("aria-label", `${r.no}レース、${r.t ? `${spokenTime(r.t)}締切、` : ""}${said}${rec ? "、推奨レース" : ""}${waveSay}`);
        b.innerHTML = `${num}${time}<small class="race-tag" aria-hidden="true">${st}${rec ? "・推奨" : ""}</small>`;
        b.addEventListener("click", () => selectRace(r.no));
        box.appendChild(b);
        continue;
      }
      b.className = "race" + (rec ? " race--rec" : "") + (hit ? " race--hit" : "") + waveCls;
      b.dataset.no = r.no;
      b.setAttribute("aria-pressed", String(r.no === state.race));
      const notes = [rec ? "推奨レース" : "", wave ? are.word : "", hit ? "1位の組が的中" : ""].filter(Boolean).join("・");
      b.setAttribute("aria-label", `${r.no}レース${r.t && state.date === todayJST() ? `、締切予定${spokenTime(r.t)}` : ""}${notes ? `（${notes}）` : ""}`);
      // 推奨と的中が両方付くときも1行にまとめ、ボタンの高さをそろえる
      const tags = [rec ? "推奨" : "", hit ? '<span class="race-tag--hit">的中</span>' : ""].filter(Boolean).slice(0, 2).join("・");
      b.innerHTML = num + time + (tags ? `<small class="race-tag" aria-hidden="true">${tags}</small>` : "");
      b.addEventListener("click", () => selectRace(r.no));
      box.appendChild(b);
    }
    $("legend-closed").hidden = !closedAny;
    $("legend-rough").hidden = !roughAny;
    if (roughAny) { $("legend-are").innerHTML = window.BoatAre.waves(2); $("legend-are3").innerHTML = window.BoatAre.waves(3); }
    $("venue-done").hidden = !v.races.every(isClosed);
  }

  // ---- 結果（全組み合わせ） ----
  function renderResult() {
    const v = currentVenue();
    const r = v && v.races.find((x) => x.no === state.race);
    const box = $("result");
    const bet = BETS[state.bet];
    if (window.BoatAI) window.BoatAI.updateContext();
    if (!r) {
      box.hidden = true;
      if (window.BoatAI) window.BoatAI.renderTake(null, null);
      document.title = "ボートレース 確率予測";
      return;
    }
    box.hidden = false;
    const rec = isRec(r);
    const title = `${v.name} ${r.no}R`;
    $("result-title").textContent = `${title}　${bet.short}`;
    document.title = `${title} ${bet.short}｜ボートレース 確率予測`;
    $("badge").hidden = !rec;
    $("badge").textContent = `${bet.short}の推奨レース`;
    $("pre-exhibit").hidden = r.exhibition;
    const gone = r.scratched || [];
    $("scratched").hidden = gone.length === 0;
    $("scratched").textContent = gone.length
      ? `欠場：${gone.map((n) => n + "号艇").join("・")}。欠場の艇を含む組み合わせは除いて計算しています。`
      : "";
    const fixed = isClosed(r) || Boolean(r.res);
    $("result-meta-text").textContent =
      (r.t ? `締切予定 ${r.t}。` : "") +
      (r.exhibition ? "展示の情報を反映した予測です。" : "") +
      (fixed ? "締切時点の予測です（その後は変わりません）。" : `${formatStamp(state.day.generated_at)} 作成`);
    $("result-meta").querySelector(".js-refresh").hidden = Boolean(r.res);
    $("closed-note").hidden = !isClosed(r) || Boolean(r.res);
    if (isClosed(r) && !r.res) {
      // 締切から60分を過ぎても結果がないときは、遅れていることを伝える
      const [h, mi] = r.t.split(":").map(Number);
      const [nh, nm] = nowJST().split(":").map(Number);
      const late = nh * 60 + nm - (h * 60 + mi) > 60;
      $("closed-note").textContent = late
        ? "結果の取り込みが遅れています。更新用のPCが止まっている可能性があります。結果は公式サイトでもご確認ください。"
        : "締切を過ぎました。結果はレースの約15〜30分後に入ります（「↻ 更新」で読み込み直せます）。時刻は締切の予定で、遅れは反映しません。";
    }
    renderFinish(r);

    renderRacers(r, gone);

    // 欠場の艇を含む組は表示しない。並べ替えは確率の高い順
    const rows = rankedRows(r);
    const text = (x) => x.boats.join(bet.sep);
    const o = outcomeOf(r);
    const winSet = new Set(o ? o.win : []);
    renderOutcome(r, o, rows);
    renderAna(r, o);
    if (window.BoatAre) window.BoatAre.render(r, v, state.date); // 荒れ度（are.js）
    if (window.BoatTwo) window.BoatTwo.render(r, v, state.date); // 荒れやすいレースの2通りの予想（two.js）
    if (window.BoatTenkai) window.BoatTenkai.render(r, v, state.date); // 1着の艇ごとの展開（tenkai.js）
    if (window.BoatAI) window.BoatAI.renderTake(r, o); // 推奨レースの「AIの所感」（ai.js）
    const backOk = state.fromList && (state.backTo === "rec" ? state.recOpen : state.rvKind);
    $("back-list-wrap").hidden = !backOk;
    $("back-list").textContent = state.backTo === "rec" ? "← 推奨レースの一覧に戻る" : "← 振り返りの一覧に戻る";
    const live = // 読み上げは内容が変わったときだけ入れ直す
      `${title} ${bet.short}${rec ? "、推奨レース" : ""}` +
      (gone.length ? `、${gone.map((n) => n + "号艇").join("・")}欠場` : "") +
      `、1位は${text(rows[0])} ${pct(rows[0].p)}` +
      (o && o.rank ? (o.rank === 1 ? "、的中。正解は予測の1位" : `、結果は${spoken(o.win[0])}で予測の${o.rank}位`) : "");
    if ($("result-live").textContent !== live) $("result-live").textContent = live;

    // バーは券種ごとに共通の物差し（bar_scale で満タン）。1位でも確率が低いレースは短く見える
    const scale = (betInfo() && betInfo().bar_scale) || 0.5;
    const sepHtml = `<span class="sep" aria-hidden="true">${bet.sep}</span>`;
    let cum = 0;
    // 上位10通りの下に見出し付きの区切りを入れ、11位以下は控えめに表示する（全通りは出したまま）
    const divider = `<li class="divider" aria-hidden="true">ここから11位以下（予測確率が低い組み合わせ）</li>`;
    // 艇番の順でも、順位の数字は予測の順位のまま。累計と区切りは予測の高い順のときだけ
    renderSortRow("combo-sort", "combo", () => { renderResult(); sayed(sortOf("combo") === "boat" ? "艇番の順に並べました" : "予測の高い順に並べました"); });
    const byBoat = sortOf("combo") === "boat";
    const rankOf = new Map(rows.map((x, k) => [x.i, k]));
    const shown = byBoat ? [...rows].sort((a, b) => a.i - b.i) : rows;
    document.querySelector(".ranking-head").classList.toggle("no-cum", byBoat);
    document.querySelector(".ranking-head span").textContent = byBoat ? "予測順位" : "順位";
    $("combo-sort-note").hidden = !byBoat;
    $("ranking").classList.toggle("no-cum", byBoat);
    $("ranking").innerHTML = shown
      .map((x) => {
        const i = rankOf.get(x.i);
        cum += x.p;
        const win = winSet.has(x.i);
        const cls = [i >= 10 ? "low" : "", win ? "hit" : ""].filter(Boolean).join(" ");
        const bar = `<span class="bar" aria-hidden="true"><span style="width:${Math.min(x.p / scale, 1) * 100}%"></span></span>`;
        return `${i === 10 && !byBoat ? divider : ""}<li data-i="${x.i}"${cls ? ` class="${cls}"` : ""}>${win ? '<span class="hit-tag">正解</span>' : ""}
          <span class="rank">${i + 1}<span class="sr-only">位</span></span>
          <span class="pair">${x.boats.map(boat).join(sepHtml)}</span>
          ${bar}
          <span class="pct">${pctCell(x.p)}</span>
          <span class="cum">${byBoat ? "" : `<span class="sr-only">ここまでの合計 </span>${pct(Math.min(cum, 1))}`}</span>
        </li>`;
      })
      .join("");
    $("to-top").hidden = rows.length <= 15;
    $("hint").textContent =
      `${bet.hint} ％＝その組み合わせになる予測確率（${rows.length}通りで100%）。` +
      (byBoat ? "" : "累計＝1位からその組まで全部選んだときに当たる予測確率。");
    // レースを表示したことを知らせる（ほかの部品が表示に合わせて動けるように）
    document.dispatchEvent(new CustomEvent("race:shown", { detail: { date: state.date, venue: state.venue, race: state.race, bet: state.bet } }));
  }

  // 出走選手（番組表の選手名と級別）。データに無い古い日は出さない
  function renderRacers(r, gone) {
    const list = r.boats || [];
    $("racers").hidden = $("h-racers").hidden = list.length === 0;
    // 場の傾向のボタン（racer.js）：場の名前を入れ、選手が無い日は隠す
    const vb = $("venue-trend-btn");
    if (vb) {
      const vv = state.day && state.day.venues.find((x) => x.code === state.venue);
      vb.hidden = list.length === 0;
      vb.firstChild.textContent = `${vv ? vv.name : "この場"}の傾向を見る（コース別の1着率）`;
    }
    renderTide(r);
    $("racers").innerHTML = list
      .map((x, k) => {
        const n = k + 1;
        const off = gone.includes(n);
        const inner = `${boat(n)}<span class="rname">${esc(x.n || "—")}</span>` +
          (x.c ? `<span class="rcls">${esc(x.c)}</span>` : "") + (off ? '<span class="sr-only">（欠場）</span>' : "");
        // 登録番号がある日は、押すと選手の成績が開くボタンにする（racer.js）
        return `<li${off ? ' class="gone"' : ""}>` + (x.t
          ? `<button type="button" class="rbtn" data-boat="${n}" aria-haspopup="dialog">${inner}<span class="rgo" aria-hidden="true">›</span><span class="sr-only">の成績を見る</span></button>`
          : inner) + "</li>";
      })
      .join("");
  }

  // 大村の潮（参考情報。予測には使っていない。tide_info.py が書き足す）
  function renderTide(r) {
    const el = $("tide-note");
    if (!el) return;
    const vv = state.day && state.day.venues.find((x) => x.code === state.venue);
    const st = vv && vv.tide && r.tide && vv.tide.states.find((x) => x[0] === r.tide.s);
    el.hidden = !st;
    if (!st) return;
    const pc = (a, b) => (b ? ((a / b) * 100).toFixed(1) + "%" : "—");
    const all = vv.tide.all;
    const diff = Math.abs(st[2] / st[1] - all[1] / all[0]) * 100;
    el.innerHTML = `締切予定（${esc(r.t || "")}）のころの${esc(vv.name)}の潮は${esc(r.tide.s)}です（${esc(r.tide.ev)}は${esc(r.tide.at)}ごろ）。` +
      `この潮のとき、1コース（いちばん内側）の1着率は${pc(st[2], st[1])}・2着以内率は${pc(st[3], st[1])}（直近1年${st[1]}レース）。` +
      (diff < 5 ? `潮を問わない場合（1着率${pc(all[1], all[0])}）と大きな差はありません。`
        : `潮を問わない場合の1着率${pc(all[1], all[0])}より${diff.toFixed(1)}ポイント${st[2] / st[1] > all[1] / all[0] ? "高め" : "低め"}です。`) +
      `<small>予測には使っていない参考の数字です。潮は目安です（出典：気象庁（佐世保の推算潮位）をもとに計算）。</small>`;
  }

  // 組み合わせの読み上げ文（i は券種の並びでの位置）
  function spoken(i) {
    const b = BETS[state.bet].boats[i];
    return state.bet === "sanrentan"
      ? b.map((n, k) => `${k + 1}着${n}号艇`).join("、")
      : b.map((n) => `${n}号艇`).join("と");
  }

  // 結果が入ったレース：着順・決まり手と、振り返りの所感（データから決まった型で作った文）
  function renderFinish(r) {
    const fin = r.fin || [];
    $("finish").hidden = fin.length === 0;
    $("finish").innerHTML = fin.length
      ? "<b>着順</b>" + fin.slice(0, 3).map((n, k) => `<span class="fin-item">${k + 1}着 ${boat(n)}</span>`).join("") +
        (r.kt ? `<span class="fin-item fin-kt">決まり手：${esc(r.kt)}</span>` : "")
      : "";
    const note = r.note || [];
    $("review-note").hidden = note.length === 0;
    $("review-note-list").innerHTML = note.map((t) => `<li>${esc(t)}</li>`).join("");
  }

  // 結果が入ったレース：正解の組と、それが予測の何位だったか
  // 穴の候補（選んだ券種で、本命を含まない上位3組）
  function renderAna(r, o) {
    const a = anaOf(r);
    $("ana").hidden = !a || a.picks.length === 0;
    $("rough-note").hidden = true;
    if (!a || a.picks.length === 0) return;
    const bet = BETS[state.bet];
    const sepHtml = `<span class="sep" aria-hidden="true">${bet.sep}</span>`;
    $("h-ana").textContent = `穴の候補（本命を含まない${a.picks.length}組）`;
    $("ana").classList.toggle("ana--rough", a.rough);
    $("rough-note").hidden = !a.rough;
    const base = `本命（いちばん勝ちそうな艇）は${a.fav}号艇。2着以内に入る確率は${pct(a.favTop2, 0)}`;
    $("ana-lead").innerHTML = a.rough
      ? `<b>本命が負けそう</b>：${base}で、判定ライン（${pct(roughLine(), 0)}）を下回っています。`
      : `${base}。${r.exhibition ? `「本命が負けそう」の判定（${pct(roughLine(), 0)}未満）ではありません。` : "本命が負けそうかどうかは、展示の情報が入ってから判定します。"}`;
    const win = new Set(o ? o.win : []);
    $("ana-list").innerHTML = a.picks
      .map((x) => `<li${win.has(x.i) ? ' class="hit"' : ""}><span class="pair">${x.boats.map(boat).join(sepHtml)}</span>` +
        `<span class="ana-p">${pctCell(x.p)}</span><span class="ana-rank">全体の${x.rank}位</span>` +
        (win.has(x.i) ? '<span class="hit-tag ana-hit">正解</span>' : "") + "</li>")
      .join("");
    const s = state.index && state.index.ana && state.index.ana.bet_types[state.bet];
    const note = "当たっても払戻がもうけになるとは限りません。";
    $("ana-sub").textContent = !s ? note : a.rough
      ? `過去1年、本命が負けそうと判定したレースでは、この3組のどれかが当たったのは${pct(s.rough.ana_hit)}でした。${note}`
      : `過去1年の全レースでは、この3組のどれかが当たったのは${pct(s.all.ana_hit)}でした。${note}`;
  }

  function renderOutcome(r, o, rows) {
    const el = $("outcome");
    const bet = BETS[state.bet];
    el.className = "outcome";
    el.hidden = !r.res;
    if (!r.res) return;
    if (r.void) {
      el.textContent = "このレースは中止になりました。答え合わせの対象外です。";
      return;
    }
    if (!o) {
      el.textContent = `このレースの${bet.short}は不成立（返還）のため、答え合わせの対象外です。`;
      return;
    }
    const sepHtml = `<span class="sep">${bet.sep}</span>`;
    // 画面は艇の色チップ、読み上げは「2号艇と3号艇」「1着3号艇、2着2号艇…」
    const combos = o.win
      .map((i) => `<span class="pair" aria-hidden="true">${bet.boats[i].map((n) => `<span class="boat b${n}">${n}</span>`).join(sepHtml)}</span><span class="sr-only">${spoken(i)}</span>`)
      .join("・");
    const tie = o.win.length > 1 ? "（同着）" : "";
    if (o.rank === 1) {
      el.classList.add("outcome--hit");
      el.innerHTML = `<b><span aria-hidden="true">✓ </span>的中！正解は予測の1位</b>${bet.short}の正解 ${combos}${tie}`;
    } else if (o.rank) {
      const out = o.rank > 10 ? "（上位10組の外）" : "";
      el.innerHTML = `<b>正解は予測の${o.rank}位${out}</b>${bet.short}の正解 ${combos}${tie}（${rows.length}通り中）`;
    } else {
      el.innerHTML = `<b>答え合わせ</b>正解 ${combos}${tie}（欠場の扱いで予測の一覧には入っていません）`;
    }
  }

  // ---- 選択 ----
  // fromResult: 結果の中の切り替えボタンから押したとき（見ている位置を結果の先頭にそろえる）
  function selectBet(key, fromResult = false) {
    state.bet = key;
    writeHash();
    renderBets();
    renderModel();
    if (state.day) {
      renderReview();
      renderVenues();
      renderRaces();
      renderResult();
    }
    if (fromResult && !$("result").hidden) {
      scrollToEl($("result"), "start");
      const btn = $("bets-mini").querySelector('[aria-pressed="true"]');
      if (btn) btn.focus({ preventScroll: true });
    }
  }

  function selectVenue(code) {
    state.fromList = false;
    state.venue = code;
    state.race = null;
    writeHash();
    renderVenues();
    renderRaces();
    renderResult();
  }

  function selectRace(no, fromList = false) {
    state.fromList = fromList; // 振り返りの一覧から来たときだけ「一覧に戻る」を出す
    state.race = no;
    writeHash();
    renderRaces();
    renderResult();
    scrollToEl($("result"), "start");
  }

  async function loadDay(date, quiet = false) {
    state.date = date;
    if (!quiet) $("venues").innerHTML = '<p class="empty">読み込み中…</p>';
    [state.day] = await Promise.all([getJSON(`data/${date}.json`), window.BoatAre ? window.BoatAre.load(date) : null]);
    if (!currentVenue()) {
      state.venue = null;
      state.race = null;
    }
    $("generated").textContent = `予測の作成: ${formatStamp(state.day.generated_at)}`;
    renderTodayWait();
    writeHash();
    renderReview();
    renderVenues();
    renderRaces();
    renderResult();
  }

  // 当日の予測がまだ出ていないとき（朝7時ごろより前など）の案内
  function renderTodayWait() {
    const today = todayJST();
    const box = $("today-wait");
    box.hidden = !state.index || state.index.dates.includes(today);
    if (!box.hidden) {
      box.innerHTML = `<b class="tw-line">${formatDate(today)}の予測は、朝7時ごろから表示されます。</b>` +
        `<span class="tw-line">いまは${formatDate(state.date)}の予測を表示しています。</span>`;
    }
  }

  // 日付の一覧（新しい日付を上に）
  function fillDates() {
    const dates = state.index.dates.slice().reverse();
    $("date").innerHTML = dates.map((d) => `<option value="${d}">${formatDate(d)}</option>`).join("");
    return dates;
  }

  // 「最新に更新」：ページを開いたまま、最新の予測データを読み込み直す（選んでいる場・レースはそのまま）
  let refreshing = false;
  async function refresh() {
    if (refreshing) return; // 二度押し防止（押したボタンからフォーカスを外さないよう disabled にはしない）
    refreshing = true;
    const btns = document.querySelectorAll(".js-refresh");
    const note = $("refresh-note");
    btns.forEach((b) => { b.setAttribute("aria-busy", "true"); b.dataset.label = b.textContent; b.textContent = "↻ 更新中…"; });
    const before = state.day && state.day.generated_at;
    const dateBefore = state.date;
    try {
      const latestBefore = state.index && state.index.dates[state.index.dates.length - 1];
      state.index = await getJSON("data/index.json");
      renderModel();
      const dates = fillDates();
      // 最新の日を見ていて、新しい日の予測が出ていればそちらへ
      const date = !state.date || (state.date === latestBefore && dates[0] !== latestBefore) ? dates[0] : state.date;
      $("date").value = date;
      await loadDay(date, true);
      const g = state.day.generated_at;
      const ageMin = (Date.now() - new Date(g + ":00+09:00").getTime()) / 60000;
      // 40分＝15分おきの更新を2回分逃した目安
      note.textContent = date !== dateBefore
        ? `${formatDate(date)}の予測に切り替えました（${formatStamp(g)} 作成）`
        : g !== before
        ? `新しい予測に入れ替えました（${formatStamp(g)} 作成）`
        : ageMin > 40 && date === todayJST()
          ? `新しい予測はまだありません（${formatStamp(g)} 作成）。更新用のPCが止まっているかもしれません`
          : `今の予測が最新です（${formatStamp(g)} 作成・${nowJST()} 確認）`;
    } catch (e) {
      console.error(e);
      note.textContent = "読み込めませんでした。電波のよい所でもう一度お試しください。";
    } finally {
      btns.forEach((b) => { b.removeAttribute("aria-busy"); b.textContent = b.dataset.label; });
      refreshing = false;
    }
  }

  async function init() {
    const h = readHash();
    if (BET_KEYS.includes(h.t)) state.bet = h.t;
    renderBets();
    try {
      state.index = await getJSON("data/index.json");
      renderModel();
      const sel = $("date");
      const dates = fillDates();
      if (dates.length === 0) {
        sel.disabled = true;
        showError("まだ予測がありません。開催日の朝7時ごろから順に表示されます。");
        return;
      }
      // 開いたときは当日を出す（URLに前の日付が残っていても）。当日の予測がまだなければ直近の日
      const today = todayJST();
      const date = dates.includes(today) ? today : dates[0];
      sel.value = date;
      if (h.d === date) { // 同じ日のリンクなら、選んでいた場・レースも開く
        state.venue = h.v;
        state.race = h.r;
      }
      sel.addEventListener("change", () =>
        loadDay(sel.value).catch((e) => {
          console.error(e);
          showError("この日の予測データを読み込めませんでした。時間をおいて再読み込みしてください。");
        })
      );
      document.querySelectorAll(".js-refresh").forEach((b) => b.addEventListener("click", refresh));
      $("rec-toggle").addEventListener("click", () => {
        state.recOpen = !state.recOpen;
        renderRecList();
      });
      $("back-list").addEventListener("click", () => {
        if (state.backTo === "rec") {
          scrollToEl($("rec-toggle"), "start");
          const row = $("rec-list").querySelector(`[data-key="${state.venue}-${state.race}"]`) || $("rec-toggle");
          row.focus({ preventScroll: true });
          return;
        }
        const btn = document.querySelector('.stat-btn[aria-expanded="true"]') || $("review");
        scrollToEl($("review"), "start");
        btn.focus({ preventScroll: true });
      });
      document.querySelectorAll(".stat-btn").forEach((b) =>
        b.addEventListener("click", () => {
          if (b.getAttribute("aria-disabled") === "true") return;
          if (b.dataset.kind === "rec") { // 推奨の一覧は上の「推奨レースの一覧」にまとめる
            state.recOpen = true;
            renderRecList();
            scrollToEl($("rec-toggle"), "start");
            $("rec-toggle").focus({ preventScroll: true });
            return;
          }
          state.rvKind = state.rvKind === b.dataset.kind ? null : b.dataset.kind; // 同じ欄をもう一度押すと閉じる
          renderReviewList();
        })
      );
      // 締切を過ぎたレースを押せない状態にするため、毎分0秒すぎに描き直す（当日だけ）。
      // スマホで裏に回すとタイマーが止まるので、画面に戻ったときにも描き直す
      const tick = () => {
        if (state.day && state.date === todayJST()) {
          // 描き直しでレースのボタンのフォーカスが外れないよう、押していたボタンに戻す
          const a = document.activeElement;
          const no = a && a.closest && a.closest("#races .race") ? a.dataset.no : null;
          renderVenues();
          renderRaces();
          renderResult();
          const back = no && $("races").querySelector(`[data-no="${no}"]`);
          if (back) back.focus({ preventScroll: true });
        }
      };
      const schedule = () => setTimeout(() => { tick(); schedule(); }, 60000 - (Date.now() % 60000) + 200);
      schedule();
      document.addEventListener("visibilitychange", () => {
        if (document.hidden) return;
        // 前の日から開いたままのページに戻ったとき：直近の日を見ていれば、当日の予測を読み込み直す
        const latest = state.index && state.index.dates[state.index.dates.length - 1];
        if (state.date && state.date < todayJST() && state.date === latest) refresh();
        else tick();
      });
      $("back").addEventListener("click", (e) => {
        e.preventDefault();
        scrollToEl($("h-race"), "start");
      });
      $("to-ana").addEventListener("click", (e) => {
        e.preventDefault(); // URLの # はレースの指定に使うので書き換えない
        scrollToEl($("ana"), "start");
        $("h-ana").focus({ preventScroll: true });
      });
      $("to-top").addEventListener("click", (e) => {
        e.preventDefault();
        scrollToEl($("result"), "start");
      });
      await loadDay(date);
      if (!$("result").hidden) scrollToEl($("result"), "start"); // 共有URLで開いたときは結果へ
    } catch (e) {
      console.error(e);
      showError("予測データを読み込めませんでした。時間をおいて再読み込みしてください。");
    }
  }

  // 予想AI（ai.js）に渡す部品。予想AIはこの状態と表示の部品だけを使い、データは書き換えない
  window.BoatApp = {
    state, BETS, pct, esc, boat, anaOf, roughLine, outcomeOf, isRec, isClosed,
    goRace(code, no) { selectVenue(code); selectRace(no, false); },
  };

  init();
})();
