// 予想AI（サイト内だけで動く自作の質問応答。外部のAIサービスは使わない）
// ・推奨レースには「AIの所感」を常に出す（締切前＝見立て、結果後＝振り返りと反省）
// ・「予想AIに聞く」から、自分の予想（4-1-2 など）や質問を入れると、サイトの予測データだけで答える
// 文章は決まったルールと型で作る。所感は意見をはっきり述べるが、データからの推測であることを毎回添える。
// 使うのは、予測確率（r.p）・艇ごとのレース内順位（r.f。数値そのものは公開しない）・結果（r.fin, r.kt）だけ。
// オッズ・払戻・回収率は扱わない。購入をすすめる言い方はしない。
(function () {
  "use strict";

  const $ = (id) => document.getElementById(id);
  const A = () => window.BoatApp; // app.js が用意する（状態・券種・表示の部品）
  const NOTE = "AIの所感（データからの推測）です。結果を保証するものではありません。";
  // r.f の並び（src/boatrace/predict.py の FACT_COLS と同じ）
  const F = { course: 0, ex: 1, st: 2, nat: 3, motor: 4, form: 5 };

  // ---- 数字の下ごしらえ ----
  // 艇ごとの1着・2着以内・3着以内の確率（欠場の艇を含む組は除く）
  function boatProbs(r) {
    const { BETS } = A();
    const gone = r.scratched || [];
    const win = [0, 0, 0, 0, 0, 0], top2 = [0, 0, 0, 0, 0, 0], top3 = [0, 0, 0, 0, 0, 0];
    const ok = (b) => !b.some((n) => gone.includes(n));
    BETS.sanrentan.boats.forEach((b, i) => { if (ok(b)) win[b[0] - 1] += r.p.sanrentan[i]; });
    BETS.nirenpuku.boats.forEach((b, i) => { if (ok(b)) b.forEach((n) => (top2[n - 1] += r.p.nirenpuku[i])); });
    BETS.sanrenpuku.boats.forEach((b, i) => { if (ok(b)) b.forEach((n) => (top3[n - 1] += r.p.sanrenpuku[i])); });
    const order = [1, 2, 3, 4, 5, 6].filter((n) => !gone.includes(n)).sort((a, b) => win[b - 1] - win[a - 1]);
    return { win, top2, top3, order, fav: order[0], second: order[1] };
  }
  // 券種 bt で、欠場を除いて確率の高い順に並べた組
  function ranked(r, bt) {
    const { BETS } = A();
    const gone = r.scratched || [];
    return BETS[bt].boats
      .map((boats, i) => ({ boats, i, p: r.p[bt][i] }))
      .filter((x) => !x.boats.some((n) => gone.includes(n)))
      .sort((a, b) => b.p - a.p);
  }
  const fact = (r, b, key) => (r.f && r.f[b - 1] ? r.f[b - 1][F[key]] : null);
  const comboText = (boats, bt) => boats.join(A().BETS[bt].sep);
  const p0 = (x) => A().pct(x, 0);
  const winRankOf = (pb, b) => pb.order.indexOf(b) + 1;

  // 艇の強み・弱み（レース内の順位から）。展示前は展示の項目を使わない
  function strengths(r, b) {
    const out = [];
    const c = fact(r, b, "course"), ex = fact(r, b, "ex"), st = fact(r, b, "st");
    const form = fact(r, b, "form"), nat = fact(r, b, "nat"), motor = fact(r, b, "motor");
    if (c === 1) out.push("1コース（いちばん内）");
    if (r.exhibition && ex === 1) out.push("展示タイムが1番");
    else if (r.exhibition && ex === 2) out.push("展示タイムが2番目");
    if (r.exhibition && st === 1) out.push("展示のスタートがいちばん早い");
    if (form === 1) out.push("直近30日の調子がレース内でいちばん良い");
    if (nat === 1) out.push("全国勝率がレース内でいちばん高い");
    if (motor === 1) out.push("モーターの2連率がいちばん高い");
    return out;
  }
  function weaknesses(r, b) {
    const out = [];
    const c = fact(r, b, "course"), ex = fact(r, b, "ex"), st = fact(r, b, "st"), form = fact(r, b, "form");
    if (c && c >= 5) out.push(`${c}コース（外側）`);
    if (r.exhibition && ex && ex >= 5) out.push("展示タイムが下位");
    if (r.exhibition && st && st >= 5) out.push("展示のスタートが遅め");
    if (form && form >= 5) out.push("直近の調子が下位");
    return out;
  }
  const joinJa = (xs) => (xs.length <= 1 ? xs.join("") : xs.slice(0, -1).join("、") + "、" + xs[xs.length - 1]);
  // 材料は最大 n 個まで並べ、残りは「など」でまとめる（スマホで長くしない）
  const joinTop = (xs, n = 2) => joinJa(xs.slice(0, n)) + (xs.length > n ? "など" : "");

  // ---- 反省ノート（data/reflection.json。日をまたいだ「予測と実際のずれ」の集計） ----
  let reflectData = null;
  const mainNotes = () => (reflectData && reflectData.windows[0] ? reflectData.windows[0].notes : []);
  // このレースに当てはまる反省（いちばん関係の深い1つだけ。所感を長くしないため）
  const PENDING = "（予測の数字にはまだ反映していません）";
  const SHORT = { ex: "展示タイム", st: "展示のスタート", form: "直近の調子", motor: "モーター" };
  function lessonsFor(r, code, pb) {
    const notes = mainNotes();
    const find = (key) => notes.find((x) => x.key === key);
    const nums = (x) => `${x.what === "win" ? "1着" : "2着以内"}：予測${p0(x.pred)}→実際${p0(x.actual)}`;
    const over = (x) => x.dir === "over";
    // 1) 本命が1コースで、この場の1コースにずれがある
    if (fact(r, pb.fav, "course") === 1 && code) {
      const x = find(`venue_in:${code}`);
      if (x) return [`反省ノートより：この場の1コースは${over(x) ? "予測ほど勝てていません" : "予測以上に勝っています"}（${nums(x)}）。` +
        `このレースの本命の数字も、やや${over(x) ? "高め" : "低め"}に出ているかもしれません${PENDING}。`];
    }
    // 2) 外のコース（4〜6）で、展示・スタート・調子・モーターが2番目までの艇がいる
    for (const k of ["ex", "st", "form", "motor"]) {
      const x = find(`${k}_out`);
      if (!x || (["ex", "st"].includes(k) && !r.exhibition)) continue;
      const b = [1, 2, 3, 4, 5, 6].find((n) => n !== pb.fav && fact(r, n, "course") >= 4 && fact(r, n, k) && fact(r, n, k) <= 2);
      if (b) return [`反省ノートより：4〜6コースで${SHORT[k]}の良い艇は、${over(x) ? "予測ほど上位に来ていません" : "予測以上に上位に来ています"}（${nums(x)}）。` +
        `${b}号艇の数字は、やや${over(x) ? "高め" : "低め"}に出ているかもしれません${PENDING}。`];
    }
    // 3) 本命の残り方
    const f = find("fav:top2") || find("fav:win");
    if (f) return [`反省ノートより：本命は${over(f) ? "予測ほど" : "予測以上に"}${f.what === "win" ? "勝てて" : "2着以内に残って"}${over(f) ? "いません" : "います"}（${nums(f)}）${PENDING}。`];
    // 4) 展示・スタート・調子・モーターが1番の艇
    for (const k of ["ex", "st", "form", "motor"]) {
      const x = find(`${k}:1`);
      if (!x || (["ex", "st"].includes(k) && !r.exhibition)) continue;
      const b = [1, 2, 3, 4, 5, 6].find((n) => fact(r, n, k) === 1 && n !== pb.fav);
      if (b) return [`反省ノートより：${SHORT[k]}が1位の艇は${over(x) ? "予測ほど勝てていません" : "予測以上に勝っています"}（${nums(x)}）。${b}号艇の数字は、やや${over(x) ? "高め" : "低め"}に出ているかもしれません${PENDING}。`];
    }
    return [];
  }
  function renderReflect() {
    const box = $("reflect");
    const w = reflectData && reflectData.windows[0];
    if (!box || !w || !w.races) return;
    box.hidden = false;
    $("reflect-sub").textContent = `${w.from}〜${w.to}（${w.races.toLocaleString("ja-JP")}レース）の予測と実際を、${w.checked}の条件で比べました。` +
      (w.notes.length ? `偶然では説明しにくいずれが${w.notes.length}件あり、確かな順に並べています。` : "偶然では説明しにくい大きなずれは見つかりませんでした。");
    const esc = A().esc;
    const item = (x) => `<li><span class="reflect-head">${esc(x.label)}<span class="reflect-dir reflect-dir--${x.dir}">${x.dir === "over" ? "予測が高すぎ" : "予測が低すぎ"}</span></span>` +
      `<span class="reflect-num">${x.what === "win" ? "1着" : "2着以内"}：予測 ${p0(x.pred)} → 実際 ${p0(x.actual)}（${x.n.toLocaleString("ja-JP")}${x.unit || "艇"}）</span>` +
      `<span class="reflect-plan"><b>対策の案：</b>${esc(x.plan)}</span></li>`;
    $("reflect-list").innerHTML = w.notes.slice(0, 3).map(item).join("");
    const rest = w.notes.slice(3);
    $("reflect-list-rest").innerHTML = rest.map(item).join("");
    const r30 = reflectData.windows[1];
    const extra = r30 ? r30.notes.filter((x) => !w.notes.some((y) => y.key === x.key && y.what === x.what)) : [];
    $("reflect-recent").hidden = extra.length === 0;
    $("reflect-recent-list").innerHTML = extra.map(item).join("");
    if (r30) $("reflect-recent-sub").textContent = `${r30.from}〜${r30.to}（${r30.races.toLocaleString("ja-JP")}レース）。90日の集計には出ていない、最近だけのずれです。数が少ないため、上の一覧より確かさは低めです。`;
    $("reflect-more").hidden = rest.length === 0 && extra.length === 0;
    $("reflect-more-sum").textContent = rest.length && extra.length ? `残り${rest.length}件と、直近30日で目立つずれを見る`
      : rest.length ? `残り${rest.length}件を見る` : "直近30日で目立つずれを見る";
  }
  async function loadReflect() {
    try {
      const res = await fetch("data/reflection.json", { cache: "no-cache" });
      if (!res.ok) return;
      reflectData = await res.json();
      renderReflect();
    } catch (e) { /* 反省ノートが無くても、ほかの機能は動かす */ }
  }

  // ---- 推奨レース・このレースの見立て（締切前でも使える情報だけ） ----
  function preTake(r, code) {
    const { BETS, state, pct, isRec } = A();
    const bt = state.bet;
    const pb = boatProbs(r);
    const top = ranked(r, bt)[0];
    const fw = pb.win[pb.fav - 1];
    const lines = [];
    lines.push(`本命は<b>${pb.fav}号艇</b>（1着の確率${p0(fw)}）。${BETS[bt].short}の予測1位は<b>${comboText(top.boats, bt)}</b>（${pct(top.p)}）です。`);
    const s = strengths(r, pb.fav);
    if (s.length) lines.push(`本命の根拠：${joinTop(s)}。`);
    let opinion;
    if (fw >= 0.6) opinion = "本命の信頼度は高いと見ています。大きく崩れる要素は少なめです。";
    else if (fw >= 0.45) opinion = `本命ですが盤石ではありません。対抗の${pb.second}号艇（1着${p0(pb.win[pb.second - 1])}）との争いと見ています。`;
    else opinion = `混戦と見ています。本命の${pb.fav}号艇でも1着は${p0(fw)}しかなく、どの艇にも勝つ目があります。`;
    lines.push(opinion);
    // 気をつける点：本命以外で、展示・スタート・調子のどれかが1番の艇
    const watch = pb.order.slice(1).filter((b) => !(fw < 0.6 && b === pb.second)) // 対抗は上で触れたので除く
      .map((b) => ({ b, s: strengths(r, b).filter((x) => !x.startsWith("1コース")) }))
      .filter((x) => x.s.length).slice(0, 1);
    for (const w of watch) lines.push(`気をつけたいのは${w.b}号艇（${joinTop(w.s)}）。展開しだいで上位に来る可能性があります。`);
    lines.push(...lessonsFor(r, code || state.venue, pb));
    const a = A().anaOf(r);
    if (a && a.rough) lines.push(`本命が2着以内に入る確率は${p0(a.favTop2)}と低く、<b>本命が負けそう</b>と判定しています。下に穴の候補も表示しています。`);
    if (isRec(r)) lines.push(`推奨レースに選んだ理由：予測1位の組の確率が${pct(top.p)}と、推奨の基準を上回っているためです。`);
    if (!r.exhibition) lines.push("まだ展示の前なので、展示の情報が入ると見立てが変わることがあります。");
    return lines;
  }

  // ---- 結果が出た後の振り返りと反省 ----
  const PLACE = ["1着", "2着", "3着", "4着", "5着", "6着"];
  function postTake(r, o) {
    const { BETS, state, pct } = A();
    const bt = state.bet;
    const pb = boatProbs(r);
    const fin = r.fin || [];
    const lines = [];
    const winText = o.win.map((i) => comboText(BETS[bt].boats[i], bt)).join("・");
    lines.push(`結果は<b>${winText}</b>${r.kt ? `（決まり手：${A().esc(r.kt)}）` : ""}。予測では${o.rank}位でした。`);
    if (!fin.length) return lines;
    const w = fin[0];
    const favPlace = fin.indexOf(pb.fav);
    if (o.rank === 1) {
      const s = strengths(r, w);
      lines.push(`読みどおりの決着です。${w}号艇が${s.length ? joinTop(s) + "の強みを" : "力を"}そのまま生かした形と見ています。`);
      lines.push("次に生かす点：本命の強みがそろったときの見立ては、今回は合っていました。同じ形が続くかを見ていきます。");
      return lines;
    }
    if (o.rank <= 3) lines.push("1位は外れたものの、正解は上位に入っており、見立ての方向は合っていました。");
    // 反省：勝った艇を低く見ていたか、本命が崩れたか
    if (w !== pb.fav) {
      const wr = winRankOf(pb, w);
      const s = strengths(r, w).filter((x) => !x.startsWith("1コース"));
      lines.push(`反省：${w}号艇の1着を${p0(pb.win[w - 1])}（${pb.order.length}艇中${wr}番目）と${wr >= 3 ? "低く見すぎました" : "やや低めに見ていました"}。` +
        (s.length ? `${joinTop(s)}を、もっと重く見るべきでした。` : "データからは読み切れない勝ち方でした。"));
    }
    if (favPlace >= 2 || favPlace < 0) {
      const ws = weaknesses(r, pb.fav);
      lines.push(`本命の${pb.fav}号艇が${favPlace >= 0 ? PLACE[favPlace] : "着外"}に沈んだのが、いちばん大きなずれです。` +
        (ws.length ? `不安材料（${joinTop(ws)}）が出た形と見ています。` : "事前のデータに不安材料はなく、展開負けと見ています。"));
    } else if (w !== pb.fav) {
      lines.push(`本命の${pb.fav}号艇は${PLACE[favPlace]}に残っており、本命の見立て自体は大きく外れていません。`);
    }
    // 次への対策（このレースから言えること。日をまたいだ集計は「反省ノート」で行う）
    const c = fact(r, w, "course");
    let next;
    if (w !== pb.fav && c && c >= 4 && /まくり/.test(r.kt || "")) next = "外のコースの艇が展示で良い気配を見せたときは、まくりの形を穴の候補として重く見ます。";
    else if (w !== pb.fav && fact(r, w, "ex") && fact(r, w, "ex") <= 2 && r.exhibition) next = "本命以外に展示タイム上位の艇がいるときは、その艇を絡めた組も考えます。";
    else if (favPlace >= 2) next = "本命の信頼度が高く見えるレースでも、穴の候補を合わせて確認するようにします。";
    else next = "2着・3着の読みの精度を上げることが課題です。";
    lines.push(`次に生かす点：${next}`);
    return lines;
  }

  // ---- 推奨レースの所感（レースの画面。推奨レースには常に出す） ----
  function renderTake(r, o) {
    const box = $("ai-take");
    if (!box) return;
    const show = Boolean(r) && A().isRec(r) && !r.void;
    box.hidden = !show;
    if (!show) return;
    const after = Boolean(o);
    $("ai-take-title").textContent = after ? "予想AIの所感（振り返りと反省）" : "予想AIの所感（このレースの見立て）";
    const lines = after ? postTake(r, o) : preTake(r);
    $("ai-take-list").innerHTML = lines.map((t) => `<li>${t}</li>`).join("");
  }

  // ---- 自分の予想への所感 ----
  // 「4-1-2」「4=1=2」「1=4」などを読む。全角の数字・記号も受け付ける
  function parsePick(text) {
    const t = text.replace(/[０-９]/g, (c) => String.fromCharCode(c.charCodeAt(0) - 0xfee0))
      .replace(/[ー－―−‐]/g, "-").replace(/[＝]/g, "=").replace(/\s+/g, "");
    const m = t.match(/^([1-6])([-=])([1-6])(?:([-=])([1-6]))?$/);
    if (!m) return null;
    const boats = [m[1], m[3], m[5]].filter(Boolean).map(Number);
    if (new Set(boats).size !== boats.length) return { error: "同じ艇が2回入っています。" };
    const ordered = m[2] === "-" && (!m[4] || m[4] === "-");
    const bt = boats.length === 2 ? "nirenpuku" : ordered ? "sanrentan" : "sanrenpuku";
    return { boats, bt, ordered };
  }
  function calibFor(bt, rank) {
    const c = A().state.index && A().state.index.rank_calib;
    return c && c[bt] ? c[bt].find((x) => rank >= x.from && rank <= x.to) : null;
  }
  function pickTake(r, pick) {
    const { BETS, state, pct, anaOf } = A();
    const bt = pick.bt;
    const key = bt === "sanrentan" ? pick.boats.join("-") : [...pick.boats].sort().join("-");
    const idx = BETS[bt].boats.findIndex((b) => (bt === "sanrentan" ? b.join("-") : b.join("-")) === key);
    const gone = r.scratched || [];
    if (pick.boats.some((n) => gone.includes(n))) return [`${pick.boats.filter((n) => gone.includes(n)).join("・")}号艇は欠場です。`];
    const rows = ranked(r, bt);
    const rank = rows.findIndex((x) => x.i === idx) + 1;
    const p = r.p[bt][idx];
    const text = comboText(bt === "sanrentan" ? pick.boats : [...pick.boats].sort(), bt);
    const lines = [];
    const note = bt !== state.bet ? `（${BETS[bt].short}として見ました）` : "";
    lines.push(`<b>${text}</b>（${BETS[bt].short}）の見立て${note}`);
    lines.push(`当たる確率（予測）：<b>${pct(p)}</b>（${rows.length}通り中${rank}位）`);
    const c = calibFor(bt, rank);
    if (c) lines.push(`過去1年の実績：予測${c.from === c.to ? `${c.from}位` : `${c.from}〜${c.to}位`}の組は、1組あたり${pct(c.hit)}の割合で当たっていました（予測の平均は${pct(c.p)}）。`);
    // 穴としての見方
    const pb = boatProbs(r);
    const a = anaOf(r);
    let shape;
    const pos = pick.boats.indexOf(pb.fav);
    if (pos < 0) shape = `本命の${pb.fav}号艇を外した<b>穴の形</b>です`;
    else if (bt === "sanrentan") shape = pos === 0 ? `本命の${pb.fav}号艇を1着に置いた<b>本命の形</b>です` : `本命の${pb.fav}号艇を${PLACE[pos]}に置いた<b>中穴の形</b>です`;
    else shape = `本命の${pb.fav}号艇を含む形です`;
    const inAna = a && pos < 0 && bt === state.bet && a.picks.some((x) => x.i === idx);
    lines.push(`穴としての見方：${shape}${inAna ? "（AIの穴の候補3組にも入っています）" : ""}。` +
      `このレースは${a && a.rough ? "<b>本命が負けそう</b>と判定しています" : r.exhibition ? "本命が負けそうの判定ではありません" : "展示前のため、本命が負けそうかはまだ判定していません"}。` +
      `本命が2着以内に入らない確率は${p0(1 - pb.top2[pb.fav - 1])}です。`);
    // 所感
    const lead = pick.boats[0];
    const parts = [];
    if (rank === 1) parts.push("AIの予測1位と同じ組で、素直な予想です。");
    else if (rank <= Math.max(3, Math.ceil(rows.length * 0.1))) parts.push("AIも上位に見ている組で、筋の通った予想です。");
    else if (rank <= Math.ceil(rows.length / 2)) parts.push("AIの見立てよりやや強気な予想です。");
    else parts.push("AIの見立てからはかなり離れた、大胆な予想です。");
    if (bt === "sanrentan" && lead !== pb.fav) {
      const s = strengths(r, lead);
      const lw = pb.win[lead - 1];
      const tone = lw >= 0.25 ? "十分に考えられる形です" : lw >= 0.12 ? "可能性はある形です" : "データ上は起きにくい形です";
      parts.push(`カギは${lead}号艇（1着${p0(lw)}、${pb.order.length}艇中${winRankOf(pb, lead)}番目）が${pb.fav}号艇より先に抜け出せるか。` +
        (s.length ? `材料は${joinTop(s)}。${tone}。` : `データ上の強みは目立たず、${tone}。`));
    }
    // いちばん弱い艇（2着・3着以内の確率がいちばん低い艇）
    const need = bt === "nirenpuku" ? pb.top2 : pb.top3;
    const weak = [...pick.boats].sort((x, y) => need[x - 1] - need[y - 1])[0];
    if (weak !== lead || bt !== "sanrentan") {
      const ws = weaknesses(r, weak);
      parts.push(`不安なのは${weak}号艇（${bt === "nirenpuku" ? "2着以内" : "3着以内"}に入る確率${p0(need[weak - 1])}）。` +
        (ws.length ? `不安材料は${joinTop(ws)}。` : "") + "この艇が来るかどうかが分かれ目です。");
    }
    lines.push(`AIの所感：${parts.join("")}`);
    // 結果が出ていれば答え合わせ
    if (r.res && r.res[bt]) {
      const hit = r.res[bt].includes(idx);
      const fin = r.fin || [];
      if (hit) lines.push(rank === 1 ? "結果：<b>的中</b>です。AIの予測1位とあなたの読みが、そろって当たりました。" : "結果：<b>的中</b>です。AIの予測を上回る、あなたの読みが当たりました。");
      else if (fin.length) {
        const k = pick.boats.length;
        const good = pick.boats.filter((b, j) => (pick.ordered ? fin[j] === b : fin.slice(0, k).includes(b)));
        const near = pick.boats.filter((b) => !good.includes(b) && fin.slice(0, k).includes(b));
        const where = pick.boats.map((b) => `${b}号艇${fin.indexOf(b) >= 0 ? PLACE[fin.indexOf(b)] : "着外"}`).join("・");
        lines.push(`結果：外れ（実際は${fin.slice(0, k).join(pick.ordered ? "-" : "=")}。あなたの予想の艇は ${where}）。` +
          (good.length ? `${good.join("・")}号艇の読みは合っていました。` : near.length ? `${near.join("・")}号艇は上位に来ており、着順の読みが惜しかった形です。` : "読みは大きくずれました。"));
      }
    }
    return lines;
  }

  // ---- その日の質問 ----
  function dayRaces() {
    const { state } = A();
    if (!state.day) return [];
    return state.day.venues.flatMap((v) => v.races.map((r) => ({ v, r })))
      .sort((a, b) => (a.r.t || "").localeCompare(b.r.t || "") || a.v.code - b.v.code);
  }
  const raceBtn = ({ v, r }, extra) =>
    `<button type="button" class="ai-race" data-v="${v.code}" data-r="${r.no}">${A().esc(v.name)} ${r.no}R${r.t ? `<small>${r.t}</small>` : ""}${extra ? `<small>${extra}</small>` : ""}</button>`;
  const upcoming = (x) => !x.r.res && !A().isClosed(x.r);

  function roughList() {
    const list = dayRaces().filter((x) => A().anaOf(x.r) && A().anaOf(x.r).rough);
    if (!list.length) return ["この日、本命が負けそうと判定したレースはまだありません（展示の情報が入ったレースから判定します）。"];
    const next = list.filter(upcoming);
    const show = (next.length ? next : list).slice(0, 12);
    return [`本命が負けそうと判定したレースは${list.length}レース${next.length ? `、そのうち締切前は${next.length}レース` : ""}です。本命が2着以内に入る確率が${p0(A().roughLine())}を下回るレースです。荒れやすさは「荒れ度の一覧」で見られます。`,
      `<span class="ai-races">${show.map((x) => raceBtn(x, `本命${A().anaOf(x.r).fav}号艇・2着内${p0(A().anaOf(x.r).favTop2)}`)).join("")}</span>`];
  }
  function recList() {
    const { BETS, state, isRec } = A();
    const list = dayRaces().filter((x) => isRec(x.r));
    if (!list.length) return [`この日の${BETS[state.bet].short}の推奨レースはまだありません。`];
    const done = list.filter((x) => x.r.res && x.r.res[state.bet]);
    const hit = done.filter((x) => x.r.res[state.bet].includes(ranked(x.r, state.bet)[0].i)).length;
    const next = list.filter(upcoming);
    return [`${BETS[state.bet].short}の推奨は${list.length}レース。` + (done.length ? `結果の出た${done.length}レース中${hit}レースが的中しています。` : "") +
      (next.length ? `締切前は${next.length}レースです。` : ""),
    `<span class="ai-races">${(next.length ? next : list).slice(0, 12).map((x) => raceBtn(x)).join("")}</span>`];
  }
  function dayReview() {
    const { BETS, state, pct, isRec } = A();
    const bt = state.bet;
    const list = dayRaces().filter((x) => x.r.res && x.r.res[bt] && !x.r.void);
    if (!list.length) return ["この日はまだ結果の出たレースがありません。"];
    let top1 = 0, recN = 0, recHit = 0, one = 0, nf = 0;
    const venueMiss = {};
    for (const { v, r } of list) {
      const h = r.res[bt].includes(ranked(r, bt)[0].i);
      if (h) top1++;
      else venueMiss[v.name] = (venueMiss[v.name] || 0) + 1;
      if (isRec(r)) { recN++; if (h) recHit++; }
      if (r.fin && r.fin.length) { nf++; if (r.fin[0] === 1) one++; }
    }
    const info = A().state.index.bet_types.find((b) => b.key === bt);
    const base = info ? info.valid.top1 : null;
    const rate = top1 / list.length;
    const lines = [`${list.length}レースの結果が出ています。${BETS[bt].short}の予測1位が当たったのは${top1}レース（${pct(rate, 0)}）。` +
      (recN ? `推奨レースは${recN}レース中${recHit}レース。` : "")];
    if (base) lines.push(rate >= base + 0.05 ? `過去1年の平均（${pct(base, 0)}）を上回る、読みの合った日でした。`
      : rate <= base - 0.05 ? `過去1年の平均（${pct(base, 0)}）を下回り、読みにくい日でした。`
        : `過去1年の平均（${pct(base, 0)}）並みの日でした。`);
    if (nf) {
      const r1 = one / nf;
      lines.push(`1号艇の1着は${nf}レース中${one}レース（${pct(r1, 0)}）。` +
        (r1 < 0.45 ? "インが弱く、荒れ気味の日だったと見ています。" : r1 > 0.6 ? "インが強く、本命サイドで決まりやすい日でした。" : "インの強さはふだん並みでした。"));
    }
    const worst = Object.entries(venueMiss).sort((a, b) => b[1] - a[1])[0];
    if (worst && worst[1] >= 4) lines.push(`反省：${worst[0]}では1位の外れが${worst[1]}レースと多く、この場の読みが合っていませんでした。日をまたいで同じ傾向が続くかを見ていきます。`);
    return lines;
  }
  function statsAnswer() {
    const { BETS, state, pct } = A();
    const ix = state.index;
    const m = ix.bet_types.find((b) => b.key === state.bet);
    const lines = [`過去1年（${ix.valid_range[0]}〜${ix.valid_range[1]}）の${BETS[state.bet].short}：予測1位の的中は${pct(m.valid.top1)}` +
      (m.recommended ? `、推奨レースでは${pct(m.recommended.hit_rate)}` : "") + "。"];
    const a = ix.ana && ix.ana.bet_types[state.bet];
    if (a) lines.push(`穴の候補3組のどれかが当たった割合は${pct(a.all.ana_hit)}、本命が負けそうなレースに絞ると${pct(a.rough.ana_hit)}です。`);
    if (m.live) {
      const l = m.live;
      lines.push(`公開後（${l.from}〜${l.to}、${l.races}レース）：予測1位の的中は${pct(l.top1)}` +
        (l.recommended ? `、推奨レースでは${pct(l.recommended.hit_rate)}（${l.recommended.races}レース）` : "") + "。レース数が少ないうちは数字が上下します。");
    }
    return lines;
  }

  // ---- 会話の画面 ----
  const QUICK = [
    ["race", "このレースの見立て"],
    ["ana", "このレースの穴は？"],
    ["rough", "今日の本命が負けそうなレース"],
    ["rec", "今日の推奨レース"],
    ["review", "今日の振り返り"],
    ["stats", "当たり具合（精度）"],
    ["reflect", "反省ノート"],
    ["growth", "成長記録"],
  ];
  function currentRace() {
    const { state } = A();
    if (!state.day || !state.venue || !state.race) return null;
    const v = state.day.venues.find((x) => x.code === state.venue);
    const r = v && v.races.find((x) => x.no === state.race);
    return r ? { v, r } : null;
  }
  function needRace() {
    return ["先にレース場とレースを選んでください。選んだレースについてお答えします。"];
  }
  function answer(kind, text) {
    const cur = currentRace();
    const { BETS, state, pct } = A();
    switch (kind) {
      case "race": {
        if (!cur) return needRace();
        const o = A().outcomeOf(cur.r);
        return [`<b>${A().esc(cur.v.name)} ${cur.r.no}R</b>（${BETS[state.bet].short}）`, ...(o ? postTake(cur.r, o) : preTake(cur.r))];
      }
      case "ana": {
        if (!cur) return needRace();
        const a = A().anaOf(cur.r);
        if (!a || !a.picks.length) return ["このレースの穴の候補は出せません。"];
        return [`<b>${A().esc(cur.v.name)} ${cur.r.no}R</b>の穴の候補（本命の${a.fav}号艇を含まない上位3組）：` +
          a.picks.map((x) => `${comboText(x.boats, state.bet)}（${pct(x.p)}）`).join("、"),
        a.rough ? "本命が負けそうと判定したレースなので、穴の候補が来る見込みはふだんより高めです。" : "本命が負けそうの判定ではないので、穴の候補は当たりにくいのが前提です。"];
      }
      case "rough": return roughList();
      case "rec": return recList();
      case "review": return dayReview();
      case "stats": return statsAnswer();
      case "reflect": {
        const w = reflectData && reflectData.windows[0];
        if (!w || !w.races) return ["反省ノートはまだできていません。結果がたまると作られます。"];
        if (!w.notes.length) return [`直近${w.days}日（${w.races.toLocaleString("ja-JP")}レース）では、偶然では説明しにくい大きなずれは見つかりませんでした。`];
        return [`直近${w.days}日（${w.races.toLocaleString("ja-JP")}レース）で見つかった、予測と実際のずれ（偶然とは考えにくい順）：`,
          ...w.notes.slice(0, 4).map((x) => `<b>${A().esc(x.label)}</b>：${x.what === "win" ? "1着" : "2着以内"} 予測${p0(x.pred)}→実際${p0(x.actual)}<br><small>対策の案：${A().esc(x.plan)}</small>`),
          "対策の案は、過去のデータで効果を確かめてから予測に採り入れます。確かめるまでは予測の数字は変わりません。"];
      }
      case "growth": return window.BoatGrowth ? window.BoatGrowth.answer() : ["成長記録はまだ読み込めていません。"];
      case "pick": {
        const pick = parsePick(text);
        if (pick.error) return [pick.error];
        if (!cur) return needRace();
        return [`<b>${A().esc(cur.v.name)} ${cur.r.no}R</b>`, ...pickTake(cur.r, pick)];
      }
      default:
        return ["すみません、その質問にはまだ答えられません。自分の予想（例：4-1-2、1=3）を入れるか、下のボタンから選んでください。"];
    }
  }
  // 入力の言葉から、何を聞かれたかを決める
  function intent(text) {
    if (parsePick(text)) return "pick";
    if (/成長|進化|採用|対策/.test(text)) return "growth";
    if (/反省ノート|傾向|ずれ|クセ|癖/.test(text)) return "reflect";
    if (/荒れ/.test(text)) return "rough";
    if (/推奨|おすすめ/.test(text)) return "rec";
    if (/穴/.test(text)) return "ana";
    if (/振り返|反省|今日の結果|成績/.test(text)) return /レース|この/.test(text) ? "race" : "review";
    if (/精度|当たり具合|的中率|実績/.test(text)) return "stats";
    if (/本命|見立て|理由|予想|なぜ|結果/.test(text)) return "race";
    return "unknown";
  }

  function addMsg(who, html) {
    const log = $("ai-log");
    const div = document.createElement("div");
    div.className = `ai-msg ai-msg--${who}`;
    div.innerHTML = html;
    log.appendChild(div);
    div.querySelectorAll(".ai-race").forEach((b) =>
      b.addEventListener("click", () => {
        A().goRace(Number(b.dataset.v), Number(b.dataset.r));
        updateContext();
        if (window.matchMedia("(max-width: 420px)").matches) openPanel(false); // スマホではシートを閉じて、選んだレースを見せる
      }));
    // ページ内の欄へ移る（会話を閉じて、その欄の見出しへ）
    div.querySelectorAll(".ai-jump").forEach((b) =>
      b.addEventListener("click", () => {
        const h = $(b.dataset.jump);
        if (!h) return;
        openPanel(false);
        h.scrollIntoView({ block: "start" });
        h.focus({ preventScroll: true });
      }));
    // AIの回答は吹き出しの先頭から読めるように、利用者の発言は末尾へ
    if (who === "ai") log.scrollTop = div.offsetTop - log.offsetTop - 8;
    else log.scrollTop = log.scrollHeight;
  }
  function ask(kind, label, text) {
    addMsg("user", A().esc(label));
    const lines = answer(kind, text || "");
    const aiNote = ["race", "pick", "review", "rough", "rec", "ana"].includes(kind) ? `<p class="ai-note">${NOTE}</p>` : "";
    addMsg("ai", lines.map((t) => `<p>${t}</p>`).join("") + aiNote);
  }
  function updateContext() {
    const el = $("ai-context");
    if (!el || !A()) return;
    const cur = currentRace();
    el.textContent = cur ? `対象：${cur.v.name} ${cur.r.no}R（${A().BETS[A().state.bet].short}）` : "対象：レース未選択（今日の質問は答えられます）";
  }
  let opener = null; // 閉じたら、開いたときに押したボタンへフォーカスを戻す
  function openPanel(open, from) {
    const panel = $("ai-panel");
    if (open) opener = from || $("ai-fab");
    panel.hidden = !open;
    $("ai-fab").setAttribute("aria-expanded", String(open));
    $("ai-fab").hidden = open;
    // 開いている間は後ろのページを操作できないようにする（Tab で後ろへ移らない）
    document.querySelectorAll("header, main, footer").forEach((el) => { el.inert = open; });
    if (open) {
      updateContext();
      if (!$("ai-log").children.length) addMsg("ai", "<p>予想AIです。下のボタンで質問するか、自分の予想（例：<b>4-1-2</b>＝3連単、<b>4=1=2</b>＝3連複、<b>1=4</b>＝2連複）を入れてください。選んでいるレースについて、当たる確率・過去の実績・穴としての見方・所感をお答えします。</p>");
      $("ai-input").focus();
    } else (opener && document.contains(opener) ? opener : $("ai-fab")).focus();
  }
  function setup() {
    const quick = $("ai-quick");
    if (!quick) return;
    quick.innerHTML = QUICK.map(([k, t]) => `<button type="button" class="ai-q" data-k="${k}">${t}</button>`).join("");
    quick.querySelectorAll(".ai-q").forEach((b) => b.addEventListener("click", () => ask(b.dataset.k, b.textContent)));
    $("ai-form").addEventListener("submit", (e) => {
      e.preventDefault();
      const t = $("ai-input").value.trim();
      if (!t) return;
      $("ai-input").value = "";
      ask(intent(t), t, t);
    });
    $("ai-fab").addEventListener("click", () => openPanel(true));
    $("ai-close").addEventListener("click", () => openPanel(false));
    document.addEventListener("keydown", (e) => { if (e.key === "Escape" && !$("ai-panel").hidden) openPanel(false); });
    $("ai-ask-pick").addEventListener("click", () => openPanel(true, $("ai-ask-pick")));
    // 所感欄のリンクやページ末尾が見えている間は、浮いたボタンを引っ込める（重なって押しにくくならないように）
    if ("IntersectionObserver" in window) {
      const seen = new Set();
      const io = new IntersectionObserver((es) => {
        es.forEach((e) => (e.isIntersecting ? seen.add(e.target) : seen.delete(e.target)));
        $("ai-fab").classList.toggle("is-tucked", seen.size > 0);
      });
      [$("ai-ask-pick"), document.querySelector(".site-footer")].forEach((el) => el && io.observe(el));
    }
  }

  loadReflect();
  window.BoatAI = { renderTake, updateContext, parsePick, pickTake, preTake, postTake };
  if (document.readyState === "loading") document.addEventListener("DOMContentLoaded", setup);
  else setup();
})();
