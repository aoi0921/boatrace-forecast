# SQLite テーブル設計（data/boatrace.db）

定義の正本は `src/boatrace/schema.sql`。
**列名ルール:** `res_` で始まる列＝レース後に分かる情報（正解ラベル・検証用）。**予測の特徴量に使わない。**
`bi_` で始まる列＝直前情報ページ由来（レース前に公開）。

## entries（主テーブル：1行 = 1艇 × 1レース）

| 列 | 意味 | 出典 | レース前? |
|---|---|---|---|
| race_id, boat_no | レースID（YYYYMMDD_場_R）＋枠番 = 主キー | — | — |
| toban | 選手登録番号 | 番組表 | ○ |
| racer_name, age, branch | 氏名・年齢・支部 | 番組表 | ○ |
| weight_kg | 体重 | 番組表 | ○ |
| racer_class | 級別 A1/A2/B1/B2 | 番組表 | ○ |
| nat_win_rate, nat_2rate | 全国勝率・全国2連率 | 番組表 | ○ |
| loc_win_rate, loc_2rate | 当地勝率・当地2連率 | 番組表 | ○ |
| motor_no, motor_2rate | モーター番号・2連率 | 番組表 | ○ |
| boat_id, boat_2rate | ボート番号・2連率 | 番組表 | ○ |
| exhibition_time | 展示タイム | 競走成績 | ○（展示航走はレース前） |
| bi_weight_kg, bi_adjust_weight | 当日体重・調整重量 | 直前情報 | ○ |
| bi_tilt | チルト角 | 直前情報 | ○ |
| bi_propeller, bi_parts_exchange | プロペラ・部品交換 | 直前情報 | ○ |
| bi_exhibit_course, bi_exhibit_st | 展示の進入コース・展示ST（Fは負値） | 直前情報 | ○ |
| res_rank_text, res_rank | 着順（原文 / 1〜6の数値。F・失格・欠場はNULL） | 競走成績 | ✕ 正解ラベル |
| res_course, res_st, res_race_time | 本番の進入コース・ST・タイム | 競走成績 | ✕ |

## races（1行 = 1レース）

| 列 | 意味 | 出典 | レース前? |
|---|---|---|---|
| race_id | 主キー | — | — |
| race_date, venue_code, venue_name, race_no | 日付・場・レース番号 | 番組表 | ○ |
| meet_title, meet_day, is_final_day | 大会名・節の何日目・最終日フラグ | 番組表 / 直前情報 | ○ |
| grade | SG/G1/G2/G3/一般 | 直前情報 | ○ |
| race_type, distance_m, deadline_time | 種別名・距離・締切予定 | 番組表 | ○ |
| bi_weather, bi_wind_dir, bi_wind_speed_m, bi_wave_cm, bi_air_temp_c, bi_water_temp_c | 天候・風向(16方位番号)・風速・波高・気温・水温 | 直前情報 | ○（`bi_weather_is_prerace=1` の行のみ） |
| bi_weather_label, bi_weather_is_prerace | 観測時点の表示 / レース前観測か | 直前情報 | — |
| res_weather, res_wind_dir, res_wind_speed_m, res_wave_cm | レース時の気象 | 競走成績 | △ レース時点 |
| res_status | 成立 / 中止 / 2連複不成立 | 競走成績 | ✕ |
| res_technique | 決まり手 | 競走成績 | ✕ |
| res_nirenpuku, res_nirenpuku_payout, res_nirenpuku_popularity | 2連複の組番・払戻金・人気 | 競走成績 | ✕ 正解ラベル |

## racer_periods（1行 = 1選手 × 1期）

| 列 | 意味 |
|---|---|
| toban, period_code | 主キー（period_code = ファイルのYYMM） |
| calc_from, calc_to | 成績の算出期間 |
| available_from | **この成績を使ってよい最初の日**（リーク防止の結合キー） |
| racer_class, win_rate, top2_rate, starts, firsts, seconds, avg_st | 期の級別・勝率・2連対率・出走数・1着/2着数・平均ST |
| c1_〜c6_ starts / top2_rate / avg_st / avg_st_rank / firsts / seconds | コース別成績（進入回数・2連対率・平均ST・平均ST順位・1着/2着数） |

## payouts（1行 = 1レース × 券種 × 組番）
race_id, bet_type（単勝〜3連複）, combo, amount（100円あたり払戻）, popularity（人気）。同着で複数行になりうる。

## fetch_log
取得履歴（source, key, status = ok / not_found / parse_error, note, fetched_at）。

## live_results（当日の結果ページ。2026-12-07 追加）

| 列 | 意味 |
|---|---|
| race_id | レースID（主キー） |
| status | 'ok'＝結果あり / 'void'＝中止・不成立 |
| finish | 着順の艇番をカンマ区切り（1着から。F・失格・欠場は含めない） |
| technique | 決まり手 |
| courses | 進入コース → 艇番（JSON。スタート情報の並び） |
| st | 艇番 → スタートタイミング（JSON。フライングは負値） |
| wind_speed_m, wave_cm, weather | レース時の風速・波高・天候 |
| fetched_at | 取得時刻 |

**予測の特徴量には使わない**（表示と振り返りの所感のためだけ）。翌日の一括ダウンロードの成績が正本。
