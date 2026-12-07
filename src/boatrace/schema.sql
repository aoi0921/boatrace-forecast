-- ボートレース2連複予測 データバンク
-- 命名規則: res_ で始まる列は「レース後に分かる情報」= 正解ラベル/検証用。予測の特徴量に使ってはいけない。

-- 1行 = 1レース
CREATE TABLE IF NOT EXISTS races (
    race_id            TEXT PRIMARY KEY,      -- YYYYMMDD_場コード_レース番号 例 20261105_22_01
    race_date          TEXT NOT NULL,         -- YYYY-MM-DD
    venue_code         INTEGER NOT NULL,      -- 場コード 01桐生〜24大村
    venue_name         TEXT,
    race_no            INTEGER NOT NULL,
    meet_title         TEXT,                  -- 節の大会名
    meet_day           INTEGER,               -- 節の何日目（番組表）
    is_final_day       INTEGER,               -- 最終日なら1（直前情報ページの日付タブから判定）
    grade              TEXT,                  -- SG / G1 / G2 / G3 / 一般 （直前情報ページ）
    race_type          TEXT,                  -- 予選・一般戦・優勝戦などの種別名
    distance_m         INTEGER,
    deadline_time      TEXT,                  -- 投票締切予定 HH:MM（番組表）
    -- 直前情報ページの水面気象（「nR時点」の値。1Rは過去分だと当日最終値になるためリーク扱い）
    bi_weather         TEXT,
    bi_wind_dir        INTEGER,               -- 風向 1〜16（16方位, 公式アイコン番号）
    bi_wind_speed_m    REAL,
    bi_wave_cm         REAL,
    bi_air_temp_c      REAL,
    bi_water_temp_c    REAL,
    bi_weather_label   TEXT,                  -- 例「5R時点」「16:33現在」
    bi_weather_is_prerace INTEGER,            -- 1=このレースより前の観測と確認できた
    -- 競走成績ファイルの気象（レース時点の観測。締切直前とほぼ同じだが厳密にはレース時）
    res_weather        TEXT,
    res_wind_dir       TEXT,
    res_wind_speed_m   REAL,
    res_wave_cm        REAL,
    -- 正解ラベル
    res_status         TEXT,                  -- 成立 / 不成立・中止 など
    res_technique      TEXT,                  -- 決まり手
    res_nirenpuku      TEXT,                  -- 2連複の組番 例 "1-3"（同着時は payouts を参照）
    res_nirenpuku_payout INTEGER,             -- 2連複払戻金（100円あたり）
    res_nirenpuku_popularity INTEGER
);

-- 1行 = 1艇 × 1レース
CREATE TABLE IF NOT EXISTS entries (
    race_id            TEXT NOT NULL REFERENCES races(race_id),
    boat_no            INTEGER NOT NULL,      -- 枠番（艇番）1〜6
    toban              INTEGER NOT NULL,      -- 選手登録番号
    racer_name         TEXT,
    age                INTEGER,
    branch             TEXT,                  -- 支部
    weight_kg          REAL,                  -- 番組表の体重
    racer_class        TEXT,                  -- 級別 A1/A2/B1/B2
    nat_win_rate       REAL,                  -- 全国勝率
    nat_2rate          REAL,                  -- 全国2連率(%)
    loc_win_rate       REAL,                  -- 当地勝率
    loc_2rate          REAL,                  -- 当地2連率(%)
    motor_no           INTEGER,
    motor_2rate        REAL,
    boat_id            INTEGER,               -- ボート番号
    boat_2rate         REAL,
    -- 直前情報（レース前に公開）
    exhibition_time    REAL,                  -- 展示タイム（競走成績ファイルから）
    bi_weight_kg       REAL,                  -- 当日の体重
    bi_adjust_weight   REAL,                  -- 調整重量
    bi_tilt            REAL,                  -- チルト角
    bi_propeller       TEXT,                  -- プロペラ（新 等）
    bi_parts_exchange  TEXT,                  -- 部品交換（カンマ区切り）
    bi_exhibit_course  INTEGER,               -- 展示（スタート展示）での進入コース
    bi_exhibit_st      REAL,                  -- 展示スタートタイミング（Fは負値で保存）
    -- 正解ラベル・レース後情報
    res_rank_text      TEXT,                  -- 着順の原文 01〜06 / F / L / K0 / S1 / 転 など
    res_rank           INTEGER,               -- 着順（1〜6）。失格・欠場等は NULL
    res_course         INTEGER,               -- 実際の進入コース（レース開始時に確定）
    res_st             REAL,                  -- 本番スタートタイミング（フライングは負値）
    res_race_time      TEXT,
    PRIMARY KEY (race_id, boat_no)
);
CREATE INDEX IF NOT EXISTS idx_entries_toban ON entries(toban);

-- 選手の期別成績（半年ごと）。available_from 以降のレースでのみ使う（リーク防止）
CREATE TABLE IF NOT EXISTS racer_periods (
    toban              INTEGER NOT NULL,
    period_code        TEXT NOT NULL,         -- ファイル名の YYMM 例 2604
    calc_from          TEXT,                  -- 算出期間（自）
    calc_to            TEXT,                  -- 算出期間（至）
    available_from     TEXT NOT NULL,         -- この成績を使ってよい最初の日（適用期の開始日）
    racer_class        TEXT,
    win_rate           REAL,
    top2_rate          REAL,                  -- 2連対率(%)
    starts             INTEGER,
    firsts             INTEGER,
    seconds            INTEGER,
    avg_st             REAL,                  -- 平均スタートタイミング
    c1_starts INTEGER, c1_top2_rate REAL, c1_avg_st REAL, c1_avg_st_rank REAL, c1_firsts INTEGER, c1_seconds INTEGER,
    c2_starts INTEGER, c2_top2_rate REAL, c2_avg_st REAL, c2_avg_st_rank REAL, c2_firsts INTEGER, c2_seconds INTEGER,
    c3_starts INTEGER, c3_top2_rate REAL, c3_avg_st REAL, c3_avg_st_rank REAL, c3_firsts INTEGER, c3_seconds INTEGER,
    c4_starts INTEGER, c4_top2_rate REAL, c4_avg_st REAL, c4_avg_st_rank REAL, c4_firsts INTEGER, c4_seconds INTEGER,
    c5_starts INTEGER, c5_top2_rate REAL, c5_avg_st REAL, c5_avg_st_rank REAL, c5_firsts INTEGER, c5_seconds INTEGER,
    c6_starts INTEGER, c6_top2_rate REAL, c6_avg_st REAL, c6_avg_st_rank REAL, c6_firsts INTEGER, c6_seconds INTEGER,
    PRIMARY KEY (toban, period_code)
);

-- 全券種の払戻金（同着・特払いも複数行で保持）
CREATE TABLE IF NOT EXISTS payouts (
    race_id    TEXT NOT NULL REFERENCES races(race_id),
    bet_type   TEXT NOT NULL,   -- 単勝/複勝/2連単/2連複/拡連複/3連単/3連複
    combo      TEXT NOT NULL,
    amount     INTEGER,
    popularity INTEGER,
    PRIMARY KEY (race_id, bet_type, combo)
);

-- 取得履歴（どのファイル/ページを、いつ、どう取得したか）
CREATE TABLE IF NOT EXISTS fetch_log (
    source     TEXT NOT NULL,   -- program / result / racer_period / beforeinfo
    key        TEXT NOT NULL,   -- 日付やrace_id
    status     TEXT NOT NULL,   -- ok / not_found / parse_error
    note       TEXT,
    fetched_at TEXT NOT NULL,
    PRIMARY KEY (source, key)
);

-- 当日の結果ページ（表示・振り返りの所感のためだけ。予測の特徴量には使わない）
CREATE TABLE IF NOT EXISTS live_results (
    race_id      TEXT PRIMARY KEY,
    status       TEXT NOT NULL,          -- ok / void
    finish       TEXT,                   -- 着順の艇番（例 '1,2,3,5,6,4'）
    technique    TEXT,                   -- 決まり手
    courses      TEXT,                   -- JSON {コース: 艇番}
    st           TEXT,                   -- JSON {艇番: ST（Fは負値）}
    wind_speed_m REAL,
    wave_cm      REAL,
    weather      TEXT,
    fetched_at   TEXT
);
