# `cancer-screen-qc` — プロジェクト計画書（`v0.1.0` 同期版）

> **概要**: DepMap / PRISM / CTRP / GDSC などの公開がん細胞株・薬剤スクリーニングデータセットを横断し、**組織型ラベル不一致・混入株候補・非正傾き用量反応曲線・データセット間重複（リーク）**を自動検出する全がん種対応の汎用品質管理（QC）監査 CLI ツール。
>
> **位置づけ（Research Use Only）**: 本ツールは公開前臨床研究データセットの品質監査・再現性向上のみを目的としており、臨床診断・治療選択・医療判断には使用しません。

## 1. 別リポジトリとして独立させた理由

- `sarcoma_drug_discovery`（肉腫固有の創薬探索パイプライン）から QC 監査機能を切り出すことで、**肉腫以外の全がん種**（肺・乳・大腸・白血病・脳腫瘍など）を対象に再利用できる。
- `pip` / `uv` 単体で導入できる軽量な汎用 OSS（MIT License）として公開でき、バイオインフォマティクス研究者・データ解析コミュニティ全体に広く還元しやすい。

## 2. 着想の起源（`v0.1.0` 実データ監査で確認済みの実例）

1. **融合遺伝子 × 組織型ラベル不一致の自動検出**
   - DepMap Public 24Q4（`2,105` モデル）の `ACH-001275`（`OSA 1777` / `CVCL_ZV94`）は `Bone / Osteosarcoma` と登録されているが、同データの `OmicsFusionFiltered.csv` に滑膜肉腫特有の `SS18::SSX2`（raw `SS18--SSX2`, `FFPM = 8.7436`, `JunctionReadCount = 290`, `SpanningFragCount = 247`）が検出される（`PublicComments` でも `"Misidentified line: Originally though to be SYO1 but STR confirms this line to be OSA 1777."` と記載済み）。
   - あわせて `ACH-002047`（`HIRS-BM` / `CVCL_E060`, `Uterus / Endometrial Carcinoma`, `PAX3::FOXO1`, `FFPM = 0.474`）を高優先度 `lineage_mismatch`（計 `2` 件）、`EML4::ALK` の非肺がん文脈 3 株（`C10`, `HS-PSS`, `SNU-324`）を中優先度 `unusual_fusion_context`（計 `3` 件）として明確に分離検出する。
2. **非正傾き（`slope <= 0`）4PL 用量反応曲線による IC50 誤推定の防止**
   - PRISM Secondary 19Q4（全 `701,004` 曲線）の 4PL パラメータには **`slope < 0` が `192,155` 件**（`zero_slope = 0`、うち `lower_limit > upper_limit` の漸近線逆転が `165,195` 件）含まれ、そのうち**有限 `ic50` を持つ曲線が `3,049` 件**（`ic50 > 0`: `3,036` 件、`ic50 == 0`: `13` 件）存在する。
   - **厳密な `2,993` 件の定義**: `slope <= 0` かつ**有限 `ic50`** かつ **`passed_str_profiling == True`（`str_status == "passed"`）**を満たす曲線が **`2,993` 件**である。内訳は以下の通り（`results/qc_summary.json` 準拠）。
     - `str_status == "passed"`（`passed_str_profiling == True`）: **`2,993` 件**（うち `ic50 > 0` が **`2,981` 件**、`ic50 == 0` が **`12` 件**）
     - `str_status == "failed"`（`passed_str_profiling == False`）: **`56` 件**
     - `str_status` が `unknown` / `not_available`: **`0` 件**（合計 `2,993 + 56 + 0 = 3,049` 件）
   - そのまま有限 `ic50` を採用すると、例として `METHOTREXATE` 等の臨床到達比（`unbound Cmax / IC50`）が `1.92x` → `56.5x` へ過大評価され得る。
   - 一方、CTRPv2（`395,263` 曲線、`371,066` 評価済み、`24,197` 欠測）では `negative_slope = 65` 件・`zero_slope = 20,907` 件（有限 `ic50` 付きは `zero_slope` の `1` 件のみ）、STR 情報は `not_available`（`395,263` 件）であり **`passed` としては絶対に計上しない**（`inverted_with_finite_ic50_passed_str = 0`）。
3. **「独立検証」と誤認される細胞株重複（データリーク）の定量化**
   - `PRISM_Secondary` vs `PRISM_Primary`（全がん種 `480/480 = 100%`）や `GDSC1` vs `GDSC2`（`960/969 = 99.07%`）など、同一患者・同一 ID 体系で高重複率となる組み合わせを `auc` 非欠損ベースで定量検出する（高リーク切片 `1,176` 件、閾値 `>= 80%`, `n >= 5`）。

## 3. 4 つのコア監査モジュール

### M-A. Lineage & Fusion Concordance Audit（組織型 × 融合遺伝子整合性）
- **入力**: DepMap `Model.csv`, `OmicsFusionFiltered.csv`, （任意）Cellosaurus 誤同定／コンタミ既知 RRID リスト（`--cellosaurus-misid`）
- **内容**:
  - がん種別の代表融合遺伝子カタログ（20 グループ、`config/canonical_fusions.yaml`、wheel に同梱）と登録組織型を照合。
  - パラログ表記ゆれ（例: `C11orf95--RELA -> ZFTA::RELA`, `SS18--SSX2B -> SS18::SSX2`）を吸収しつつ、`specificity: high` の `lineage_mismatch`（`2` 件）、`specificity: moderate` の `unusual_fusion_context`（`3` 件）、および `expected_fusion_absent`（`1` 件: `ACH-001274` / `SW982`）を区別して出力。
  - `excluded_lineages` を考慮し、任意の Cellosaurus `RRID` リストと照合して既知誤同定株をマーク。

### M-B. Cross-Dataset Annotation & Duplicate Audit（データセット間ドリフト・重複）
- **入力**: DepMap `Model.csv` × GDSC（`GDSC1`/`GDSC2` `fitted_dose_response`）× CTRP（`CTRPv2.rds` または CTD² 形式テキスト/ディレクトリ）
  - **Sanger Cell Model Passports 専用入力ローダーは `v0.2` で実装予定**（`v0.1.0` では未実装）。
- **内容**:
  - `SangerModelID` / `COSMICID` / `RRID` / 正規化細胞株名で横断紐付けし、行順不変のカバレッジ統計と曖昧キー件数を出力（`GDSC1`: `969/970`, `GDSC2`: `968/969`, `CTRPv2`: `842/887`, 曖昧マッピング `0`）。
  - 明示的 TCGA/GDSC コード対応表を用いて `annotation_drift`（`25` 件）と `unresolved_code`（`9` 件）を分離。
  - `PatientID` 共有株（`163` クラスタ、`359` モデル、うちラベル不一致 `47` クラスタ）を抽出し、統計解析前の重複除去を促す警告を生成。

### M-C. Dose-Response Curve Sanity Audit（用量反応曲線異常検出）
- **入力**: PRISM Secondary（`secondary-screen-dose-response-curve-parameters.csv`）、GDSC1/GDSC2（`fitted_dose_response`）、CTRP v2（`CTRPv2.rds` / CTD² `curves_post_qc`）
- **内容**:
  - `slope < 0`（負傾き）と `slope == 0`（フラットフィット）を分離して検出し、CTRP `E_inf` のパーセント表記を比率スケールへ正規化した上で極端漸近線、低 `R²`（`< 0.3`）、行単位用量範囲外有限 `IC50`（GDSC1: `203,105` 件、GDSC2: `174,545` 件、CTRPv2: `57,561` 件；PRISM Secondary は既定範囲 `0.00061–10.0 µM` で `9,126` 件）、正規化 `AUC` 異常値（`< 0` または `> 1.5`；未正規化 CTD² `area_under_curve` はスキップ）、4 値 `str_status`（`passed` / `failed` / `unknown` / `not_available`）を集計。
  - 推奨クリーン化フィルタ 6 ルール（`drop_inverted_slope` 等）を JSON/Markdown で出力。

### M-D. Cohort Overlap & Data Leakage Audit（重複率・リーク監査）
- **入力**: 2 つ以上のスクリーン／コホート（PRISM Primary / Secondary、GDSC1、GDSC2、CTRPv2）
- **内容**:
  - 全がん種・lineage・disease・subtype・対象薬剤（`--target-drugs`）ごとに、実効非 `NaN` `AUC` ベース（PRISM Primary は有限値あり）のモデル重複・`PatientID` 考慮の兄弟株重複（stratum / global）・非重複独立株数・小標本フラグを算出。

## 4. リポジトリ構成・CLI・出力設計（`v0.1.0`）

```text
cancer_screen_qc/
├── .github/workflows/ci.yml           # Python 3.11/3.12 pytest + wheel smoke test
├── LICENSE                            # MIT License
├── README.md                          # 使い方・免責・コミュニティ報告へのリンク
├── pyproject.toml                     # Python >= 3.11, Hatchling, catalog 同梱設定
├── config/
│   └── canonical_fusions.yaml         # 全がん種代表融合カタログ（20 グループ、wheel 同梱）
├── docs/
│   ├── project_plan.md                # 本計画書
│   ├── release_checklist.md           # v0.1.0 公開チェックリスト
│   └── community_reports/
│       ├── depmap_lineage_fusion_report.md
│       └── prism_dose_response_qc_report.md
├── src/cancer_screen_qc/
│   ├── __init__.py
│   ├── cli.py                         # `cancer-screen-qc` CLI
│   ├── loaders.py                     # DepMap / PRISM / GDSC / CTRP 読み込み・ID正規化
│   ├── audit_lineage_fusion.py        # M-A
│   ├── audit_cross_dataset.py         # M-B
│   ├── audit_curves.py                # M-C
│   ├── audit_overlap.py               # M-D
│   └── report.py                      # Markdown レポート & フォーラム報告ドラフト生成
└── tests/
    ├── test_audits.py
    ├── test_cli_e2e.py
    └── test_loaders.py
```

### CLI 使用例（`v0.1.0`）
```bash
uv run cancer-screen-qc audit \
  --depmap-model data/Model.csv \
  --depmap-fusions data/OmicsFusionFiltered.csv \
  --prism-primary data/Repurposing_Public_24Q2_Extended_Primary_Data_Matrix.csv \
  --prism-secondary data/secondary-screen-dose-response-curve-parameters.csv \
  --gdsc data/GDSC2_fitted_dose_response_27Oct23.xlsx \
  --gdsc data/GDSC1_fitted_dose_response_27Oct23.xlsx \
  --ctrp data/CTRPv2.rds \
  --target-drugs "1S,3R-RSL-3;OLAPARIB;METHOTREXATE" \
  --emit-forum-drafts \
  --out results/
```
- `--gdsc` は複数回指定可能（`--gdsc-label` 省略時は `DATASET` 列から `GDSC1`/`GDSC2` を自動判別）。
- CTRP v2 入力フラグは **`--ctrp`**（`CTRPv2.rds`、`.txt`/`.csv`、または CTD² ディレクトリを指定）。
- `--target-drugs` は `;` 区切り（または複数回指定）で `1S,3R-RSL-3` のようなカンマ入り化合物名を保持。
- `config/canonical_fusions.yaml` は wheel 内 `cancer_screen_qc/data/canonical_fusions.yaml` に同梱されるため、任意ディレクトリから実行可能。

### 主な出力（`--out` 配下、すべて `.gitignore` 対象）
- `qc_lineage_fusion_alerts.csv`
- `qc_cross_dataset_drift.csv`
- `qc_curve_anomalies.csv`
- `qc_cohort_overlap.csv`
- `qc_report.md`（要約＋主要ワーニング）
- `qc_summary.json`（厳密 RFC 8259 JSON、入力 SHA-256 プロベナンス付き）
- `forum_drafts/*.md`（任意: `--emit-forum-drafts` 指定時に生成）

## 5. 開発ロードマップ

| マイルストーン | 状態 | 内容 | 完了条件 / 実測結果 |
| :--- | :---: | :--- | :--- |
| **M1: 基盤構築 + Curve Sanity Audit** | 完了 (`v0.1.0`) | `pyproject.toml`, `MIT LICENSE`, `pytest`, GitHub Actions + M-C | PRISM Secondary で **`2,993` 件**（`slope <= 0` & 有限 `ic50` & `passed_str_profiling == True`；`ic50 > 0`: `2,981`、`ic50 == 0`: `12`、`failed`: `56`、`unknown/not_available`: `0`）を自動再現。CTRPv2 `not_available` 非計上を確認。 |
| **M2: Lineage & Fusion Concordance Audit** | 完了 (`v0.1.0`) | M-A（20 グループカタログ、パラログ正規化、Cellosaurus RRID 任意照合） | `ACH-001275` (`OSA 1777`, `SS18::SSX2`) と `ACH-002047` (`HIRS-BM`, `PAX3::FOXO1`) を high `lineage_mismatch`、`EML4::ALK` 3 株を medium `unusual_fusion_context` に分離検出。 |
| **M3: Cross-Dataset Drift & Overlap Audit** | 完了 (`v0.1.0`) | M-B / M-D（DepMap × GDSC1/2 × CTRPv2 横断照合・`PatientID` 兄弟株対応重複監査） | `sarcoma_drug_discovery` 取得データで実地検証完了。`pytest` `35/35` 通過（0 warnings）＋ wheel 単体スモークテスト通過。 |
| **M4: 公開準備 & コミュニティ貢献** | 進行中 (`v0.1.0`) | `release_checklist.md`・`docs/community_reports/*.md` 整備 → 人手レビュー後の公開 & フォーラム投稿 | リポジトリ公開切替（ユーザーが手動実行）と DepMap / PRISM フォーラムへのレビュー済み報告投稿。 |
| **`v0.2` 予定** | 計画中 | **Sanger Cell Model Passports 専用入力ローダー**、追加融合カタログ拡張、Cellosaurus 誤同定リストの再現可能取得補助 | CMP 公式メタデータの自動読み込み・M-B 照合カバレッジ向上。 |

## 6. ライセンス・データ方針・免責
- **ソースコード**: MIT License（[LICENSE](../LICENSE)）。
- **元データ非同梱**: `data/`、`results/`、`forum_drafts/` は `.gitignore` で除外し、利用者が各公式配布元（DepMap / PRISM / Sanger / NCI CTD² / ORCESTRA / Cellosaurus）の利用規約に従って取得する。
- **位置づけ**: 公開前臨床研究データセットの品質監査・研究再現性向上ツールであり、医療判断には使用しない。
