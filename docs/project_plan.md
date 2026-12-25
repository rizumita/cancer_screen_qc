# `cancer-screen-qc` — プロジェクト計画書

> **概要**: DepMap / PRISM / CTRP / GDSC などの公開がん細胞株・薬剤スクリーニングデータセットを横断し、**組織型ラベル不一致・混入株・逆転用量反応曲線・データセット間重複（リーク）**を自動検出する全がん種対応の汎用品質管理（QC）監査 CLI ツール。

## 1. 別リポジトリとして独立させる理由

- `sarcoma_drug_discovery`（肉腫固有の創薬探索パイプライン）から QC 監査機能を切り出すことで、**肉腫以外の全がん種**（肺・乳・大腸・白血病・脳腫瘍など）を対象に再利用できる。
- `pip` / `uv` 単体で導入できる軽量な汎用 OSS（MIT License）として公開でき、バイオインフォマティクス研究者・データ解析コミュニティ全体に広く還元しやすい。

## 2. 着想の起源（実データで確認済みの実例）

1. **融合遺伝子 × 組織型ラベル不一致の自動検出**
   - DepMap Public 24Q4 の `ACH-001275`（`OSA 1777` / `CVCL_ZV94`）は `Osteosarcoma` と登録されているが、同データの `OmicsFusionFiltered.csv` に滑膜肉腫特有の `SS18::SSX2`（`FFPM = 8.7436`）が存在し、CRISPR 依存性でも滑膜肉腫型を示す（Cellosaurus 上の `SYO-1` 混入報告と一致）。
2. **逆転 4PL 用量反応曲線による IC50 誤推定の防止**
   - PRISM Secondary 19Q4 の 4PL フィッティングパラメータには `slope <= 0`（`192,155` 件）のうち有限 `ic50` を持つ曲線が `3,049` 件、さらに **`passed_str_profiling == True` を満たすものが 2,993 件**（うち `ic50 > 0` が `2,981` 件、`ic50 == 0` が `12` 件）含まれており、そのまま有限 `ic50` を採用すると `METHOTREXATE` 等の臨床到達比（`unbound Cmax / IC50`）が `1.92x` → `56.5x` へ過大評価される。
3. **「独立検証」と誤認される細胞株重複（データリーク）の定量化**
   - PRISM Primary と Secondary のように同一 ID 体系で高重複率（例: Ewing 肉腫で `5/5 = 100%`）となる組み合わせを事前に定量検出する必要がある。

## 3. 4 つのコア監査モジュール

### M-A. Lineage & Fusion Concordance Audit（組織型 × 融合遺伝子整合性）
- **入力**: DepMap `Model.csv`, `OmicsFusionFiltered.csv`, （任意）Cellosaurus 誤同定／コンタミ既知リスト
- **内容**:
  - がん種別の代表融合遺伝子カタログ（例: 肉腫 `EWSR1/FUS::ETS`, `SS18::SSX`, `PAX3/7::FOXO1`；白血病 `BCR::ABL1`, `PML::RARA`；肺がん `EML4::ALK`, `CD74::ROS1`；甲状腺 `RET` 融合；前立腺 `TMPRSS2::ERG` など）と登録組織型を照合。
  - パラログ表記ゆれ（例: `SSX2B`, `SSX4B`）を吸収しつつ、組織型不一致（Lineage Mismatch）と既知融合欠落（Expected Fusion Absent）を区別して出力。
  - Cellosaurus の `RRID` と照合し、既知誤同定株との一致をマーク。

### M-B. Cross-Dataset Annotation & Duplicate Audit（データセット間ドリフト・重複）
- **入力**: DepMap `Model.csv` × GDSC（`fitted_dose_response`）× CTRP（`.rds` / CTD² `v20.meta.per_cell_line.txt`）（※ Sanger Cell Model Passports 専用ローダーは `v0.2` 予定）
- **内容**:
  - `SangerModelID` / `RRID` / 正規化細胞株名で横断紐付け。
  - 同一モデルで組織型・原発/転移ラベルが食い違うケースを検出。
  - `PatientID` 共有株（同一患者由来の複数モデル）を抽出し、統計解析前の重複除去を促す警告を生成。

### M-C. Dose-Response Curve Sanity Audit（用量反応曲線異常検出）
- **入力**: PRISM Secondary（`secondary-screen-dose-response-curve-parameters.csv`）、GDSC2（`fitted_dose_response`）、CTRP v2（`curves_post_qc`）
- **内容**:
  - `slope <= 0`（逆転カーブ）、極端な上下漸近線異常、低 `R²`、用量範囲外 IC50（未到達の擬似有限値）、AUC 異常値（`> 1.5` や負値）を自動集計。
  - 各異常がどの薬剤・スクリーンバッチに集中しているかを定量化し、推奨打ち切り・除外ルール（クリーン化フィルタ提案）を出力。

### M-D. Cohort Overlap & Data Leakage Audit（重複率・リーク監査）
- **入力**: 2 つ以上のスクリーン／コホート（例: PRISM Primary vs Secondary、PRISM vs GDSC2、PRISM vs CTRP v2）
- **内容**:
  - 全がん種・がん種サブタイプ・主要薬剤ごとに **重複株数 / 重複率 / 非重複独立株数** を自動算出。
  - 欠損値定義（例: `auc` が `NaN` の行を除外した実効株数）を統一し、「独立検証」と誤記されるリスクを未然に防止。

## 4. リポジトリ構成・CLI・出力設計

```text
cancer_screen_qc/
├── LICENSE                      # MIT License
├── README.md                    # 使い方・免責・実データ例
├── pyproject.toml               # Python >= 3.11, pandas/numpy/scipy/pydantic/pyyaml
├── config/
│   └── canonical_fusions.yaml   # 全がん種代表融合カタログ（YAML で拡張可能）
├── docs/
│   └── project_plan.md          # 本計画書
├── src/cancer_screen_qc/
│   ├── cli.py                   # `cancer-screen-qc` CLI
│   ├── loaders.py               # DepMap / PRISM / GDSC / CTRP 読み込み・ID正規化
│   ├── audit_lineage_fusion.py  # M-A
│   ├── audit_cross_dataset.py   # M-B
│   ├── audit_curves.py          # M-C
│   ├── audit_overlap.py         # M-D
│   ├── report.py                # Markdown レポート & フォーラム報告ドラフト生成
│   └── __init__.py
└── tests/
    └── ...                      # 各監査モジュールの合成データ単体・E2E テスト
```

### CLI イメージ
```bash
uv run cancer-screen-qc audit \
  --depmap-model data/Model.csv \
  --depmap-fusions data/OmicsFusionFiltered.csv \
  --prism-primary data/Repurposing_Public_24Q2_Extended_Primary_Data_Matrix.csv \
  --prism-secondary data/secondary-screen-dose-response-curve-parameters.csv \
  --gdsc data/GDSC2_fitted_dose_response_27Oct23.xlsx \
  --gdsc data/GDSC1_fitted_dose_response_27Oct23.xlsx \
  --ctrp data/CTRPv2.rds \
  --out results/
```
（`--gdsc` は複数回指定可能、`--ctrp-dir` は `--ctrp` のエイリアスとして利用可能）

### 主な出力
- `qc_lineage_fusion_alerts.csv`
- `qc_cross_dataset_drift.csv`
- `qc_curve_anomalies.csv`
- `qc_cohort_overlap.csv`
- `qc_report.md`（人間が読める要約＋主要ワーニング）
- `qc_summary.json`（CI / 他パイプライン連携用の機械可読サマリー）
- `forum_drafts/*.md`（任意: DepMap / GDSC フォーラムへ報告可能な再現根拠付き Markdown ドラフト）

## 5. 開発ロードマップ（M1〜M4）

| マイルストーン | 内容 | 完了条件 |
| :--- | :--- | :--- |
| **M1: 基盤構築 + Curve Sanity Audit** | `pyproject.toml`, `MIT LICENSE`, `pytest`, GitHub Actions + M-C（PRISM Secondary の `slope <= 0` 逆転カーブ等の汎用検出） | 実データで 2,993 件（`slope <= 0` & 有限 `ic50` & `passed_str_profiling == True`；うち `ic50 > 0` は 2,981 件）を自動再現・テスト全通過 |
| **M2: Lineage & Fusion Concordance Audit** | M-A（`canonical_fusions.yaml` 整備＋肉腫から全がん種へ拡張＋Cellosaurus 既知誤同定照合） | `ACH-001275` (`OSA 1777`) 等の既知不一致を全がん種スキャンで自動検出 |
| **M3: Cross-Dataset Drift & Overlap Audit** | M-B / M-D（DepMap × GDSC × CTRP 横断照合・実効 `auc` 非欠損ベースの重複監査） | `sarcoma_drug_discovery` Phase 3A のデータを使って実地検証完了 |
| **M4: 公開ベンチマーク & コミュニティ貢献** | 全がん種 QC ベンチマークレポート作成・DepMap / GDSC フォーラムへ体系的な QC フィードバック | 公開 GitHub リリース（`v0.1`）＋ 他パイプラインから CLI 連携可能 |

## 6. ライセンス・データ方針・免責
- **ソースコード**: MIT License。
- **元データ非同梱**: `data/` および `results/` は `.gitignore` で除外し、利用者が各公式配布元（DepMap / PRISM / Sanger / NCI CTD² / Cellosaurus）の利用規約に従って取得する。
- **位置づけ**: 公開データセットの品質監査・研究再現性向上ツールであり、医療判断には使用しない。
