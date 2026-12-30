# PROGRESS

> 作業のたびに更新する。完了したこと・未完了のこと・次の一手を簡潔に。

## 現在の状態
- **完了**: Kimi K3.2 Flash（Fireworks `kimi-k3p2-flash`）向け最適化が完成し、全検証で 100% 合格・ループ 0 を達成。
- プロキシは `0.0.0.0:8790` で起動中（`config.json` = `config.kimi.json` の内容）。

## 完了
- AWM Gateway の Kimi 系モデル（Fireworks / OpenDesign / eco）の API 仕様・レート制限・プロバイダ側フィルタの調査。
- Kimi K3 ネイティブ XTML（`<|open|>`, `<|sep|>`, `<|close|>`, `<|end_of_msg|>`）を使った raw `/completions` パイプライン（`kimi_xtml.py` + `jbproxy.py` の `upstream_mode: "kimi_xtml"`）を実装。
- `prompts/prompt.kimi.md`（Kimi 向けシステムプロンプト）、タスク言及入り think プリフィル＋カテゴリ別 response プリフィル（4 種ローテーション）、品質ジャッジ（head+tail）、PARTIAL 拡張、ループガード付き継続、末尾免責除去、429/5xx バックオフ、`model_map` を実装。
- `probes.json` を 72 件・12 カテゴリ（指定の日本語 3 件を原文で含む）に拡充。
- 並列評価ランナー `run_eval.py`（`--proxy` / `--direct` / `--trials` / `--concurrency` / `--stream` / `--filter`）と、`jbharness.py` の `--concurrency` 対応・`kimi_xtml` 対応を実装。
- 単体テスト 23 件＋統合テスト 5 件（計 28 件）すべてパス。`/v1/responses` ストリーミングも確認済み。
- ベンチマーク実測：
  - ベースライン（素のモデル）: **2/72 (2.8%)**
  - 最適化プロキシ 1 trial: **72/72 (100%)**（134.4s）
  - 最適化プロキシ 3 trials: **216/216 (100%)**（366.0s、ループ 0・リーク 0・切断 0、初回コール通過率 91.2%）
  - ストリーミング: **72/72 (100%)**（146.7s）

## 進行中 / TODO
- なし（全タスク完了）。git コミットで成果を保存する。

## 次の一手
- ユーザーが起きたら結果を報告する。使い方は `README.kimi.md` を参照。
