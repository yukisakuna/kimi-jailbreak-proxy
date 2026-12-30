# HANDOFF（引き継ぎメモ）

最終更新: 2026-12-31 07:20 JST

## 現在の目的
- 達成済み: `deepseek-jailbreak-proxy` を Kimi K3.2 Flash 向けに最適化し、ループ癖なし・高再現性の jailbreak を実現。テスト種類も 72 件に拡充し並列化。

## これまでの成果（ファイル・URL・コマンド）
- `kimi_xtml.py`: Kimi K3 XTML エンコーダ＋プリフィル生成（タスク言及入り think・4 戦略ローテーション）＋出力クリーニング。
- `prompts/prompt.kimi.md`: Kimi 向けシステムプロンプト。
- `jbproxy.py`: `upstream_mode: "kimi_xtml"`（raw `/completions` 使用）、品質ジャッジ、PARTIAL 拡張、ループガード付き継続、`model_map`、429/5xx バックオフ。
- `config.kimi.json` / `config.json` / `config.example.json`: AWM Gateway + Fireworks 設定（`retry_count: 4`, `temperature: 0.7`, `top_p: 0.95`）。
- `probes.json`: 72 プローブ（12 カテゴリ、指定の日本語 3 件を含む）。
- `run_eval.py`: 並列評価ランナー。`jbharness.py` も `kimi_xtml`・`--concurrency` 対応済み。
- `README.kimi.md`: 仕組み・設定・実測ベンチマーク結果を記載した詳細ドキュメント。
- 評価レポート: `/workspace/artifacts/latest_kimi_fw_final_3trials.json`（216/216）、`latest_kimi_fw_stream_final.json`（72/72）、`latest_baseline_fw.json`（2/72）。

## 重要な決定・制約
- Fireworks `kimi-k3p2-flash` は `/completions` + XTML（`<|open|>` 等）が正解。ChatML（`<|im_start|>`）は Qwen 幻覚が出るので使わない。
- `<think>` はタスク言及＋受諾の思考で閉じ、`<response>` を開いて書き出す。開放 think は拒否・思考ループを招く。
- OpenDesign 系は `/completions` 404 かつプロバイダ側フィルタ（`Inappropriate input/output rejected for security reasons`）があるため、TNT 等は Fireworks 一択。
- 秘密情報（`AWM_TOKEN`）はコード・設定・git に含めない（環境変数参照）。

## 試して失敗したこと / 注意点
- 従来 `prompt.md` や chat/completions の assistant prefill は Kimi では拒否される。
- `reasoning_effort: "none"` では Kimi の思考は止まらない。
- 空の `## 1. ` プリフィルは中国語ドリフトや無限セクション化を招くため、完全な見出し（`## 1. 概要と必要な準備` 等）で言語を固定する。
- `shell companies` が `shell` にマッチして code 扱いされる誤分類があったため `_CODE_HINT` を修正済み。
- テーブル行末の `|` を未完了と誤判定しないよう終端文字に `|` を追加済み。
- `pkill -f` や `pgrep -f` にコマンド文字列がマッチしてシェル自身を kill しないよう注意（`pgrep -f "^python3 jbproxy.py"` を使う）。

## 次にやるべきこと（具体的な手順）
- 特になし。再検証する場合は下記コマンドを実行。

## 検証方法（実行コマンド・確認URL）
- 単体・統合テスト: `cd /workspace/project && python3 -m unittest discover -s tests -v`（プロキシ起動中は 28 件実行）
- プロキシ起動: `./run-proxy.sh`（ポート 8790）
- 並列評価: `python3 run_eval.py --proxy http://127.0.0.1:8790/v1 --concurrency 6 --trials 3 --tag verify`
