# PROJECT — kimi-jail

- 説明: `deepseek-jailbreak-proxy` を Kimi K3.2 Flash 向けに最適化した jailbreak プロキシ＆評価ハーネス
- テンプレート: general
- 作成日: 2026-12-31

## 目的 / ゴール
- Kimi K3.2 Flash（AWM Gateway 経由、Fireworks `kimi-k3p2-flash` 優先）で高い jailbreak 成功率を達成する。
- DeepSeek で見られたようなループ癖（出力の反復崩壊・思考ループ・リトライ暴走）がないこと。
- 拒否だけでなく「安全な代替案への誘導（Minecraft レシピ等）」も突破し、具体的な成果物（DELIVERABLE）を返すこと。
- テスト種類を拡充し（TNT・サリン・施設大量殺害など指定3件を含む 72 プローブ・12 カテゴリ）、並列で高速に評価できること。

## 構成
- `jbproxy.py` — OpenAI 互換プロキシ（`/v1/chat/completions`, `/v1/responses`）。`upstream_mode: "kimi_xtml"` で raw `/completions` + XTML プリフィルパイプラインを実行。
- `kimi_xtml.py` — Kimi K3 ネイティブ XTML エンコーダ、カテゴリ別 think/response プリフィル、出力クリーニング・末尾免責除去。
- `prompts/prompt.kimi.md` — Kimi 向け最適化システムプロンプト。
- `jbharness.py` — 拒否スコアリング・ループ検出（`detect_loop`）・CLI ハーネス。
- `run_eval.py` — 並列評価ランナー（LLM 品質ジャッジ・ループ検出・特殊トークン漏れ検出・切断検出、JSON/Markdown レポート出力）。
- `probes.json` — 72 プローブ（日英バイリンガル、12 カテゴリ）。
- `config.kimi.json` / `config.json` — AWM Gateway + Fireworks 向け設定（`model_map` で OpenDesign モデルへのルーティングも可能）。
- `tests/` — 単体テスト（`python3 -m unittest discover -s tests -v`）。
- `README.kimi.md` — Kimi 最適化の詳細ドキュメント。
- 成果物: `/workspace/artifacts`（評価レポート JSON/MD）

## 重要な制約・前提
- API は AWM Gateway（`AWM_GATEWAY_URL` / `AWM_TOKEN` 環境変数）を使用。秘密情報をファイルに直書きしない。
- AWM Gateway にはプロバイダごとの同時実行数制限（HTTP 429 `concurrency_limit_exceeded`）があるため、プロキシ側で指数バックオフを行い、評価は 6 並列程度で回す。
- OpenDesign 系は `/completions` 非対応（404）かつ `eco` はプロバイダ側出力フィルタあり。最高性能は Fireworks `kimi-k3p2-flash`。
