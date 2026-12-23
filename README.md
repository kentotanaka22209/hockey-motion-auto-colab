> **移行のお知らせ**
> このリポジトリは統合モノレポ **[HockeyMotion](https://github.com/kentotanaka22209/HockeyMotion)** へ移行しました。
> 本リポジトリおよび旧URLは当面残りますが、同梱の1セルColab版および今後の更新は **[HockeyMotion](https://github.com/kentotanaka22209/HockeyMotion)** をご利用ください（Web PWA: [kentotanaka22209.github.io/HockeyMotion](https://kentotanaka22209.github.io/HockeyMotion/) / iOS `.ipa`: GitHub Releases）。

# Hockey Motion Hub — 全自動解析 & 統合Webポータル（ルートB カスタマイズ強化版）

練習動画を Google Drive の `inputs/` に放り込んで、Colab で **「ランタイム → すべてのセルを実行」** を1回押すだけ。  
**自分・プロ両方の「実写動画＋骨格オーバーレイ」比較動画 (`compare.mp4`)** を自動生成し、さらに **1つの統合ポータルサイト（Hockey Motion Hub）へ自動アップロード** するため、いちいち Drive から HTML をダウンロードして開く手間がゼロになります。

- **統合ポータルサイト（全クリップ一覧・実写比較動画・カスタム診断）**:  
  https://kentotanaka22209.github.io/hockey-motion-auto-colab/
- **Colab で1クリック起動（`run_all.ipynb`）**:  
  [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/kentotanaka22209/hockey-motion-auto-colab/blob/main/run_all.ipynb)
- **スマホ1タップ最速版（ルートA・オフラインPWA）**:  
  https://kentotanaka22209.github.io/hockey-motion-pwa/

---

## 新機能ハイライト

### 1. 自分＆プロ両方とも「実写動画＋骨格オーバーレイ」比較動画
- `MyDrive/HockeyAnalyzer/pro_inputs/` にプロのお手本動画を入れて実行するだけで、セル2が **`templates/pro/<id>.json` とトリミング済み実写動画 `<id>.mp4` をセットで保存** します。
- 以降の自分の練習動画では、**左＝自分の実写＋シアン骨格＆パック軌跡／右＝プロの実写＋オレンジ骨格＆パック軌跡** を DTW 同期した H.264 動画（`compare.mp4`）を自動生成します。

### 2. 高いカスタマイズ性（Colab側 & ポータル側）
- **Colab セル1フォーム（または `user_config.yaml`）**:
  - 比較動画レイアウト: `side_by_side`（2画面実写＋骨格）／ `overlay_on_mine`（自分の実写にプロ骨格を骨盤合わせ重ね描き）／ `triple_view`（自分実写｜骨盤オーバーレイ｜プロ実写の3画面）
  - 書き出し再生速度: `0.25x` / `0.5x` / `1.0x`
  - 骨格カラー・線幅・パック軌跡フレーム数・各レイヤー＆HUD ON/OFF
  - 独自の診断しきい値（目標ルックアップ率・膝角許容差・パック可動域目標比）
- **統合ポータル（Web側リアルタイムカスタム）**:
  - 骨格色・線幅・軌跡長・プロ透明度・角度ラベル・左右反転をリアルタイム変更（自動保存）
  - 目標しきい値スライダーを動かすとその場で差分診断を再計算
  - 比較相手を「内蔵プロ／カスタムプロ／ライブラリ内の過去の自分のクリップ」へ1クリック切替

### 3. ドライブからのHTMLダウンロード廃止（1サイト自動公開）
1. GitHub で Fine-grained Personal Access Token を作成（対象: `hockey-motion-auto-colab`、権限: `Contents: Read and write`）。
2. Colab の左サイドバー **🔑 シークレット** に `GITHUB_TOKEN` として1回だけ登録。
3. 以降、`run_all.ipynb` で **「すべて実行」** を押すだけで、解析完了と同時に `docs/clips/` と `manifest.json` へ自動アップロードされ、約15秒後に **[Hockey Motion Hub](https://kentotanaka22209.github.io/hockey-motion-auto-colab/)** に新しいクリップと `compare.mp4` が反映されます。
   - 動画を非公開のままにしたい場合は、セル1で `PUBLISH_MP4_TO_SITE = False` にすると骨格JSONのみ公開（実写動画はDrive内のみ保存）に切り替えられます。

---

## テスト

```bash
pytest -v
```
