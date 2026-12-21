# Hockey Motion Auto-Colab — 「放置・1クリック」全自動版（ルートB）

練習動画を Google Drive の `inputs/` に放り込んで、Colab で **「ランタイム → すべてのセルを実行」** を1回押すだけ。  
手動トリミング・5点クリック・種目入力・ビューアへのD&Dをすべて廃止し、スマホで即再生できる **`compare.mp4`** とデータ埋め込み済みの **`report.html`** を全自動生成します。

- **Colab で1クリック起動 (`run_all.ipynb`)**:  
  [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/kentotanaka22209/hockey-motion-auto-colab/blob/main/run_all.ipynb)
- **自動生成レポート (`report.html`) のライブサンプル**:  
  https://kentotanaka22209.github.io/hockey-motion-auto-colab/
- **スマホ1タップ最速版（ルートA・オフラインPWA）**:  
  https://kentotanaka22209.github.io/hockey-motion-pwa/

---

## ユーザー操作フロー（2ステップ完結）

1. **Google Drive に動画を入れる**: `MyDrive/HockeyAnalyzer/inputs/` に自分の練習動画（複数本OK）をアップロード。
   - 種目を固定したい場合だけ `inputs/skating/` または `inputs/handling/` サブフォルダへ入れます（直下なら完全自動判定）。
   - プロの参考動画を追加したい場合は `pro_inputs/` に入れるだけで自動テンプレート化されます。
2. **Colab で「すべて実行」を押して放置**: [run_all.ipynb を Colab で開く](https://colab.research.google.com/github/kentotanaka22209/hockey-motion-auto-colab/blob/main/run_all.ipynb) → ランタイムを **T4 GPU** にして **「ランタイム → すべてのセルを実行」**。
3. **完成物を確認**: `MyDrive/HockeyAnalyzer/outputs/<クリップ名>/` に以下が自動生成されます：
   - `compare.mp4`: 左＝自分／右＝プロのDTW同期比較動画（H.264 / iPhone・iPad即再生対応）
   - `report.html`: 骨格オーバーレイ・時系列波形グラフ・差分ジャンプが全部入った単体HTML
   - `data.json`: ルートA（PWA）とも共通の解析JSONデータ

---

## 6つの全自動モジュール

1. **アクティブ区間自動トリミング** ([`src/auto_trim.py`](src/auto_trim.py)): 骨盤・両手首の移動速度から待機時間をカットし、前後0.5秒マージン付きで切り出し（最大20秒）。
2. **アングル・利き手・種目の自動判定** ([`src/auto_classifier.py`](src/auto_classifier.py)): 肩幅比で正面／横、手首高さで左右利き手（自動反転）を判定。サブフォルダ指定があれば優先。
3. **スティック＆パック自動初期点ロック** ([`src/auto_locker.py`](src/auto_locker.py)): 手首ベクトル＋OpenCV LSD/Hough直線検出でスティック4点、3フレーム差分＋HSV色スコア（緑ビスケット／橙ボール／氷上黒パック）でパックを自動ロックして CoTracker3 へ投入。失敗時は `needs_manual_fix` フラグ付きで骨格比較のみ完走し、セル4で後から手動救済可能。
4. **最適プロテンプレート自動マッチング & DTW同期** ([`src/comparator.py`](src/comparator.py)): `(種目, アングル)` に一致するお手本を自動選択（`pro_inputs/` で登録したカスタムプロを優先）。
5. **中断耐性バッチ制御** ([`src/batch_runner.py`](src/batch_runner.py)): 1本完了ごとにキャッシュ保存＆ `inputs/` → `done/` へ自動移動。途中切断しても再実行で残りから再開。
6. **成果物自動パッケージング** ([`src/video_renderer.py`](src/video_renderer.py) / [`src/report_builder.py`](src/report_builder.py)): `compare.mp4` と `report.html` を自動生成。

---

## テスト

```bash
pytest -v
```
