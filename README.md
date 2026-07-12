# pointcloud-similarity-demo — 2つの3D点群の「形の類似度」をFPFH特徴量で数値化するミニ実装

![結果: bunny同士は0.639、bunny vs armadilloは0.487](docs/result.png)

## これは何？

3D点群どうしの形状類似度を計算するデモです。公開データ（Stanford Bunny / Armadillo）を使い、「同じ形（ノイズ+回転あり）」のペアが「別の形」のペアより高いスコアになることを確認します。3次元形状処理に興味がある人向けの、依存最小・1ファイル完結の教材として作りました。

判定基準を手動の閾値（マジックナンバー）で決めず、点群自身の特徴分布から自動で校正するのがポイントです。

## デモ / 使い方

```
python -m venv venv && venv\Scripts\activate   # Windowsの場合
pip install -r requirements.txt
python demo.py
```

初回実行時に公開データ（約12MB）が自動ダウンロードされ、スコアの表示と `docs/result.png` の生成まで行います。Python 3.9〜3.12 で動作します（Open3DがPython 3.13に未対応のため）。

じっくり読みたい人向けに、同じ内容を段階的に実行できる [notebook.ipynb](notebook.ipynb) もあります（`pip install jupyter` が別途必要）。

## 仕組み

```
公開メッシュ → 点群サンプリング(20,000点) → 正規化(位置・スケール)
  → ボクセルダウンサンプリング → 法線推定
  → FPFH特徴量(各点33次元の「局所形状の指紋」)
  → 相互最近傍距離 d と、点群内部の特徴間隔 baseline を計算
  → score = min(1, baseline / d)
```

- **FPFH** (Fast Point Feature Histograms): 各点の周囲で法線どうしの角度関係をヒストグラム化した局所特徴量。局所形状のみを見るため、点群全体の回転・欠損に対して頑健
- **スコアの意味**: 2つの点群間の特徴距離が、点群内部の特徴どうしの距離と同程度なら「区別がつかない＝よく似ている」でスコア≈1。離れるほど0に近づく。基準がデータ自身から決まるため、調整パラメータなし

## 技術スタック

- Python 3.9–3.12 / Open3D / NumPy / Matplotlib

## ライセンス

MIT
