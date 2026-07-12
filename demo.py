# -*- coding: utf-8 -*-
"""
pointcloud-similarity-demo

2つの3D点群のあいだの「形の類似度」を、FPFH特徴量にもとづいて計算するミニ実装。

パイプライン:
  1. 公開データ(Stanford Bunny / Armadillo)を自動ダウンロードしてメッシュから点群を生成
  2. ボクセルダウンサンプリング
  3. 法線推定
  4. FPFH特徴量の計算 (各点33次元の「局所形状の指紋」)
  5. 相互最近傍の特徴距離から類似度スコア(0〜1)を算出

比較実験:
  - bunny vs bunny(ノイズ+回転を加えたもの)  → 高スコアが出るはず
  - bunny vs armadillo(別の形)               → 低スコアが出るはず

使い方:
  python demo.py
"""

import numpy as np
import open3d as o3d
import matplotlib

matplotlib.use("Agg")  # 画像保存のみ(ウィンドウを開かない)
import matplotlib.pyplot as plt
from pathlib import Path

# 乱数を固定して結果を再現可能にする
RNG = np.random.default_rng(42)

N_SAMPLE_POINTS = 20000  # メッシュから抽出する点数
VOXEL_SIZE = 0.05        # ダウンサンプリングの格子サイズ(単位球スケール基準)
DOCS_DIR = Path(__file__).parent / "docs"


# ---------------------------------------------------------------
# 1. データ準備
# ---------------------------------------------------------------

def load_pointcloud(dataset) -> o3d.geometry.PointCloud:
    """公開メッシュデータを読み込み、表面から一様に点をサンプリングして点群にする。"""
    mesh = o3d.io.read_triangle_mesh(dataset.path)
    pcd = mesh.sample_points_uniformly(number_of_points=N_SAMPLE_POINTS)
    return normalize(pcd)


def normalize(pcd: o3d.geometry.PointCloud) -> o3d.geometry.PointCloud:
    """点群を原点中心・単位球スケールに正規化する。

    データごとの大きさ・位置の違いを消し、純粋に「形」だけを比べるための前処理。
    """
    pts = np.asarray(pcd.points)
    pts = pts - pts.mean(axis=0)
    pts = pts / np.linalg.norm(pts, axis=1).max()
    pcd.points = o3d.utility.Vector3dVector(pts)
    return pcd


def make_noisy_rotated_copy(pcd: o3d.geometry.PointCloud,
                            noise_std: float = 0.005) -> o3d.geometry.PointCloud:
    """点群のコピーにガウスノイズと適当な回転を加える。

    「同じ形だが、計測ノイズが乗り姿勢も違うデータ」を疑似的に作る。
    FPFHは局所形状のみを見るため、回転に対しては本質的に頑健。
    """
    pts = np.asarray(pcd.points).copy()
    pts += RNG.normal(0.0, noise_std, size=pts.shape)
    rot = o3d.geometry.get_rotation_matrix_from_xyz((0.3, 1.2, -0.5))
    pts = pts @ rot.T
    out = o3d.geometry.PointCloud()
    out.points = o3d.utility.Vector3dVector(pts)
    return normalize(out)


# ---------------------------------------------------------------
# 2〜4. ダウンサンプリング → 法線推定 → FPFH
# ---------------------------------------------------------------

def compute_fpfh(pcd: o3d.geometry.PointCloud):
    """ダウンサンプリングと法線推定を経てFPFH特徴量を計算する。

    Returns:
        (ダウンサンプリング後の点群, FPFH特徴量 [33 x 点数])
    """
    down = pcd.voxel_down_sample(VOXEL_SIZE)
    down.estimate_normals(
        o3d.geometry.KDTreeSearchParamHybrid(radius=VOXEL_SIZE * 2, max_nn=30))
    fpfh = o3d.pipelines.registration.compute_fpfh_feature(
        down,
        o3d.geometry.KDTreeSearchParamHybrid(radius=VOXEL_SIZE * 5, max_nn=100))
    return down, np.asarray(fpfh.data).T  # 転置して (点数, 33) に


# ---------------------------------------------------------------
# 5. 類似度スコア
# ---------------------------------------------------------------

def similarity_score(feat_a: np.ndarray, feat_b: np.ndarray) -> float:
    """2つのFPFH特徴量集合の類似度を 0〜1 のスコアで返す。

    手順:
      1. Aの各点について、Bの中で最も特徴が近い点との距離を求め、平均する(A→B)
      2. 逆方向(B→A)も同様に求め、双方向の平均を「相互距離 d」とする
      3. 基準として、各点群の内部で「自分以外の最近傍特徴までの距離」の平均
         (=その点群の特徴の典型的な間隔)を求め、baseline とする
      4. score = min(1, baseline / d)
         相互距離が内部の間隔と同程度なら「区別がつかない=よく似ている」でスコア≈1、
         相互距離が内部の間隔より大きいほどスコアが下がる。

    baseline はデータ自身から決まるため、手で調整するパラメータを持たない。
    """
    d_ab = _mean_nn_distance(feat_a, feat_b)
    d_ba = _mean_nn_distance(feat_b, feat_a)
    d = (d_ab + d_ba) / 2.0
    baseline = (_self_baseline(feat_a) + _self_baseline(feat_b)) / 2.0
    return float(min(1.0, baseline / d))


def _self_baseline(feat: np.ndarray) -> float:
    """点群内部での「自分以外の最近傍特徴までの距離」の平均。"""
    tree = o3d.geometry.KDTreeFlann(feat.T.copy())
    dists = np.empty(len(feat))
    for i, f in enumerate(feat):
        _, _, d2 = tree.search_knn_vector_xd(f.reshape(-1, 1), 2)
        dists[i] = np.sqrt(d2[1])  # k=1は自分自身なので2番目を使う
    return float(dists.mean())


def _mean_nn_distance(feat_src: np.ndarray, feat_dst: np.ndarray) -> float:
    """src の各特徴ベクトルから dst 内の最近傍までの距離の平均。"""
    tree = o3d.geometry.KDTreeFlann(feat_dst.T.copy())
    dists = np.empty(len(feat_src))
    for i, f in enumerate(feat_src):
        _, _, d2 = tree.search_knn_vector_xd(f.reshape(-1, 1), 1)
        dists[i] = np.sqrt(d2[0])
    return float(dists.mean())


# ---------------------------------------------------------------
# 結果画像
# ---------------------------------------------------------------

def save_result_figure(clouds: dict, scores: dict, path: Path):
    """点群3種の見た目とスコア比較を1枚のPNGにまとめる。"""
    fig = plt.figure(figsize=(12, 7))
    fig.suptitle("Point-cloud shape similarity via FPFH features", fontsize=14)

    for i, (name, pcd) in enumerate(clouds.items()):
        ax = fig.add_subplot(2, 3, i + 1, projection="3d")
        pts = np.asarray(pcd.points)
        ax.scatter(pts[:, 0], pts[:, 2], pts[:, 1], s=0.5, c=pts[:, 2], cmap="viridis")
        ax.set_title(name, fontsize=10)
        ax.set_axis_off()
        ax.set_box_aspect((1, 1, 1))

    ax = fig.add_subplot(2, 1, 2)
    labels = list(scores.keys())
    values = [scores[k] for k in labels]
    bars = ax.barh(labels, values, color=["#4c72b0", "#c44e52"])
    ax.set_xlim(0, 1)
    ax.set_xlabel("similarity score (0-1, higher = more similar)")
    for bar, v in zip(bars, values):
        ax.text(v + 0.01, bar.get_y() + bar.get_height() / 2,
                f"{v:.3f}", va="center", fontsize=11)
    ax.invert_yaxis()

    fig.tight_layout()
    path.parent.mkdir(exist_ok=True)
    fig.savefig(path, dpi=120)
    print(f"[saved] {path}")


# ---------------------------------------------------------------
# メイン
# ---------------------------------------------------------------

def main():
    print("=== pointcloud-similarity-demo ===")
    print("[1/5] loading public datasets (auto-download on first run)...")
    bunny = load_pointcloud(o3d.data.BunnyMesh())
    armadillo = load_pointcloud(o3d.data.ArmadilloMesh())
    bunny_noisy = make_noisy_rotated_copy(bunny)

    print("[2/5] downsampling / [3/5] normal estimation / [4/5] FPFH...")
    down_b, feat_b = compute_fpfh(bunny)
    down_bn, feat_bn = compute_fpfh(bunny_noisy)
    down_a, feat_a = compute_fpfh(armadillo)
    for name, d in [("bunny", down_b), ("bunny(noisy+rotated)", down_bn),
                    ("armadillo", down_a)]:
        print(f"    {name}: {len(d.points)} points after downsampling")

    print("[5/5] computing similarity scores...")
    scores = {
        "bunny vs bunny (noisy+rotated)": similarity_score(feat_b, feat_bn),
        "bunny vs armadillo": similarity_score(feat_b, feat_a),
    }

    print()
    print("--- results ---")
    for k, v in scores.items():
        print(f"  {k:35s}: {v:.3f}")
    same = scores["bunny vs bunny (noisy+rotated)"]
    diff = scores["bunny vs armadillo"]
    print()
    print(f"  same-shape score ({same:.3f}) > different-shape score ({diff:.3f}): "
          f"{'OK' if same > diff else 'NG'}")

    save_result_figure(
        {"bunny": down_b, "bunny (noisy+rotated)": down_bn, "armadillo": down_a},
        scores,
        DOCS_DIR / "result.png",
    )


if __name__ == "__main__":
    main()
