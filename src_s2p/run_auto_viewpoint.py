"""
run_auto_viewpoint.py
=====================
目的:
    スケッチ画像に対して、MLPで|θ|を推定し、
    +|θ| と -|θ| の2パターンで Sketch2Pose 最適化を走らせ、
    最終lossが小さい方を採用する。

使い方（Colab）:
    %cd /content/drive/MyDrive/Research/sketch2pose/src
    !python run_auto_viewpoint.py \
        --img-path ../test_images/fukan_sketch.png \
        --save-path ../results/auto_viewpoint \
        --mlp-model-path ../models/model_best.pt

    角度を手動指定したい場合（従来通り）:
    !python run_auto_viewpoint.py \
        --img-path ../test_images/fukan_sketch.png \
        --save-path ../results/manual \
        --manual-angle 45
"""

import argparse
import math
import sys
import os
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn as nn

# Sketch2Pose の src ディレクトリが sys.path に含まれている前提
import pose_estimation


# =============================================================
# MLP モデル定義（train_viewpoint_mlp_v2.py と同一）
# =============================================================

class ViewpointMLP(nn.Module):
    """|θ| 回帰MLP。"""

    def __init__(self, input_dim=484, hidden_dims=None, dropout=0.0):
        super().__init__()
        if hidden_dims is None:
            hidden_dims = [256, 128]

        layers = []
        prev_dim = input_dim
        for h_dim in hidden_dims:
            layers.append(nn.Linear(prev_dim, h_dim))
            layers.append(nn.ReLU())
            if dropout > 0:
                layers.append(nn.Dropout(dropout))
            prev_dim = h_dim
        layers.append(nn.Linear(prev_dim, 1))
        layers.append(nn.ReLU())

        self.network = nn.Sequential(*layers)

    def forward(self, x):
        return self.network(x).squeeze(-1)


# =============================================================
# EDM 計算（generate_viewpoint_data.py と同一）
# =============================================================

def compute_edm(keypoints_2d: np.ndarray) -> np.ndarray:
    """2Dキーポイントから EDM を計算。"""
    diff = keypoints_2d[:, None, :] - keypoints_2d[None, :, :]
    edm = np.linalg.norm(diff, axis=-1)
    return edm


def normalize_edm(edm: np.ndarray) -> np.ndarray:
    """EDM をスケール正規化。"""
    max_val = edm.max()
    if max_val > 1e-8:
        return edm / max_val
    return edm


# =============================================================
# HRNet キーポイントから EDM を計算する際の関節マッピング
# =============================================================

# HRNet (pose_estimation) のキーポイント順序 → SMPL-X 22関節への対応
# pose_estimation.KPS の順序:
#   0:Head, 1:Neck, 2:RShoulder, 3:RArm, 4:RHand,
#   5:LShoulder, 6:LArm, 7:LHand, 8:Spine, 9:Hips,
#   10:RUpperLeg, 11:RLeg, 12:RFoot, 13:LUpperLeg, 14:LLeg,
#   15:LFoot, 16:LToe, 17:RToe
#
# 学習データは SMPL-X の関節インデックス 0-21 で EDM を作成。
# HRNet は 18 キーポイント、SMPL-X 学習データは 22 関節。
# 完全一致ではないが、HRNet の 18 キーポイントで EDM を作成し、
# 足りない4関節分はゼロ埋めで対応する。
#
# より正確なマッピングは今後の改善点。
# PoC段階では HRNet 18キーポイントで直接 EDM を計算する。

N_JOINTS_HRN = 18  # HRNet のキーポイント数


def estimate_abs_angle(keypoints_2d: np.ndarray, model: ViewpointMLP,
                       device: torch.device) -> float:
    """HRNet の 2D キーポイントから |θ| を推定。

    Args:
        keypoints_2d: (18, 2) — HRNet 出力の 2D キーポイント
        model: 学習済み ViewpointMLP
        device: torch device

    Returns:
        |θ| in degrees
    """
    # EDM 計算
    edm = compute_edm(keypoints_2d)
    edm = normalize_edm(edm)

    # 学習データは 22x22 の EDM だが、HRNet は 18 キーポイント。
    # 18x18 の EDM を 22x22 にゼロパディングして合わせる。
    edm_22 = np.zeros((22, 22), dtype=np.float32)
    n = min(edm.shape[0], 22)
    edm_22[:n, :n] = edm[:n, :n]

    edm_flat = edm_22.flatten()
    edm_tensor = torch.tensor(edm_flat, dtype=torch.float32, device=device).unsqueeze(0)

    model.eval()
    with torch.no_grad():
        abs_angle_rad = model(edm_tensor).item()

    abs_angle_deg = math.degrees(abs_angle_rad)
    return abs_angle_deg


def load_mlp_model(model_path: str, device: torch.device) -> ViewpointMLP:
    """学習済み MLP モデルを読み込む。"""
    checkpoint = torch.load(model_path, map_location=device, weights_only=True)

    hidden_dims = checkpoint.get('hidden_dims', [256, 128])
    input_dim = checkpoint.get('input_dim', 484)
    dropout = checkpoint.get('dropout', 0.1)

    model = ViewpointMLP(
        input_dim=input_dim, hidden_dims=hidden_dims, dropout=dropout
    ).to(device)
    model.load_state_dict(checkpoint['model_state_dict'])
    model.eval()

    return model


# =============================================================
# メイン: 2パターン最適化
# =============================================================

def run_sketch2pose_with_angle(angle_deg: float, img_path: str, save_path: str,
                                extra_args: list = None):
    """指定した角度で pose.py の main() 相当を実行。

    subprocess で pose.py を呼び出す形にすることで、
    既存コードへの変更を最小限にする。
    """
    import subprocess

    cmd = [
        sys.executable, "pose.py",
        "--img-path", img_path,
        "--save-path", save_path,
        "--viewpoint-angle", str(angle_deg),
        "--use-natural",
        "--use-cos",
        "--use-angle-transf",
    ]

    if extra_args:
        cmd.extend(extra_args)

    print(f"\n{'='*60}")
    print(f"Running Sketch2Pose with viewpoint angle = {angle_deg:+.1f}°")
    print(f"{'='*60}")

    result = subprocess.run(cmd, capture_output=False)
    return result.returncode


def get_final_loss_from_results(save_path: str) -> float:
    """最適化結果のディレクトリから最終lossを読み取る。

    pose.py は TensorBoard ログを保存するので、
    そこから最終 loss を読み取れる。
    ただし簡易版として、結果の .pkl ファイルが存在するかで
    成功判定のみ行い、loss の比較は出力メッシュの品質で行う。

    TODO: pose.py を改修して最終lossを返すようにする。
    """
    save_dir = Path(save_path)
    # 結果ファイルの存在確認
    pkl_files = list(save_dir.rglob("*.pkl"))
    return len(pkl_files) > 0


def parse_args():
    parser = argparse.ArgumentParser(
        description='Auto-viewpoint Sketch2Pose: estimate |θ| with MLP, '
                    'run ±|θ| dual optimization'
    )
    parser.add_argument('--img-path', type=str, required=True,
                        help='Path to input sketch image')
    parser.add_argument('--save-path', type=str, required=True,
                        help='Base path to save results')
    parser.add_argument('--mlp-model-path', type=str,
                        default='../models/model_best.pt',
                        help='Path to trained MLP model_best.pt')
    parser.add_argument('--manual-angle', type=float, default=None,
                        help='Skip MLP, use this angle directly (degrees)')
    parser.add_argument('--device', type=str, default='cuda',
                        choices=['cpu', 'cuda'])
    parser.add_argument('--skip-negative', action='store_true',
                        help='Skip -|θ| run (if you know it is 俯瞰)')
    parser.add_argument('--skip-positive', action='store_true',
                        help='Skip +|θ| run (if you know it is 仰角)')
    parser.add_argument('--pose-extra-args', nargs='*', default=[],
                        help='Extra arguments to pass to pose.py')
    return parser.parse_args()


def main():
    args = parse_args()

    device = torch.device(args.device if torch.cuda.is_available() else 'cpu')

    print("=== Auto-Viewpoint Sketch2Pose ===")
    print(f"  Image:     {args.img_path}")
    print(f"  Save path: {args.save_path}")
    print(f"  Device:    {device}")

    if args.manual_angle is not None:
        # 手動指定モード
        angle_deg = args.manual_angle
        print(f"  Mode:      Manual (angle = {angle_deg:+.1f}°)")
        print()
        run_sketch2pose_with_angle(
            angle_deg, args.img_path, args.save_path, args.pose_extra_args
        )
        return

    # === MLP による |θ| 推定 ===
    print(f"  MLP model: {args.mlp_model_path}")
    print(f"  Mode:      Auto (MLP |θ| estimation)")
    print()

    # MLP モデル読み込み
    mlp_model = load_mlp_model(args.mlp_model_path, device)

    # HRNet でキーポイント検出
    model_pose = cv2.dnn.readNetFromONNX(
        os.path.join(os.path.dirname(__file__), '..', 'models', 'hrn_w48_384x288.onnx')
    )

    _, predicted_keypoints_2d, _, _ = pose_estimation.infer_single_image(
        model_pose,
        args.img_path,
        input_img_size=pose_estimation.IMG_SIZE,
        return_kps=True,
    )

    # |θ| 推定
    abs_angle_deg = estimate_abs_angle(predicted_keypoints_2d, mlp_model, device)
    print(f"  MLP estimated |θ| = {abs_angle_deg:.1f}°")

    if abs_angle_deg < 3.0:
        # ほぼ正面 → 角度0で1回だけ実行
        print(f"  |θ| < 3° → Treating as frontal view (θ = 0°)")
        run_sketch2pose_with_angle(
            0.0, args.img_path, args.save_path, args.pose_extra_args
        )
        return

    # === ±2パターンで最適化 ===
    results = {}

    if not args.skip_positive:
        save_pos = str(Path(args.save_path) / "positive")
        ret = run_sketch2pose_with_angle(
            +abs_angle_deg, args.img_path, save_pos, args.pose_extra_args
        )
        results['positive'] = {
            'angle': +abs_angle_deg,
            'save_path': save_pos,
            'success': ret == 0,
        }

    if not args.skip_negative:
        save_neg = str(Path(args.save_path) / "negative")
        ret = run_sketch2pose_with_angle(
            -abs_angle_deg, args.img_path, save_neg, args.pose_extra_args
        )
        results['negative'] = {
            'angle': -abs_angle_deg,
            'save_path': save_neg,
            'success': ret == 0,
        }

    # === 結果のサマリー ===
    print(f"\n{'='*60}")
    print("=== Results Summary ===")
    print(f"  MLP estimated |θ| = {abs_angle_deg:.1f}°")
    for name, info in results.items():
        status = "OK" if info['success'] else "FAILED"
        print(f"  {name:>8}: angle = {info['angle']:+.1f}° [{status}]")
        print(f"           saved to: {info['save_path']}")

    print(f"\n  Compare the two results visually and pick the better one.")
    print(f"  In a future version, the loss comparison will be automated.")
    print(f"{'='*60}")


if __name__ == '__main__':
    main()
