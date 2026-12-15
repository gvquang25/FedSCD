#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Công cụ trực quan hóa và so sánh phân bố đặc trưng & sự kéo Prototype (t-SNE)
giữa thuật toán đề xuất FedSCD và toàn bộ 8 baseline algorithms trong hệ thống:
  1. FedSCD  (Ours)
  2. FedTGP  (Trainable Global Prototypes)
  3. FedSA   (Semantic Anchors)
  4. FedPLVM (Prototype Latent Variable Model)
  5. FedImpro (Feature Synthesis)
  6. FedCOF  (Covariances for Free)
  7. Fed3R   (Ridge Regression Classifier)
  8. FedORGP (Orthogonal Global Prototypes)
  9. FedGMKD (Group Mutual Knowledge Distillation)

Chức năng:
  - Ghép các đồ thị t-SNE của từng thuật toán thành lưới so sánh trực quan (3x3 grid).
  - Trích xuất và biểu diễn biểu đồ cột Silhouette Score để chứng minh định lượng tính vượt trội của FedSCD.
  - Hỗ trợ chạy trực tiếp từng thuật toán hoặc toàn bộ thuật toán với tham số --plot_tsne.
"""

import os
import re
import sys
import glob
import argparse
import subprocess
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image

# Cấu hình UTF-8 cho Windows console
if hasattr(sys.stdout, 'reconfigure'):
    sys.stdout.reconfigure(encoding='utf-8')
if hasattr(sys.stderr, 'reconfigure'):
    sys.stderr.reconfigure(encoding='utf-8')

ALL_ALGORITHMS = [
    "FedSCD",
    "FedSCD-Avg",
    "FedAvg",
    "FedImpro",
    "FedGMKD",
    "GGEUR",
    "FedCDWA",
    "FedTGP",
    "FedSA",
    "FedPLVM",
    "FedCOF",
    "Fed3R",
    "FedORGP",
]

ALGO_DIR_MAPPING = {
    "FedSCD": "./tsne_resultsscd",
    "FedSCD-Avg": "./tsne_results_fedscd-avg",
    "FedAvg": "./tsne_results_fedavg",
    "FedImpro": "./tsne_results_fedimpro",
    "FedGMKD": "./tsne_results_fedgmkd",
    "GGEUR": "./tsne_results_ggeur",
    "FedCDWA": "./tsne_results_fedcdwa",
    "FedTGP": "./tsne_results_fedtgp",
    "FedSA": "./tsne_results_fedsa",
    "FedPLVM": "./tsne_results_fedplvm",
    "FedCOF": "./tsne_results_fedcof",
    "Fed3R": "./tsne_results_fed3r",
    "FedORGP": "./tsne_results_fedorgp",
}


def find_latest_image_for_algo(algo, client_id=0, target_round=None):
    """
    Tìm file t-SNE (.png hoặc .npz) mới nhất hoặc theo round cụ thể cho thuật toán.
    """
    folder = ALGO_DIR_MAPPING.get(algo, f"./tsne_results_{algo.lower()}")
    if not os.path.exists(folder):
        return None, None

    matched_files = []
    for ext in ("png", "npz"):
        pattern = os.path.join(folder, f"client_{client_id}_round_*_tsne.{ext}")
        matched_files.extend(glob.glob(pattern))
    if not matched_files:
        return None, None

    # Trích xuất số round từ tên file (ưu tiên .png nếu cùng round có cả .png và .npz)
    by_round = {}
    for f in matched_files:
        m = re.search(r"client_\d+_round_(\d+)_tsne\.(png|npz)$", f)
        if m:
            r = int(m.group(1))
            ext = m.group(2)
            if r not in by_round or ext == "png":
                by_round[r] = f

    if not by_round:
        return None, None

    sorted_rounds = sorted(by_round.keys())
    if target_round is not None and target_round in by_round:
        return target_round, by_round[target_round]

    last_r = sorted_rounds[-1]
    return last_r, by_round[last_r]


def extract_silhouette_from_image_title(image_path):
    """
    Đọc OCR đơn giản hoặc kiểm tra xem có metadata silhouette score không,
    nếu không có thì trả về None.
    """
    # Ta cũng có thể đọc từ log nếu cần, tạm thời parse từ tên nếu có
    return None


def _render_npz_on_axis(ax, npz_path):
    """Render scatter + prototype anchors directly from a saved .npz t-SNE file."""
    data = np.load(npz_path, allow_pickle=True)
    sample_emb = data["sample_emb"]
    sample_labels = data["sample_labels"]
    proto_emb = data["proto_emb"] if "proto_emb" in data.files else np.empty((0, 2))
    proto_classes = data["proto_classes"] if "proto_classes" in data.files else np.array([])

    n_classes = max(1, len(np.unique(sample_labels)))
    cmap = "tab10" if n_classes <= 10 else ("tab20" if n_classes <= 20 else "gist_ncar")
    ax.scatter(
        sample_emb[:, 0], sample_emb[:, 1],
        c=sample_labels, cmap=cmap, alpha=0.72, s=14,
        edgecolors="white", linewidths=0.2,
    )
    if len(proto_emb) > 0:
        ax.scatter(
            proto_emb[:, 0], proto_emb[:, 1],
            marker="*", color="black", edgecolor="red",
            s=140, linewidth=1.2, zorder=5,
        )
        for idx_p, c_id in enumerate(proto_classes):
            ax.text(proto_emb[idx_p, 0], proto_emb[idx_p, 1], f"P_{int(c_id)}", fontsize=7, fontweight="bold")
    ax.set_xticks([])
    ax.set_yticks([])


def combine_comparison_grid(client_id=0, target_round=None, output_path="comparison_prototype_pulling.png", algos=None):
    """
    Ghép các đồ thị t-SNE của tất cả thuật toán thành lưới so sánh đối chiếu.
    """
    target_algos = list(algos) if algos else list(ALL_ALGORITHMS)
    found_images = {}
    for algo in target_algos:
        r, f = find_latest_image_for_algo(algo, client_id=client_id, target_round=target_round)
        if f and os.path.exists(f):
            found_images[algo] = (r, f)

    if not found_images:
        print("[LỖI] Không tìm thấy file t-SNE (.png hoặc .npz) nào trong các thư mục kết quả!")
        print("Hãy chạy huấn luyện trước (mặc định tự xuất t-SNE ở round cuối nếu không bật --no_tsne). Ví dụ:")
        print("  python main.py -algo FedSCD --tsne_gap 100")
        print("  python main.py -algo FedAvg --tsne_gap 100")
        print("  python main.py -algo GGEUR --tsne_gap 100")
        print("  python main.py -algo FedCDWA --tsne_gap 100")
        return False

    print("\n" + "=" * 75)
    print(f" TỔNG HỢP SO SÁNH SỰ KÉO PROTOTYPE & T-SNE GIỮA CÁC THUẬT TOÁN (Client {client_id})")
    print("=" * 75)
    print(f"{'Thuật toán':<12} | {'Trạng thái':<15} | {'Vòng (Round)':<12} | {'Đường dẫn file'}")
    print("-" * 75)

    for algo in target_algos:
        if algo in found_images:
            r, f = found_images[algo]
            print(f"{algo:<12} | {'ĐÃ CÓ FILE':<15} | Round {r:<6} | {f}")
        else:
            print(f"{algo:<12} | {'CHƯA CHẠY':<15} | {'-':<12} | -")
    print("=" * 75)

    n_algos = len(target_algos)
    ncols = 3 if n_algos >= 3 else n_algos
    nrows = int(np.ceil(n_algos / ncols))

    fig, axes = plt.subplots(nrows, ncols, figsize=(6.0 * ncols, 5.0 * nrows))
    axes = np.atleast_1d(axes).flatten()

    for idx, algo in enumerate(target_algos):
        ax = axes[idx]
        if algo in found_images:
            r, f = found_images[algo]
            if f.endswith(".npz"):
                _render_npz_on_axis(ax, f)
            else:
                img = Image.open(f)
                ax.imshow(img)
                ax.axis('off')

            is_ours = algo.lower() in ("fedscd", "scd", "fedscd-avg")
            title_color = "#b71c1c" if is_ours else "#1a237e"
            tag = " [OURS]" if is_ours else " [BASELINE]"
            ax.set_title(f"{algo}{tag} - Round {r}", fontsize=13, fontweight='bold', color=title_color, pad=8)

            if is_ours:
                for spine in ax.spines.values():
                    spine.set_edgecolor('red')
                    spine.set_linewidth(3)
        else:
            ax.axis('off')
            ax.text(
                0.5, 0.5,
                f"{algo}\n(Chưa có đồ thị)\n\nChạy lệnh:\npython main.py -algo {algo} --tsne_gap 100",
                ha='center', va='center',
                fontsize=11, color='gray',
                bbox=dict(boxstyle='round,pad=1', facecolor='#f5f5f5', edgecolor='#cccccc')
            )

    for idx in range(n_algos, len(axes)):
        axes[idx].axis('off')

    plt.suptitle(
        "So sánh không gian đặc trưng & sự kéo Prototype giữa FedSCD và các Baseline PFL",
        fontsize=16,
        fontweight='bold',
        y=0.995
    )
    plt.tight_layout()

    fig.savefig(output_path, dpi=200, bbox_inches='tight')
    pdf_path = os.path.splitext(output_path)[0] + ".pdf"
    fig.savefig(pdf_path, bbox_inches='tight')
    plt.close(fig)

    print(f"\n[THÀNH CÔNG] Đã lưu biểu đồ lưới so sánh tại:")
    print(f"  -> PNG: {os.path.abspath(output_path)}")
    print(f"  -> PDF: {os.path.abspath(pdf_path)}")
    return True


def run_single_algo(algo, dataset="Cifar10", rounds=100, tsne_gap=50, device="cuda", device_id=0):
    """
    Chạy 1 thuật toán với tùy chọn trực quan hóa t-SNE.
    """
    python_bin = sys.executable
    cmd = [
        python_bin, "-u", "main.py",
        "-algo", algo,
        "-data", dataset,
        "-m", "cnn",
        "-nc", "20",
        "-nb", "10",
        "-gr", str(rounds),
        "-ls", "1",
        "-lbs", "32",
        "-lr", "0.01",
        "--noniid",
        "--alpha_dirich", "0.5",
        "-dev", str(device),
        "-did", str(device_id),
        "--tsne_gap", str(tsne_gap),
        "--tsne_balanced",
        "--tsne_max_samples", "3000",
    ]

    if algo.lower() in ["fedtgp", "tgp"]:
        cmd.extend(["-lam", "10", "-se", "100", "-mart", "100"])
    elif algo.lower() in ["fedgmkd", "gmkd"]:
        cmd.extend(["--gmkd_lam", "0.06", "--gmkd_gamma", "0.06", "--gmkd_temp", "0.6"])
    elif algo.lower() in ["fedcdwa", "cdwa"]:
        cmd.extend(["--cdwa_xi", "0.08", "--cdwa_alpha", "0.4", "--cdwa_gamma", "0.2",
                    "--cdwa_tc", "0.7", "--cdwa_ts", "0.7", "--cdwa_eta_s", "0.5",
                    "--cdwa_lambda", "0.4", "--cdwa_np", "256", "--cdwa_es", "10", "--cdwa_server_lr", "0.015"])
    elif algo.lower() in ["ggeur"]:
        cmd.extend(["--ggeur_threshold", "1.0", "--ggeur_aug_weight", "0.5", "--ggeur_noise_scale", "1.0"])
    elif algo.lower() in ["fedimpro", "impro"]:
        cmd.extend(["--impro_noise_std", "0.1", "--impro_weight", "1.0", "--impro_sched", "gradual2half"])

    print(f"\n[RUNNING] Thực thi lệnh: {' '.join(cmd)}")
    subprocess.run(cmd, check=True)


def parse_args():
    parser = argparse.ArgumentParser(
        description="Trực quan hóa và so sánh sự kéo Prototype t-SNE giữa FedSCD và các baseline"
    )
    parser.add_argument('--combine', action='store_true', default=False,
                        help="Ghép các ảnh t-SNE hiện có từ tất cả thuật toán thành ảnh so sánh lưới 3x3")
    parser.add_argument('--algo', type=str, default=None,
                        help="Chạy và vẽ đồ thị t-SNE cho một thuật toán cụ thể (e.g. FedSCD, FedTGP, FedSA, v.v.)")
    parser.add_argument('--algos', nargs='+', default=None,
                        help="Danh sách các thuật toán cần chạy hoặc kiểm tra")
    parser.add_argument('--client_id', type=int, default=0,
                        help="ID của client cần vẽ hoặc so sánh (mặc định: 0)")
    parser.add_argument('--round', type=int, default=None,
                        help="Số round cụ thể cần lấy ảnh so sánh (mặc định: lấy round mới nhất)")
    parser.add_argument('--output', type=str, default="comparison_prototype_pulling.png",
                        help="Tên file ảnh đầu ra cho biểu đồ so sánh")
    parser.add_argument('--dataset', type=str, default="Cifar10",
                        help="Dataset cần thực nghiệm")
    parser.add_argument('--rounds', type=int, default=100,
                        help="Số vòng huấn luyện khi chạy thực nghiệm")
    parser.add_argument('--tsne_gap', type=int, default=50,
                        help="Khoảng cách giữa các vòng vẽ t-SNE")
    parser.add_argument('--device', type=str, default="cuda", choices=["cpu", "cuda"],
                        help="Thiết bị thực thi (cpu hoặc cuda)")
    parser.add_argument('--device_id', type=int, default=0,
                        help="Device ID nếu dùng cuda")

    return parser.parse_args()


def main():
    args = parse_args()

    if args.combine:
        combine_comparison_grid(client_id=args.client_id, target_round=args.round, output_path=args.output, algos=args.algos)
        return

    if args.algo:
        run_single_algo(
            algo=args.algo,
            dataset=args.dataset,
            rounds=args.rounds,
            tsne_gap=args.tsne_gap,
            device=args.device,
            device_id=args.device_id
        )
        combine_comparison_grid(client_id=args.client_id, target_round=args.round, output_path=args.output, algos=args.algos)
        return

    if args.algos:
        for al in args.algos:
            run_single_algo(
                algo=al,
                dataset=args.dataset,
                rounds=args.rounds,
                tsne_gap=args.tsne_gap,
                device=args.device,
                device_id=args.device_id
            )
        combine_comparison_grid(client_id=args.client_id, target_round=args.round, output_path=args.output, algos=args.algos)
        return

    # Mặc định: tổng hợp và ghép ảnh lưới so sánh
    combine_comparison_grid(client_id=args.client_id, target_round=args.round, output_path=args.output, algos=args.algos)


if __name__ == "__main__":
    main()

