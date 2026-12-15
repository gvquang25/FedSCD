# Lệnh chạy 6 thuật toán (Dirichlet $\alpha \in \{0.1, 0.5, 1.0\}$, Seed 2006, WandB + t-SNE tại $\alpha = 1.0$)

Tài liệu này tổng hợp các lệnh chuẩn để chạy **6 thuật toán** (`FedAvg`, `FedImpro`, `FedGMKD`, `GGEUR`, `FedCDWA`, `FedSCD-Avg` / `FedSCD`) với:
- **3 mức Dirichlet:** `0.1`, `0.5`, `1.0`
- **Seed cố định:** `2006`
- **Đẩy toàn bộ log lên WandB:** `-log` cho cả 3 mức $\alpha$
- **Chỉ plot & upload t-SNE ở mức `alpha = 1.0`:** bật `--no_tsne` cho `0.1` và `0.5`; chỉ bật `--tsne_gap 100 --tsne_max_samples 3000 --tsne_balanced --save_tsne_ckpt` ở `alpha = 1.0`

---

## 1. Chuẩn bị trước khi chạy

1. **Đăng nhập WandB** (chạy 1 lần trên PowerShell ngoài sandbox):
   ```powershell
   wandb login
   ```
2. **Đảm bảo đã sinh dữ liệu** trong `dataset/` (nếu chưa có `dataset/Cifar10`, hãy chạy script chuẩn bị dữ liệu trước):
   ```powershell
   cd C:\FedSCD
   python scripts\prepare_cifar10.py
   # Hoặc toàn bộ 4 bộ dữ liệu:
   # python scripts\prepare_all_datasets.py
   ```
3. **Di chuyển vào thư mục `system/`:**
   ```powershell
   cd C:\FedSCD\system
   ```

> **Ghi chú chọn `FedSCD-Avg` hay `FedSCD`:**
> - Theo bảng cấu hình dùng `FedAvg` tham số mô hình ($\bar{\theta}_t$), dùng `-algo FedSCD-Avg` (`self.average_model = True`).
> - Nếu bạn muốn giữ biến thể gốc chỉ tổng hợp thống kê (không average weights), đổi `FedSCD-Avg` thành `FedSCD`.

> **Ghi chú đổi dataset:** Bảng dưới dùng `Cifar10` (`-data Cifar10 -nb 10`). Với dataset khác, đổi:
> - `Cifar100`: `-data Cifar100 -nb 100`
> - `Flowers102`: `-data Flowers102 -nb 102`
> - `TinyImagenet`: `-data TinyImagenet -nb 200`
> *(Không cần truyền `--cdwa_ks` vì `FedCDWA` tự đặt $k_s=5$ khi $C \le 10$ và $k_s=70$ khi $C \ge 100$.)*

---

## 2. Script PowerShell chạy tự động toàn bộ 18 runs (6 thuật toán × 3 mức Dirichlet)

Script dưới đây chạy tuần tự $\alpha \in \{0.1, 0.5, 1.0\}$ cho cả 6 thuật toán trên `Cifar10`, đẩy toàn bộ metric lên WandB, và **chỉ trích xuất + upload t-SNE ở $\alpha = 1.0$**:

```powershell
Set-Location C:\FedSCD\system

$PythonExe = "..\.venv\Scripts\python.exe"
if (-Not (Test-Path $PythonExe)) { $PythonExe = "python" }

$Dataset = "Cifar10"
$NumClasses = 10
$Alphas = @("0.1", "0.5", "1.0")
$Algos = @("FedAvg", "FedImpro", "FedGMKD", "GGEUR", "FedCDWA", "FedSCD-Avg")

$WandbProject = "FedSCD"
$WandbEntity = "gvquang25-hanoi-university-of-science-and-technology"

$ExtraArgs = @{
    "FedAvg"     = @()
    "FedImpro"   = @("--impro_noise_std", "0.1", "--impro_weight", "1.0", "--impro_sched", "gradual2half", "--impro_max_rounds", "500")
    "FedGMKD"    = @("-lam", "0.1", "-lp", "1.0", "-nct", "0.1", "--gmkd_lam", "0.06", "--gmkd_gamma", "0.06", "--gmkd_temp", "0.6")
    "GGEUR"      = @("--ggeur_threshold", "1.0", "--ggeur_cov_eps", "1e-6", "--ggeur_noise_scale", "1.0", "--ggeur_aug_weight", "0.5", "--ggeur_num_global_aug", "1", "--ggeur_local_aug", "1", "--ggeur_eig_scale", "1.0", "--ggeur_max_aug_classes", "32")
    "FedCDWA"    = @("--cdwa_xi", "0.08", "--cdwa_alpha", "0.4", "--cdwa_gamma", "0.2", "--cdwa_tc", "0.7", "--cdwa_ts", "0.7", "--cdwa_eta_s", "0.5", "--cdwa_lambda", "0.4", "--cdwa_np", "256", "--cdwa_es", "10", "--cdwa_server_lr", "0.015", "--cdwa_zeta", "0.4", "--cdwa_eps", "0.2")
    "FedSCD-Avg" = @("-lam", "0.3", "-nct", "0.1", "--phi_range", "0.1", "--proto_momentum", "0.6", "--bayes_shrink", "0.25", "--lamda_ins", "0.75", "--lamda_virt_local", "0.3", "--lamda_virt_global", "0.3", "--proto_warmup", "1", "--proto_rampup", "5", "--mixup_alpha", "0.2", "--scd_aug", "1", "--proj_mode", "shared")
    "FedSCD"     = @("-lam", "0.3", "-nct", "0.1", "--phi_range", "0.1", "--proto_momentum", "0.6", "--bayes_shrink", "0.25", "--lamda_ins", "0.75", "--lamda_virt_local", "0.3", "--lamda_virt_global", "0.3", "--proto_warmup", "1", "--proto_rampup", "5", "--mixup_alpha", "0.2", "--scd_aug", "1", "--proj_mode", "shared")
}

foreach ($Alpha in $Alphas) {
    $WandbGroup = "${Dataset}_nc20_alpha${Alpha}_seed2006"
    foreach ($Algo in $Algos) {
        $Goal = "${Algo}_${Dataset}_alpha${Alpha}_seed2006"
        $RunName = "${Algo}__${Dataset}__alpha${Alpha}__seed2006"

        $CmdArgs = @(
            "-u", "main.py",
            "-algo", $Algo,
            "-data", $Dataset,
            "-nb", "$NumClasses",
            "-m", "cnn",
            "-nc", "20",
            "-gr", "100",
            "-ls", "1",
            "-lbs", "32",
            "-lr", "0.01",
            "-jr", "1.0",
            "--noniid",
            "--alpha_dirich", $Alpha,
            "-sd", "2006",
            "-t", "1",
            "-dev", "cuda",
            "-did", "0",
            "-go", $Goal,
            "-log",
            "--wandb_project", $WandbProject,
            "--wandb_entity", $WandbEntity,
            "--wandb_group", $WandbGroup,
            "--wandb_name", $RunName
        )

        if ($Alpha -eq "1.0") {
            # Chi plot + upload t-SNE o muc dir = 1.0
            $CmdArgs += @("--tsne_gap", "100", "--tsne_max_samples", "3000", "--tsne_balanced", "--save_tsne_ckpt")
        } else {
            # Khong plot t-SNE o muc dir = 0.1 va 0.5
            $CmdArgs += "--no_tsne"
        }

        $CmdArgs += $ExtraArgs[$Algo]

        Write-Host "`n>>> Running $Algo | alpha=$Alpha | seed=2006 | tSNE=$($Alpha -eq '1.0') <<<" -ForegroundColor Cyan
        & $PythonExe @CmdArgs
        if ($LASTEXITCODE -ne 0) {
            Write-Host "[ERROR] Failed at $Algo (alpha=$Alpha)" -ForegroundColor Red
            exit $LASTEXITCODE
        }
    }
}
```

---

## 3. Lệnh chạy lẻ từng thuật toán (theo từng mức Dirichlet)

### Mức 1: `alpha = 0.1` (Up WandB, **tắt t-SNE** `--no_tsne`)

```powershell
# 1. FedAvg (alpha = 0.1)
python -u main.py -algo FedAvg -data Cifar10 -nb 10 -m cnn -nc 20 -gr 100 -ls 1 -lbs 32 -lr 0.01 -jr 1.0 --noniid --alpha_dirich 0.1 -sd 2006 -t 1 -dev cuda -did 0 -go FedAvg_Cifar10_alpha0.1_seed2006 -log --wandb_project FedSCD --wandb_entity gvquang25-hanoi-university-of-science-and-technology --wandb_group Cifar10_nc20_alpha0.1_seed2006 --wandb_name FedAvg__Cifar10__alpha0.1__seed2006 --no_tsne

# 2. FedImpro (alpha = 0.1)
python -u main.py -algo FedImpro -data Cifar10 -nb 10 -m cnn -nc 20 -gr 100 -ls 1 -lbs 32 -lr 0.01 -jr 1.0 --noniid --alpha_dirich 0.1 -sd 2006 -t 1 -dev cuda -did 0 -go FedImpro_Cifar10_alpha0.1_seed2006 -log --wandb_project FedSCD --wandb_entity gvquang25-hanoi-university-of-science-and-technology --wandb_group Cifar10_nc20_alpha0.1_seed2006 --wandb_name FedImpro__Cifar10__alpha0.1__seed2006 --no_tsne --impro_noise_std 0.1 --impro_weight 1.0 --impro_sched gradual2half --impro_max_rounds 500

# 3. FedGMKD (alpha = 0.1)
python -u main.py -algo FedGMKD -data Cifar10 -nb 10 -m cnn -nc 20 -gr 100 -ls 1 -lbs 32 -lr 0.01 -jr 1.0 --noniid --alpha_dirich 0.1 -sd 2006 -t 1 -dev cuda -did 0 -go FedGMKD_Cifar10_alpha0.1_seed2006 -log --wandb_project FedSCD --wandb_entity gvquang25-hanoi-university-of-science-and-technology --wandb_group Cifar10_nc20_alpha0.1_seed2006 --wandb_name FedGMKD__Cifar10__alpha0.1__seed2006 --no_tsne -lam 0.1 -lp 1.0 -nct 0.1 --gmkd_lam 0.06 --gmkd_gamma 0.06 --gmkd_temp 0.6

# 4. GGEUR (alpha = 0.1)
python -u main.py -algo GGEUR -data Cifar10 -nb 10 -m cnn -nc 20 -gr 100 -ls 1 -lbs 32 -lr 0.01 -jr 1.0 --noniid --alpha_dirich 0.1 -sd 2006 -t 1 -dev cuda -did 0 -go GGEUR_Cifar10_alpha0.1_seed2006 -log --wandb_project FedSCD --wandb_entity gvquang25-hanoi-university-of-science-and-technology --wandb_group Cifar10_nc20_alpha0.1_seed2006 --wandb_name GGEUR__Cifar10__alpha0.1__seed2006 --no_tsne --ggeur_threshold 1.0 --ggeur_cov_eps 1e-6 --ggeur_noise_scale 1.0 --ggeur_aug_weight 0.5 --ggeur_num_global_aug 1 --ggeur_local_aug 1 --ggeur_eig_scale 1.0 --ggeur_max_aug_classes 32

# 5. FedCDWA (alpha = 0.1)
python -u main.py -algo FedCDWA -data Cifar10 -nb 10 -m cnn -nc 20 -gr 100 -ls 1 -lbs 32 -lr 0.01 -jr 1.0 --noniid --alpha_dirich 0.1 -sd 2006 -t 1 -dev cuda -did 0 -go FedCDWA_Cifar10_alpha0.1_seed2006 -log --wandb_project FedSCD --wandb_entity gvquang25-hanoi-university-of-science-and-technology --wandb_group Cifar10_nc20_alpha0.1_seed2006 --wandb_name FedCDWA__Cifar10__alpha0.1__seed2006 --no_tsne --cdwa_xi 0.08 --cdwa_alpha 0.4 --cdwa_gamma 0.2 --cdwa_tc 0.7 --cdwa_ts 0.7 --cdwa_eta_s 0.5 --cdwa_lambda 0.4 --cdwa_np 256 --cdwa_es 10 --cdwa_server_lr 0.015 --cdwa_zeta 0.4 --cdwa_eps 0.2

# 6. FedSCD-Avg (alpha = 0.1)
python -u main.py -algo FedSCD-Avg -data Cifar10 -nb 10 -m cnn -nc 20 -gr 100 -ls 1 -lbs 32 -lr 0.01 -jr 1.0 --noniid --alpha_dirich 0.1 -sd 2006 -t 1 -dev cuda -did 0 -go FedSCD-Avg_Cifar10_alpha0.1_seed2006 -log --wandb_project FedSCD --wandb_entity gvquang25-hanoi-university-of-science-and-technology --wandb_group Cifar10_nc20_alpha0.1_seed2006 --wandb_name FedSCD-Avg__Cifar10__alpha0.1__seed2006 --no_tsne -lam 0.3 -nct 0.1 --phi_range 0.1 --proto_momentum 0.6 --bayes_shrink 0.25 --lamda_ins 0.75 --lamda_virt_local 0.3 --lamda_virt_global 0.3 --proto_warmup 1 --proto_rampup 5 --mixup_alpha 0.2 --scd_aug 1 --proj_mode shared
```

### Mức 2: `alpha = 0.5` (Up WandB, **tắt t-SNE** `--no_tsne`)

```powershell
# 1. FedAvg (alpha = 0.5)
python -u main.py -algo FedAvg -data Cifar10 -nb 10 -m cnn -nc 20 -gr 100 -ls 1 -lbs 32 -lr 0.01 -jr 1.0 --noniid --alpha_dirich 0.5 -sd 2006 -t 1 -dev cuda -did 0 -go FedAvg_Cifar10_alpha0.5_seed2006 -log --wandb_project FedSCD --wandb_entity gvquang25-hanoi-university-of-science-and-technology --wandb_group Cifar10_nc20_alpha0.5_seed2006 --wandb_name FedAvg__Cifar10__alpha0.5__seed2006 --no_tsne

# 2. FedImpro (alpha = 0.5)
python -u main.py -algo FedImpro -data Cifar10 -nb 10 -m cnn -nc 20 -gr 100 -ls 1 -lbs 32 -lr 0.01 -jr 1.0 --noniid --alpha_dirich 0.5 -sd 2006 -t 1 -dev cuda -did 0 -go FedImpro_Cifar10_alpha0.5_seed2006 -log --wandb_project FedSCD --wandb_entity gvquang25-hanoi-university-of-science-and-technology --wandb_group Cifar10_nc20_alpha0.5_seed2006 --wandb_name FedImpro__Cifar10__alpha0.5__seed2006 --no_tsne --impro_noise_std 0.1 --impro_weight 1.0 --impro_sched gradual2half --impro_max_rounds 500

# 3. FedGMKD (alpha = 0.5)
python -u main.py -algo FedGMKD -data Cifar10 -nb 10 -m cnn -nc 20 -gr 100 -ls 1 -lbs 32 -lr 0.01 -jr 1.0 --noniid --alpha_dirich 0.5 -sd 2006 -t 1 -dev cuda -did 0 -go FedGMKD_Cifar10_alpha0.5_seed2006 -log --wandb_project FedSCD --wandb_entity gvquang25-hanoi-university-of-science-and-technology --wandb_group Cifar10_nc20_alpha0.5_seed2006 --wandb_name FedGMKD__Cifar10__alpha0.5__seed2006 --no_tsne -lam 0.1 -lp 1.0 -nct 0.1 --gmkd_lam 0.06 --gmkd_gamma 0.06 --gmkd_temp 0.6

# 4. GGEUR (alpha = 0.5)
python -u main.py -algo GGEUR -data Cifar10 -nb 10 -m cnn -nc 20 -gr 100 -ls 1 -lbs 32 -lr 0.01 -jr 1.0 --noniid --alpha_dirich 0.5 -sd 2006 -t 1 -dev cuda -did 0 -go GGEUR_Cifar10_alpha0.5_seed2006 -log --wandb_project FedSCD --wandb_entity gvquang25-hanoi-university-of-science-and-technology --wandb_group Cifar10_nc20_alpha0.5_seed2006 --wandb_name GGEUR__Cifar10__alpha0.5__seed2006 --no_tsne --ggeur_threshold 1.0 --ggeur_cov_eps 1e-6 --ggeur_noise_scale 1.0 --ggeur_aug_weight 0.5 --ggeur_num_global_aug 1 --ggeur_local_aug 1 --ggeur_eig_scale 1.0 --ggeur_max_aug_classes 32

# 5. FedCDWA (alpha = 0.5)
python -u main.py -algo FedCDWA -data Cifar10 -nb 10 -m cnn -nc 20 -gr 100 -ls 1 -lbs 32 -lr 0.01 -jr 1.0 --noniid --alpha_dirich 0.5 -sd 2006 -t 1 -dev cuda -did 0 -go FedCDWA_Cifar10_alpha0.5_seed2006 -log --wandb_project FedSCD --wandb_entity gvquang25-hanoi-university-of-science-and-technology --wandb_group Cifar10_nc20_alpha0.5_seed2006 --wandb_name FedCDWA__Cifar10__alpha0.5__seed2006 --no_tsne --cdwa_xi 0.08 --cdwa_alpha 0.4 --cdwa_gamma 0.2 --cdwa_tc 0.7 --cdwa_ts 0.7 --cdwa_eta_s 0.5 --cdwa_lambda 0.4 --cdwa_np 256 --cdwa_es 10 --cdwa_server_lr 0.015 --cdwa_zeta 0.4 --cdwa_eps 0.2

# 6. FedSCD-Avg (alpha = 0.5)
python -u main.py -algo FedSCD-Avg -data Cifar10 -nb 10 -m cnn -nc 20 -gr 100 -ls 1 -lbs 32 -lr 0.01 -jr 1.0 --noniid --alpha_dirich 0.5 -sd 2006 -t 1 -dev cuda -did 0 -go FedSCD-Avg_Cifar10_alpha0.5_seed2006 -log --wandb_project FedSCD --wandb_entity gvquang25-hanoi-university-of-science-and-technology --wandb_group Cifar10_nc20_alpha0.5_seed2006 --wandb_name FedSCD-Avg__Cifar10__alpha0.5__seed2006 --no_tsne -lam 0.3 -nct 0.1 --phi_range 0.1 --proto_momentum 0.6 --bayes_shrink 0.25 --lamda_ins 0.75 --lamda_virt_local 0.3 --lamda_virt_global 0.3 --proto_warmup 1 --proto_rampup 5 --mixup_alpha 0.2 --scd_aug 1 --proj_mode shared
```

### Mức 3: `alpha = 1.0` (Up WandB **+ bật plot t-SNE** 3,000 mẫu cân bằng)

Có 2 cách chạy cho mức `alpha = 1.0`:

**Cách A — Chạy nhanh bằng `run_tsne_balanced.py` (chỉ 1 lệnh cho cả 6 thuật toán ở `alpha = 1.0`):**
```powershell
python -u run_tsne_balanced.py --alpha 1.0 --seed 2006 --dataset Cifar10 --num_classes 10 --tsne_gap 100 --tsne_max_samples 3000 --wandb_project FedSCD --wandb_entity gvquang25-hanoi-university-of-science-and-technology --wandb_group Cifar10_nc20_alpha1.0_seed2006 --algos FedAvg FedImpro FedGMKD GGEUR FedCDWA FedSCD-Avg
```

**Cách B — Lệnh lẻ từng thuật toán cho `alpha = 1.0`:**
```powershell
# 1. FedAvg (alpha = 1.0 + t-SNE)
python -u main.py -algo FedAvg -data Cifar10 -nb 10 -m cnn -nc 20 -gr 100 -ls 1 -lbs 32 -lr 0.01 -jr 1.0 --noniid --alpha_dirich 1.0 -sd 2006 -t 1 -dev cuda -did 0 -go FedAvg_Cifar10_alpha1.0_seed2006 -log --wandb_project FedSCD --wandb_entity gvquang25-hanoi-university-of-science-and-technology --wandb_group Cifar10_nc20_alpha1.0_seed2006 --wandb_name FedAvg__Cifar10__alpha1.0__seed2006 --tsne_gap 100 --tsne_max_samples 3000 --tsne_balanced --save_tsne_ckpt

# 2. FedImpro (alpha = 1.0 + t-SNE)
python -u main.py -algo FedImpro -data Cifar10 -nb 10 -m cnn -nc 20 -gr 100 -ls 1 -lbs 32 -lr 0.01 -jr 1.0 --noniid --alpha_dirich 1.0 -sd 2006 -t 1 -dev cuda -did 0 -go FedImpro_Cifar10_alpha1.0_seed2006 -log --wandb_project FedSCD --wandb_entity gvquang25-hanoi-university-of-science-and-technology --wandb_group Cifar10_nc20_alpha1.0_seed2006 --wandb_name FedImpro__Cifar10__alpha1.0__seed2006 --tsne_gap 100 --tsne_max_samples 3000 --tsne_balanced --save_tsne_ckpt --impro_noise_std 0.1 --impro_weight 1.0 --impro_sched gradual2half --impro_max_rounds 500

# 3. FedGMKD (alpha = 1.0 + t-SNE)
python -u main.py -algo FedGMKD -data Cifar10 -nb 10 -m cnn -nc 20 -gr 100 -ls 1 -lbs 32 -lr 0.01 -jr 1.0 --noniid --alpha_dirich 1.0 -sd 2006 -t 1 -dev cuda -did 0 -go FedGMKD_Cifar10_alpha1.0_seed2006 -log --wandb_project FedSCD --wandb_entity gvquang25-hanoi-university-of-science-and-technology --wandb_group Cifar10_nc20_alpha1.0_seed2006 --wandb_name FedGMKD__Cifar10__alpha1.0__seed2006 --tsne_gap 100 --tsne_max_samples 3000 --tsne_balanced --save_tsne_ckpt -lam 0.1 -lp 1.0 -nct 0.1 --gmkd_lam 0.06 --gmkd_gamma 0.06 --gmkd_temp 0.6

# 4. GGEUR (alpha = 1.0 + t-SNE)
python -u main.py -algo GGEUR -data Cifar10 -nb 10 -m cnn -nc 20 -gr 100 -ls 1 -lbs 32 -lr 0.01 -jr 1.0 --noniid --alpha_dirich 1.0 -sd 2006 -t 1 -dev cuda -did 0 -go GGEUR_Cifar10_alpha1.0_seed2006 -log --wandb_project FedSCD --wandb_entity gvquang25-hanoi-university-of-science-and-technology --wandb_group Cifar10_nc20_alpha1.0_seed2006 --wandb_name GGEUR__Cifar10__alpha1.0__seed2006 --tsne_gap 100 --tsne_max_samples 3000 --tsne_balanced --save_tsne_ckpt --ggeur_threshold 1.0 --ggeur_cov_eps 1e-6 --ggeur_noise_scale 1.0 --ggeur_aug_weight 0.5 --ggeur_num_global_aug 1 --ggeur_local_aug 1 --ggeur_eig_scale 1.0 --ggeur_max_aug_classes 32

# 5. FedCDWA (alpha = 1.0 + t-SNE)
python -u main.py -algo FedCDWA -data Cifar10 -nb 10 -m cnn -nc 20 -gr 100 -ls 1 -lbs 32 -lr 0.01 -jr 1.0 --noniid --alpha_dirich 1.0 -sd 2006 -t 1 -dev cuda -did 0 -go FedCDWA_Cifar10_alpha1.0_seed2006 -log --wandb_project FedSCD --wandb_entity gvquang25-hanoi-university-of-science-and-technology --wandb_group Cifar10_nc20_alpha1.0_seed2006 --wandb_name FedCDWA__Cifar10__alpha1.0__seed2006 --tsne_gap 100 --tsne_max_samples 3000 --tsne_balanced --save_tsne_ckpt --cdwa_xi 0.08 --cdwa_alpha 0.4 --cdwa_gamma 0.2 --cdwa_tc 0.7 --cdwa_ts 0.7 --cdwa_eta_s 0.5 --cdwa_lambda 0.4 --cdwa_np 256 --cdwa_es 10 --cdwa_server_lr 0.015 --cdwa_zeta 0.4 --cdwa_eps 0.2

# 6. FedSCD-Avg (alpha = 1.0 + t-SNE)
python -u main.py -algo FedSCD-Avg -data Cifar10 -nb 10 -m cnn -nc 20 -gr 100 -ls 1 -lbs 32 -lr 0.01 -jr 1.0 --noniid --alpha_dirich 1.0 -sd 2006 -t 1 -dev cuda -did 0 -go FedSCD-Avg_Cifar10_alpha1.0_seed2006 -log --wandb_project FedSCD --wandb_entity gvquang25-hanoi-university-of-science-and-technology --wandb_group Cifar10_nc20_alpha1.0_seed2006 --wandb_name FedSCD-Avg__Cifar10__alpha1.0__seed2006 --tsne_gap 100 --tsne_max_samples 3000 --tsne_balanced --save_tsne_ckpt -lam 0.3 -nct 0.1 --phi_range 0.1 --proto_momentum 0.6 --bayes_shrink 0.25 --lamda_ins 0.75 --lamda_virt_local 0.3 --lamda_virt_global 0.3 --proto_warmup 1 --proto_rampup 5 --mixup_alpha 0.2 --scd_aug 1 --proj_mode shared
```

---

## 4. Vẽ hình t-SNE tổng hợp (chỉ ở `dir = 1.0`)

Sau khi 6 thuật toán ở mức `alpha = 1.0` hoàn tất, chạy từ thư mục gốc `C:\FedSCD`:

### 1) Vẽ lưới IEEE 2×3 (tải `.npz` từ WandB group `Cifar10_nc20_alpha1.0_seed2006`)
```powershell
cd C:\FedSCD
python Figure_Plot\download_and_plot_tsne_ieee.py `
  --entity gvquang25-hanoi-university-of-science-and-technology `
  --project FedSCD `
  --dataset Cifar10 `
  --alpha 1.0 `
  --seed 2006 `
  --wandb_group Cifar10_nc20_alpha1.0_seed2006 `
  --algos FedAvg FedImpro FedGMKD GGEUR FedCDWA FedSCD-Avg `
  --data_dir .\Figure_Plot\data_tsne_3k_dir1 `
  --output_pdf .\Figure_Plot\figures\ieee_tsne_cifar10_dir1.pdf
```

### 2) Nếu muốn vẽ trực tiếp từ file `.npz` local (không tải WandB) hoặc ép chiếu công bằng 512-D (`fair_l2`)
```powershell
# Dùng .npz local trong system/tsne_results_*
python Figure_Plot\download_and_plot_tsne_ieee.py `
  --skip_download `
  --dataset Cifar10 `
  --alpha 1.0 `
  --seed 2006 `
  --algos FedAvg FedImpro FedGMKD GGEUR FedCDWA FedSCD-Avg `
  --output_pdf .\Figure_Plot\figures\ieee_tsne_cifar10_dir1.pdf

# Tùy chọn thêm: tính lại t-SNE với cùng phép chiếu fair_l2 cho cả 6 thuật toán:
# thêm cờ: --recompute_tsne --proj_mode fair_l2
```

> **Lưu ý nếu dùng `FedSCD-Avg` với `--skip_download`:** [clientscd.py](file:///C:/FedSCD/system/flcore/clients/clientscd.py) hiện lưu local mặc định vào `./tsne_resultsscd/` (trong khi `--skip_download` tìm `./tsne_results_fedscd-avg/` cho `FedSCD-Avg`). Do đó với `FedSCD-Avg`, nên chạy **lệnh tải từ WandB group** ở mục (1) (mỗi run tách biệt hoàn toàn trên WandB) hoặc dùng `-algo FedSCD` nếu plot offline từ local.
