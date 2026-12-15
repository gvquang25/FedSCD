# Kế hoạch Tích hợp GGEUR vào `system/` (`GGEUR_INTEGRATION_PLAN.md`)

Tài liệu này mô tả chi tiết **Giai đoạn 1**: đối chiếu mã nguồn gốc của **GGEUR** (*Geometric Knowledge-Guided Localized Global Distribution Alignment for Federated Learning*, CVPR 2025) tại `2025CVPR_GGEUR/` với kiến trúc chuẩn hóa của `system/` để sẵn sàng chuyển thể ở Giai đoạn 2.

> **Trạng thái:** Chỉ lập kế hoạch — chưa tạo hoặc chỉnh sửa bất kỳ file `.py` nào cho đến khi bạn duyệt file `.md` này.

---

## 1. Tóm tắt thuật toán trích xuất từ `2025CVPR_GGEUR/`

### 1.1. Các file gốc đã đọc và phân tích

- `2025CVPR_GGEUR/README.md`: Mô tả pipeline cho hai nhánh *Single Domain* (label skew trên CIFAR-10, CIFAR-100, TinyImageNet) và *Multi Domain* (Digits, PACS, Office-Caltech-10, Office-Home-LDS).
- `2025CVPR_GGEUR/Single Domian/client-guided_set.py`: Sắp xếp client theo số mẫu của từng lớp giảm dần và chọn tập client đóng góp tối thiểu `threshold = 0.8` tổng mẫu của lớp đó (`analyze_class_distribution`).
- `2025CVPR_GGEUR/Single Domian/clip_tensor2aggregate_covariance_matrix.py` (và bản tương ứng trong `Multi Domain/Office-Home-LDS/`): Tính trung bình lớp cục bộ, ma trận hiệp phương sai cục bộ, và gộp ma trận hiệp phương sai toàn cục giữa các client.
- `2025CVPR_GGEUR/Single Domian/cov_matrix_generate_features.py` & `Multi Domain/Office-Home-LDS/prototype_cov_matrix_generate_features.py`: Phân rã trị riêng `eigh`, chiếu bán xác định dương (`nearest_pos_def`), cộng jitter đường chéo và sinh đặc trưng tăng cường từ phân phối chuẩn nhiều chiều quanh đặc trưng cục bộ hoặc prototype lớp toàn cục.
- `2025CVPR_GGEUR/Single Domian/FL_MLP_10.py`, `FL_MLP_100.py`, `FL_MLP_200.py` & `Multi Domain/Office-Home-LDS/FedAvg_GGEUR.py`: Vòng lặp huấn luyện FL (`FedAvg`) trên đặc trưng gốc kết hợp đặc trưng tăng cường.

### 1.2. Công thức toán học cốt lõi của GGEUR

1. **Thống kê cục bộ theo lớp trên client $k$** (từ `clip_tensor2aggregate_covariance_matrix.py` L10–21):
   Với tập embedding $Z_k^c \in \mathbb{R}^{n_k^c \times d}$ của lớp $c$ ($n_k^c \ge 1$):
   $$\mu_k^c = \frac{1}{n_k^c}\sum_{i=1}^{n_k^c} z_{k,i} \in \mathbb{R}^d, \qquad \Sigma_k^c = \frac{1}{n_k^c}(Z_k^c - \mu_k^c)^\top (Z_k^c - \mu_k^c) \in \mathbb{R}^{d \times d}$$
   *(Lưu ý: chia cho $n_k^c$ không hiệu chỉnh Bessel; nếu $n_k^c = 1$ thì $\Sigma_k^c = \mathbf{0}_{d \times d}$.)*

2. **Tổng hợp phân phối hình học toàn cục trên server** (`clip_tensor2aggregate_covariance_matrix.py` L41–46):
   Với tập client đóng góp $\mathcal{S}_c^t$ cho lớp $c$ (toàn bộ client có $n_k^c > 0$, hoặc top client đạt ngưỡng `threshold` theo `client-guided_set.py`), đặt $N_c = \sum_{k \in \mathcal{S}_c^t} n_k^c$:
   $$\bar{\mu}^c = \frac{1}{N_c}\sum_{k \in \mathcal{S}_c^t} n_k^c \mu_k^c$$
   $$\bar{\Sigma}^c = \frac{1}{N_c}\sum_{k \in \mathcal{S}_c^t} n_k^c \Sigma_k^c + \frac{1}{N_c}\sum_{k \in \mathcal{S}_c^t} n_k^c (\mu_k^c - \bar{\mu}^c)(\mu_k^c - \bar{\mu}^c)^\top$$
   Đây chính xác là **Luật Tổng Hiệp Phương Sai** (*Law of Total Covariance*), giữ lại cả hiệp phương sai trong từng client lẫn độ phân tán liên client.

3. **Phân rã trị riêng & chiếu bán xác định dương** (`cov_matrix_generate_features.py` L8–24):
   - Đối xứng hóa $\hat{\Sigma}^c = \frac{1}{2}(\bar{\Sigma}^c + (\bar{\Sigma}^c)^\top) + \epsilon_{\mathrm{cov}} I_d$.
   - Phân rã trị riêng đối xứng: $\hat{\Sigma}^c = V_c \operatorname{diag}(\lambda_c) V_c^\top$ qua `torch.linalg.eigh`.
   - Kẹp trị riêng âm: $\lambda_{c,+} = \max(\lambda_c, \mathbf{0})$.
   - Lấy căn bậc hai phổ để sinh mẫu tương đương Cholesky $\mathcal{N}(a, V_c \operatorname{diag}(\lambda_{c,+}) V_c^\top)$ mà không bị lỗi suy biến hạng thấp:
     $$\tilde{z} = a + \eta_{\mathrm{scale}}\, \big(\epsilon \odot \sqrt{\lambda_{c,+}}\big) V_c^\top, \qquad \epsilon \sim \mathcal{N}(0, I_d)$$
     *(Ghi chú tối ưu hóa: thực hiện `eigh` **1 lần cho mỗi lớp trên server ở mỗi vòng**, gửi $( \bar{\mu}^c, V_c, \sqrt{\lambda_{c,+}} )$ hoặc nhân tử $B_c = V_c \operatorname{diag}(\sqrt{\lambda_{c,+}})$ xuống client, giúp bước lấy mẫu trong mỗi minibatch chỉ tốn 1 phép nhân ma trận $O(d^2)$.)*

4. **Hàm mất mát cục bộ khi tích hợp vào mạng CNN end-to-end của `system/`:**
   - Trong `2025CVPR_GGEUR`, backbone CLIP bị đóng băng nên `FL_MLP_*.py` chỉ train lớp `Linear(512, C)` trên đặc trưng thực + đặc trưng tăng cường bằng `CrossEntropyLoss`.
   - Khi chuyển sang CNN huấn luyện end-to-end của `system/`:
     - **Vòng đầu (`i == 0`, chưa có hình học toàn cục):** Tối ưu `loss = CE(head(base(x)), y)`.
     - **Từ vòng tiếp theo (`i >= 1`, khi có `global_geometry`):**
       - Trích xuất biểu diễn `rep = base(x)` cho minibatch thực `(x, y)` $\Rightarrow \mathcal{L}_{\mathrm{real}} = \ell_{\mathrm{CE}}(\mathrm{head}(rep), y)$ (cập nhật cả `base` và `head`).
       - Sinh đặc trưng tăng cường hình học (detached, cập nhật `head` để tránh sai lệch gradient lên encoder từ nhiễu ngẫu nhiên):
         1. *Local-anchor augmentation* (nhánh *Single Domain*): với mỗi mẫu thực $(z_i, y_i)$ có $y_i \in \mathcal{C}_g$, sinh $\tilde{z}_i^{\mathrm{loc}} = \operatorname{sg}[z_i] + \eta_{\mathrm{scale}} (\epsilon_i \odot \sqrt{\lambda_{y_i,+}}) V_{y_i}^\top$.
         2. *Global-prototype augmentation* (bổ sung cho lớp vắng mặt/hiếm dưới label skew, theo `prototype_cov_matrix_generate_features.py`): lấy mẫu từ các lớp quan sát được $c \in \mathcal{C}_g$ quanh $\bar{\mu}^c$: $\tilde{z}_c^{\mathrm{glob}} = \bar{\mu}^c + \eta_{\mathrm{scale}} (\epsilon_c \odot \sqrt{\lambda_{c,+}}) V_c^\top$.
       - Tổng hàm mục tiêu:
         $$\mathcal{L} = \mathcal{L}_{\mathrm{real}} + w_{\mathrm{aug}}\,\ell_{\mathrm{CE}}(\mathrm{head}(\tilde{z}), \tilde{y})$$

### 1.3. Những thành phần của `2025CVPR_GGEUR/` bị loại bỏ để đồng bộ với `system/`

- Loại bỏ hoàn toàn `open_clip` (`ViT-B-32`) và mọi bước trích xuất/nạp file `.npy` ngoại tuyến (`data_distribution_*.py`, `client_class_cross_index.py`, `client_class_clip_features2tensor.py`).
- Loại bỏ kiến trúc `MyNet` chỉ có 1 lớp tuyến tính kèm `F.softmax` trước `CrossEntropyLoss`; thay bằng `BaseHeadSplit(base, head)` từ CNN 2 tầng + FC 512 chiều của `system/`.
- Loại bỏ `Adam(lr=0.001)`, `batch_size=64`, `local_epochs=10` và cơ chế tự chọn `best_local_model` theo tập train/val nội bộ; thay bằng `SGD`, `self.learning_rate`, `self.batch_size`, `self.local_epochs` kế thừa từ `Client`.
- Loại bỏ đường dẫn cứng `./CIFAR-10/...` và `matplotlib.pyplot.show()`.

### 1.4. Bộ siêu tham số mặc định đề xuất cho kịch bản Label Skew trong `system/`

| Tham số | Cờ CLI trong `system/main.py` | Giá trị mặc định | Nguồn gốc / Vai trò |
|---|---|---|---|
| Ngưỡng chọn client hướng dẫn theo lớp | `--ggeur_threshold` | `1.0` *(hỗ trợ `0.8` như `client-guided_set.py`)* | `1.0` dùng toàn bộ client đóng góp trong cohort; `0.8` giữ top client chiếm 80% mẫu lớp |
| Hệ số ổn định đường chéo $\epsilon_{\mathrm{cov}}$ | `--ggeur_cov_eps` | `1e-6` | Tương ứng `jitter = 1e-6` trong `cov_matrix_generate_features.py` |
| Hệ số co giãn biên độ nhiễu $\eta_{\mathrm{scale}}$ | `--ggeur_noise_scale` | `1.0` | Hệ số nhân trên $\sqrt{\lambda_{c,+}}$ (1.0 = đúng biên độ hiệp phương sai gốc) |
| Trọng số loss đặc trưng tăng cường $w_{\mathrm{aug}}$ | `--ggeur_aug_weight` | `0.5` | Cân bằng CE giữa mẫu thực và đặc trưng tăng cường hình học |
| Số mẫu sinh thêm mỗi lớp toàn cục | `--ggeur_num_global_aug` | `1` | Số mẫu sinh quanh $\bar{\mu}^c$ mỗi minibatch cho các lớp $c \in \mathcal{C}_g$ (với `C=100..200`, có thể subsample `min(C, batch_size)` lớp/step để giữ thời gian ổn định) |
| Tăng cường quanh mẫu thực cục bộ | `--ggeur_local_aug` | `True` (`action='store_true'` hoặc `int` 1/0) | Sinh $\tilde{z}_i^{\mathrm{loc}}$ quanh `sg[rep]` theo hiệp phương sai toàn cục $\bar{\Sigma}^{y_i}$ |
| Hệ số phóng đại top-10 trị riêng lớn nhất | `--ggeur_eig_scale` | `1.0` | Mặc định `1.0` theo *Single Domain* (`cov_matrix_generate_features.py`); đặt `>1.0` nếu muốn mở rộng theo *Multi Domain* |

---

## 2. Sơ đồ ánh xạ từ `2025CVPR_GGEUR/` sang `system/`

### 2.1. Bảng ánh xạ hàm và cấu trúc file

| Mã nguồn gốc `2025CVPR_GGEUR/` | File đích trong `system/` | Hàm / Lớp mới & ánh xạ chi tiết |
|---|---|---|
| `calculate_mean`, `calculate_covariance` (`clip_tensor2aggregate_covariance_matrix.py`) | `system/utils/ggeur_utils.py` | `compute_local_class_moments(features_by_class, feat_dim)` $\rightarrow$ `{c: {'mean', 'cov', 'count'}}` trên CPU |
| `analyze_class_distribution` (`client-guided_set.py`) | `system/utils/ggeur_utils.py` | `select_guided_clients_for_class(contributing, threshold)` lọc theo `count` giảm dần đến ngưỡng `threshold` |
| `process_multiple_appearances`, `process_single_appearance` (`clip_tensor2aggregate_covariance_matrix.py`) | `system/utils/ggeur_utils.py` | `aggregate_global_covariances(local_stats_list, num_classes, threshold, prev_geometry)` tính $\bar{\mu}^c, \bar{\Sigma}^c$ bằng Law of Total Covariance |
| `nearest_pos_def`, `generate_new_samples` (`cov_matrix_generate_features.py`) | `system/utils/ggeur_utils.py` | `decompose_class_covariances(pooled_moments, cov_eps, eig_scale, device)` chạy `torch.linalg.eigh`, kẹp $\ge 0$, trả về factor lấy mẫu $B_c = V_c \operatorname{diag}(\sqrt{\lambda_{c,+}})$ trên CPU; `sample_ggeur_features(...)` sinh $\tilde{z}$ trên GPU ở mỗi minibatch |
| Vòng lặp client trong `FL_MLP_*.py` | `system/flcore/clients/clientggeur.py` | `class clientGGEUR(Client)`: kế thừa `SGD`, `load_train_data()`, `load_test_data()`, `test_metrics()`, `train_metrics()`; tách `self.base`/`self.head`; thêm `set_geometry()`, `train()`, `extract_local_moments()` |
| `federated_averaging` & vòng server trong `FL_MLP_*.py` | `system/flcore/servers/serverggeur.py` | `class GGEUR(Server)`: kế thừa `select_clients()`, `send_models()`, `aggregate_parameters()`, `evaluate()`, `save_results()`; triển khai vòng lặp theo đúng thứ tự `serverscd.py` (train $\rightarrow$ receive $\rightarrow$ aggregate model + geometry $\rightarrow$ broadcast $\rightarrow$ evaluate) |
| Tham số & khởi tạo server | `system/main.py` | Import `GGEUR`, thêm `elif algo_name in ["ggeur"]:` gọi `split_base_head(args.model)` và `GGEUR(args, i)`, thêm nhóm cờ `--ggeur_*` |

### 2.2. Chi tiết luồng dữ liệu & thuộc tính kế thừa

1. **`system/flcore/clients/clientggeur.py` (`clientGGEUR(Client)`):**
   - Kế thừa toàn bộ thuộc tính tối ưu hóa (`self.optimizer`, `self.loss`, `self.learning_rate`, `self.batch_size`, `self.local_epochs`) từ `Client` (`clientbase.py`).
   - Tách `self.base = self.model.base`, `self.head = self.model.head` (fallback `features`/`classifier` giống `clientimpro.py`, `clientgmkd.py`).
   - `set_geometry(self, global_geometry)`: nhận `{c: {'mean': Tensor[d], 'factor': Tensor[d, d], 'count': int}}` và cache sẵn tensor trên `self.device` (`self.geo_classes`, `self.geo_means`, `self.geo_factors`, `self.class_to_geo_idx`) để dùng nhanh trong `train()`. *(Lưu ý: `factor` của 100–200 lớp có thể chiếm ~100–210 MB; giữ ở `float32` và giải phóng/cập nhật tại chỗ mỗi vòng).*
   - `extract_local_moments(self)`: đặt `self.model.eval()`, duyệt `trainloader` (có fallback `drop_last=False` nếu `len(trainloader) == 0`), tính `mean`, `cov` ($d\times d$), `std` ($\sqrt{\operatorname{diag}(\text{cov})}$) và `count` cho `self.local_moments` và `self.local_stats` (giúp `utils/motivation_metrics.py` tái sử dụng trực tiếp không cần forward lại).

2. **`system/flcore/servers/serverggeur.py` (`GGEUR(Server)`):**
   - Trong `train(self)` (lặp `for i in range(self.global_rounds + 1):`, đồng nhất với `serverscd.py` và `servercdwa.py`):
     1. `self.selected_clients = self.select_clients()`
     2. `for client in self.selected_clients: client.train()`
     3. `self.receive_models_and_moments()`
     4. `self.aggregate_parameters()` (FedAvg trọng số `train_samples`)
     5. `pooled = aggregate_global_covariances(...)`
     6. `self.global_geometry = decompose_class_covariances(pooled, ...)`
     7. Cập nhật `self.global_protos = {c: v['mean'] ...}` cho `compute_motivation_metrics`
     8. `self.send_models()` và `self.send_geometry()` tới tất cả `self.clients`
     9. `if i % self.eval_gap == 0: self.evaluate()` (đánh giá $A_{\mathrm{local}}$ trên mô hình toàn cục sau broadcast).

3. **`system/main.py`:**
   - Thêm `from flcore.servers.serverggeur import GGEUR` (~dòng 25).
   - Thêm nhánh `elif algo_name in ["ggeur"]:` (~dòng 225) dùng `args.model = split_base_head(args.model)`.
   - Thêm nhóm `# GGEUR Hyperparameters` (~dòng 462) với các cờ `--ggeur_threshold`, `--ggeur_cov_eps`, `--ggeur_noise_scale`, `--ggeur_aug_weight`, `--ggeur_num_global_aug`, `--ggeur_local_aug`, `--ggeur_eig_scale`, `--ggeur_max_aug_classes`.

---

## 3. Danh sách điểm cần lưu ý & xử lý biên

| Tình huống biên | Giải pháp kỹ thuật |
|---|---|
| **Vòng `i = 0` khi chưa có `global_geometry`** | `self.has_global_geometry = False` $\Rightarrow$ client chỉ huấn luyện $\mathcal{L}_{\mathrm{CE}}$ trên dữ liệu thực; từ vòng `i >= 1` bắt đầu bật tăng cường hình học. |
| **Lớp chưa xuất hiện ở vòng $t$ (`\|S_c^t\| == 0`)** | `aggregate_global_covariances` giữ lại thống kê vòng trước nếu lớp đó đã từng xuất hiện trong `prev_geometry`; nếu chưa từng xuất hiện trên bất kỳ client nào thì bỏ qua cho đến khi được quan sát. |
| **Lớp chỉ có 1 mẫu trên client ($n_k^c = 1$)** | Trong `compute_local_class_moments`: không chia `n - 1`; khi `n_k^c == 1`, đặt trực tiếp `cov = torch.zeros(d, d)` (độ phân tán nội client bằng 0). Khi gộp trên server qua Law of Total Covariance, nếu có từ 2 client trở lên có lớp $c$ với mean khác nhau, số hạng giữa các client $(\mu_k^c - \bar{\mu}^c)(\mu_k^c - \bar{\mu}^c)^\top$ vẫn tạo hiệp phương sai hợp lệ. |
| **Ổn định số học khi phân rã `eigh` trên ma trận $512 \times 512$** | 1) Đối xứng hóa cưỡng bức: `cov = 0.5 * (cov + cov.T)`.<br>2) Cộng nhiễu đường chéo: `cov = cov + cov_eps * I_d` (`cov_eps = 1e-6`).<br>3) Gọi `eigvals, eigvecs = torch.linalg.eigh(cov)` (trên `float32`/`float64` nếu cần; hỗ trợ fallback sang `cpu` hoặc tăng jitter `1e-5 -> 1e-4` nếu lỗi hội tụ CUDA `cusolver`).<br>4) Kẹp trị riêng âm về `0`: `eigvals = torch.clamp(eigvals, min=0.0)` trước khi lấy `torch.sqrt(eigvals)` để tạo nhân tử $B_c = V_c \operatorname{diag}(\sqrt{\lambda_{c,+}})$. |
| **Bộ nhớ & tốc độ với dataset nhiều lớp (CIFAR-100, Tiny-ImageNet)** | Với 200 lớp $\times 512 \times 512$, giữ tensor hiệp phương sai lưu trữ trên **CPU** và chỉ đưa `factor` của các lớp được dùng (hoặc stack tensor $(C_g, d, d)$ nếu vừa VRAM; 200 $\times$ 512 $\times$ 512 $\times$ 4B $\approx 200$ MB, hoàn toàn vừa GPU 6–24GB nhưng cần tránh nhân bản thừa qua `deepcopy` nhiều lần). Ở nhánh global prototype augmentation trên minibatch, giới hạn tối đa `--ggeur_max_aug_classes` (mặc định `min(num_classes, 32)`) mẫu lớp ngẫu nhiên mỗi step để giữ chi phí forward qua `head` ổn định. |
| **Client có tổng mẫu `< batch_size`** | Khi `len(self.load_train_data()) == 0`, `extract_local_moments()` tự fallback sang `DataLoader(..., drop_last=False)` để vẫn thu được thống kê hợp lệ. |
| **Chuẩn hóa số lần cập nhật giữa các baseline** | Giống `FedSCD` và `FedCDWA`, vòng lặp `for i in range(self.global_rounds + 1):` đánh giá sau broadcast; khi chạy `-gr 99` sẽ cho đúng 100 lần cập nhật (hoặc `-gr 100` cho 101 lần khớp bảng của bài báo). |

---

## 4. Lệnh chạy kiểm thử nhanh sau khi hoàn tất Giai đoạn 2

Sau khi bạn duyệt kế hoạch này và tôi triển khai xong code trong `system/`, chạy kiểm thử nhanh 5 vòng trên `CIFAR-10` ($\alpha=0.5$, `seed=2006`, CNN chuẩn repo) từ `C:\FedSCD\system`:

```powershell
Set-Location C:\FedSCD\system
python main.py -algo GGEUR -data Cifar10 -nb 10 -m cnn -nc 20 -jr 1.0 --noniid -alpha 0.5 -gr 5 -ls 1 -lbs 32 -lr 0.01 -sd 2006 -eg 1 --no_tsne -go smoke_ggeur
```

Tiêu chí đạt kiểm thử:
1. Ma trận hiệp phương sai $512 \times 512$ tính và phân rã `eigh` ổn định, không phát sinh `NaN`/`Inf` hoặc lỗi `LinAlgError`.
2. `rs_test_acc` ghi đủ 6 giá trị (`gr + 1`) vào `../results/Cifar10_GGEUR_smoke_ggeur_0.h5`.
3. Thời gian mỗi round và mức sử dụng VRAM nằm trong ngưỡng hợp lý.
