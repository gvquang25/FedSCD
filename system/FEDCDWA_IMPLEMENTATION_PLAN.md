# Kế hoạch Tích hợp FedCDWA vào `system/` (`FEDCDWA_IMPLEMENTATION_PLAN.md`)

Tài liệu này mô tả thiết kế kỹ thuật chi tiết để tích hợp **FedCDWA** (*Decoupled Federated Prototype Distillation with Hierarchical Wasserstein Aggregation*, ICML 2026) làm baseline trong thư mục `system/`, tuân thủ 100% giao thức thực nghiệm, chia kiến trúc, cấu trúc file và quy trình đánh giá của các thuật toán hiện có (`FedSCD`, `FedGMKD`, `FedImpro`, `FedPLVM`).

> **Trạng thái:** Chỉ lập kế hoạch — chưa tạo hoặc chỉnh sửa bất kỳ file `.py` nào cho đến khi được duyệt.

---

## 1. Sơ đồ ánh xạ kiến trúc, thuộc tính và vòng đời huấn luyện

### 1.1. Đồng bộ kiến trúc & siêu tham số chung từ `main.py` / `Client` / `Server`

- **Kiến trúc mô hình:** Không dùng `ResNet-18` ($d=32$) hay `Adam lr=0.001` của bài báo gốc FedCDWA. Trong `system/main.py`, nhánh `fedcdwa` gọi `split_base_head(args.model)` (giống `FedGMKD`, `FedImpro`, `FedPLVM`, `FedTGP`), bọc `FedAvgCNN` (2 lớp Conv $5\times 5$ + FC $512$-chiều) bằng `BaseHeadSplit(base, head)` trong `flcore/trainmodel/models.py`:
  - `self.base` (hoặc `self.model.base`): feature extractor xuất vector embedding $f_i(x) \in \mathbb{R}^{512}$.
  - `self.head` (hoặc `self.model.head`): linear classifier `nn.Linear(512, num_classes)` xuất logits $h_i(f) \in \mathbb{R}^K$.
- **Tối ưu hóa & phân hoạch dữ liệu cục bộ:** Kế thừa trực tiếp từ `Client` (`flcore/clients/clientbase.py`):
  - `self.optimizer`: `torch.optim.SGD(self.model.parameters(), lr=self.learning_rate)` (mặc định `lr=0.01`, không momentum/weight decay).
  - `self.batch_size` (`32`), `self.local_epochs` (`1`), `self.loss` (`nn.CrossEntropyLoss()`).
  - `self.load_train_data()` / `self.load_test_data()` đọc cùng phân hoạch Dirichlet trong `../dataset/`.

### 1.2. Bảng ánh xạ kế thừa từ `Client` và `Server`

| Thành phần `system/` | Lớp / Thuộc tính / Hàm gốc được tái sử dụng | Sử dụng trong FedCDWA |
|---|---|---|
| `flcore/clients/clientbase.py` (`Client`) | `self.model`, `self.device`, `self.num_classes`, `self.train_samples`, `self.test_samples`, `self.batch_size`, `self.learning_rate`, `self.local_epochs`, `self.loss`, `self.optimizer`, `self.learning_rate_scheduler`, `self.learning_rate_decay` | Giữ nguyên bộ tối ưu SGD, loss CE, lịch giảm LR và biến đếm thời gian (`train_time_cost`, `send_time_cost`) |
| `Client` methods | `load_train_data()`, `load_test_data()`, `set_parameters(model)`, `test_metrics()`, `train_metrics()` | Nạp dữ liệu chuẩn repo, đồng bộ trọng số `global_model` mỗi vòng và đánh giá $A_{\mathrm{local}}$ / AUC |
| `flcore/clients/clientgmkd.py` (tham chiếu mẫu) | Tách `self.base`, `self.head`; pattern `set_knowledge(...)` và `generate_knowledge()` ở `eval()` mode | `clientCDWA` dùng đúng pattern tách `base`/`head` và trích xuất `local_knowledge` sau khi train |
| `flcore/servers/serverbase.py` (`Server`) | `self.global_model`, `self.clients`, `self.selected_clients`, `self.uploaded_models`, `self.uploaded_weights`, `self.current_round`, `select_clients()`, `send_models()`, `aggregate_parameters()`, `evaluate()`, `save_results()` | Tái sử dụng chọn client, tổng hợp FedAvg, ghi log TensorBoard/WandB/HDF5 và `compute_motivation_metrics(self)` |
| `flcore/servers/serverscd.py` (`FedSCD`) | Vòng lặp `for i in range(self.global_rounds + 1):` với `self.evaluate()` đặt **sau** bước tổng hợp & broadcast | Đồng bộ chính xác thời điểm đánh giá $A_{\mathrm{local}}$ sau broadcast ở mỗi vòng |
| `utils/result_utils.py` | `print_experiment_config(self.args, self.times)`, `average_data(...)` | In bảng cấu hình đầu mỗi lần chạy và tổng hợp kết quả nhiều seed |

### 1.3. Luồng thực thi chuẩn 1 vòng giao tiếp (khớp `FedSCD`)

Để đảm bảo tổng số lần cập nhật và thời điểm đánh giá khớp hoàn toàn với `FedSCD` (`serverscd.py`):
- Chỉ số vòng lặp trong repo chạy `i = 0, 1, ..., self.global_rounds` (tương ứng $t = i + 1 \in \{1, \dots, T+1\}$ trong ký hiệu Algorithm 1 của bài báo FedCDWA):
  1. **Broadcast đầu vòng `i`:** Nếu `i > 0` (đã có `global_knowledge`), phát `(self.global_model, self.global_knowledge)` tới `self.clients`. Tại `i == 0` ($t = 1$), $\mathcal{K}^0 = \emptyset$.
  2. **Client Local Update (`client.train()`):**
     - `i == 0` ($\mathcal{C}_g = \emptyset$): chỉ tối ưu $\mathcal{L}_{\mathrm{CE}}$.
     - `i >= 1` ($\mathcal{C}_g \ne \emptyset$): tối ưu đầy đủ 4 thành phần $\mathcal{L}_{\mathrm{CE}} + \mathcal{L}_{\mathrm{KD}} + \mathcal{L}_{\mathrm{proto}} + \mathcal{L}_{\mathrm{var}}$.
     - Sau khi xong `local_epochs`, chuyển `eval()` trích xuất `local_knowledge` $(\mu_i^c, \sigma_i^c, p_i^c, |\mathcal{D}_i^c|)$ cho mọi $c \in \mathcal{C}_i$.
  3. **Server Nhận dữ liệu (`receive_models_and_knowledge()`):** Thu `client.model`, `client.train_samples`, và `client.local_knowledge` từ `self.selected_clients`.
  4. **Server Bước 1 & 2 (HWA):** Tổng hợp nội lớp $(\mu_g^c, \sigma_g^c, p_g^c)$ bằng trọng số Wasserstein thích ứng $w_i^c$ và tinh chỉnh liên lớp $(\tilde{\mu}_g^c, \tilde{\sigma}_g^c, \tilde{p}_g^c)$ qua Sliced Wasserstein top-$k_s$.
  5. **Server Bước 3 (Model Aggregation):** Trung bình hóa toàn bộ tham số mô hình $\theta_g^t = \sum_{i\in\mathcal{S}^t} \frac{|\mathcal{D}_i|}{N_{\mathrm{total}}}\theta_i^t$ qua `self.aggregate_parameters()`.
  6. **Server Bước 4 (Server-side Bidirectional Mutual Distillation, khi `i >= 1`):** Tinh chỉnh đầu phân loại toàn cục $h_g$ qua $E_s$ bước với $\eta_{\text{server}}$ và cập nhật lại $\{\tilde{p}_g^c\}$ trong $\mathcal{K}^t$.
  7. **Broadcast sau tổng hợp & Đánh giá (`evaluate`):** Gửi `self.global_model` và `self.global_knowledge` mới nhất về tất cả `self.clients` (đồng bộ mô hình đánh giá cho mọi client), sau đó gọi `if i % self.eval_gap == 0: self.evaluate()`.

---

## 2. Đặc tả toán học chính xác của FedCDWA

### 2.1. Client Local Knowledge (`eval()` mode sau local training)

Với mỗi lớp $c \in \mathcal{C}_i$ có trong tập mẫu $\mathcal{D}_i$ của client $i$:
- Tập embedding từ feature extractor: $\mathcal{F}_i^c = \{f_i(x; \theta_i^{fe}) : (x, y) \in \mathcal{D}_i^c\}$, với $f \in \mathbb{R}^d$ ($d = 512$).
- **Prototype trung bình lớp:**
  $$\mu_i^c = \frac{1}{|\mathcal{D}_i^c|} \sum_{f \in \mathcal{F}_i^c} f \in \mathbb{R}^d$$
- **Phương sai từng chiều (Element-wise Variance — Eq. 23, lưu ý là *variance*, không lấy căn bậc hai):**
  $$\sigma_i^c = \frac{1}{|\mathcal{D}_i^c|} \sum_{f \in \mathcal{F}_i^c} (f - \mu_i^c) \odot (f - \mu_i^c) \in \mathbb{R}_{\ge 0}^d$$
- **Soft prediction trung bình (Eq. 5):**
  $$p_i^c = \frac{1}{|\mathcal{D}_i^c|} \sum_{f \in \mathcal{F}_i^c} \mathrm{softmax}\!\left(\frac{h_i(f; \theta_i^{cls})}{T_c}\right) \in \mathbb{R}^K$$
- **Số mẫu lớp:** $n_{i,c} = |\mathcal{D}_i^c| \in \mathbb{Z}_{>0}$, cùng phân bố lớp cục bộ $Q_i = \left[\frac{|\mathcal{D}_i^0|}{|\mathcal{D}_i|}, \dots, \frac{|\mathcal{D}_i^{K-1}|}{|\mathcal{D}_i|}\right]$.

### 2.2. Client Local Objective (4 thành phần — Eq. 6, 7, 22, 24, 25)

- **Vòng đầu tiên ($t = 1$, tức `i == 0` khi $\mathcal{C}_g = \emptyset$):**
  $$\mathcal{L}(\mathcal{D}_i, \theta_i) = \mathcal{L}_{\mathrm{CE}}$$
- **Từ vòng $t \ge 2$ (`i >= 1` khi $\mathcal{C}_g \ne \emptyset$):**
  1. **Personalized Prototype Inference (Eq. 6):** Đưa các prototype toàn cục đã tinh chỉnh $\{\tilde{\mu}_g^c\}_{c \in \mathcal{C}_g}$ qua classifier head cục bộ $h_i(\cdot; \theta_i^{cls})$ (đang giữ gradient trên $\theta_i^{cls}$, còn $\tilde{\mu}_g^c$ và $\tilde{p}_g^c$ cố định/detached):
     $$Q_{\mathrm{proto}} = \mathrm{softmax}\!\left(\frac{h_i(\tilde{\mu}_g; \theta_i^{cls})}{T_c}\right) \in \mathbb{R}^{|\mathcal{C}_g| \times K}$$
  2. **Hàm mục tiêu tổng hợp trên mỗi minibatch $B$ (Eq. 25):**
     $$\mathcal{L} = \mathcal{L}_{\mathrm{CE}} + \frac{\xi}{|\mathcal{C}_g|}\sum_{c\in\mathcal{C}_g}\mathrm{KL}\!\left(Q_{\mathrm{proto}}[c,:] \,\|\, \tilde{p}_g^c\right) + \frac{\alpha}{|B^{\mathcal{C}_g}|}\sum_{(x,y)\in B^{\mathcal{C}_g}}\|f_i(x) - \tilde{\mu}_g^y\|_2^2 + \frac{\gamma}{|\mathcal{C}_B \cap \mathcal{C}_g|}\sum_{c\in\mathcal{C}_B \cap \mathcal{C}_g}\|\sigma_{i,B}^c - \tilde{\sigma}_g^c\|_2^2$$
     Trong đó:
     - $B^{\mathcal{C}_g} = \{(x, y) \in B : y \in \mathcal{C}_g\}$, $\mathcal{C}_B$ là tập lớp xuất hiện trong minibatch $B$.
     - $\sigma_{i,B}^c = \frac{1}{|B^c|}\sum_{x \in B^c}(f_i(x) - \bar{f}_{i,B}^c)^{\odot 2}$ là phương sai từng chiều cấp minibatch cho lớp $c$.
     - **Lưu ý cài đặt PyTorch quan trọng:**
       - Chiều KL trong Eq. (7) là $\mathrm{KL}(P \,\|\, Q) = \sum_k P_k (\log P_k - \log Q_k)$ với $P = Q_{\mathrm{proto}}[c,:]$ và $Q = \tilde{p}_g^c$; nếu dùng `F.kl_div(input, target)`, đối số thứ nhất phải là $\log Q$ và đối số thứ hai là $P$ (hoặc viết tường minh hàm `kl_divergence_probs(p, q)` để tránh đảo ngược chiều).
       - Chuẩn $\| \cdot \|_2^2$ trong Eq. (22) và Eq. (24) là tổng bình phương trên chiều $d$ rồi chia trung bình theo số mẫu / số lớp (`(a - b).pow(2).sum(dim=-1).mean()`), không chia thêm cho $d$ như `F.mse_loss(..., reduction='mean')`.

### 2.3. Server 4 bước (theo đúng Algorithm 1)

- **Bước 1 — HWA Intra-class Wasserstein Barycenter (Eq. 11–16):**
  - Với mỗi client $i \in \mathcal{S}^t$, tính độ lệch phân phối so với phân phối đều $U = [1/K, \dots, 1/K]$:
    $$d_i = \|Q_i - U\|_2$$
  - Với mỗi lớp $c$ có $\mathcal{S}_c^t = \{i \in \mathcal{S}^t : c \in \mathcal{C}_i\}$ khác rỗng, tính tỷ lệ mẫu chuẩn hóa $n_i^c = \frac{|\mathcal{D}_i^c|}{\sum_{j \in \mathcal{S}_c^t} |\mathcal{D}_j^c|}$ và trọng số thích ứng:
    $$w_i^c = \frac{\mathrm{ReLU}(n_i^c - \zeta d_i + \epsilon)}{\sum_{j\in\mathcal{S}_c^t}\mathrm{ReLU}(n_j^c - \zeta d_j + \epsilon)}$$
    *(Nếu mẫu số $\le 10^{-12}$, fallback về $w_i^c = n_i^c$.)*
  - Tổng hợp:
    $$\mu_g^c = \sum_{i\in\mathcal{S}_c^t} w_i^c \mu_i^c,\qquad \sigma_g^c = \sum_{i\in\mathcal{S}_c^t} w_i^c \sigma_i^c,\qquad p_g^c = \sum_{i\in\mathcal{S}_c^t} w_i^c p_i^c$$

- **Bước 2 — HWA Inter-class Sliced Wasserstein Refinement (Eq. 17–21):**
  - Sinh $N_p = 256$ vector hướng đơn vị ngẫu nhiên $\{\theta_m\}_{m=1}^{N_p} \subset \mathbb{S}^{d-1}$.
  - Với hai Dirac measure $\delta_{\mu_g^c}$ và $\delta_{\mu_g^{c'}}$, khoảng cách 1D Wasserstein theo hướng $\theta_m$ là $|\theta_m^\top \mu_g^c - \theta_m^\top \mu_g^{c'}|$, suy ra ma trận khoảng cách Sliced Wasserstein trên các lớp quan sát được $c, c' \in \mathcal{C}_g$:
    $$D_{\mathrm{SW}}[c, c'] = \left(\frac{1}{N_p}\sum_{m=1}^{N_p}\left(\theta_m^\top(\mu_g^c - \mu_g^{c'})\right)^2\right)^{1/2}$$
  - Với mỗi $c \in \mathcal{C}_g$, chọn $k_{\mathrm{eff}} = \min(k_s, |\mathcal{C}_g| - 1)$ lân cận gần nhất $\mathcal{N}_c^{k_{\mathrm{eff}}} \subset \mathcal{C}_g \setminus \{c\}$ theo $D_{\mathrm{SW}}[c, \cdot]$ và trộn với hệ số $\lambda$:
    $$\tilde{\mu}_g^c = (1 - \lambda)\mu_g^c + \frac{\lambda}{k_{\mathrm{eff}}}\sum_{c'\in\mathcal{N}_c^{k_{\mathrm{eff}}}}\mu_g^{c'},\qquad \tilde{\sigma}_g^c = (1 - \lambda)\sigma_g^c + \frac{\lambda}{k_{\mathrm{eff}}}\sum_{c'\in\mathcal{N}_c^{k_{\mathrm{eff}}}}\sigma_g^{c'},\qquad \tilde{p}_g^c = (1 - \lambda)p_g^c + \frac{\lambda}{k_{\mathrm{eff}}}\sum_{c'\in\mathcal{N}_c^{k_{\mathrm{eff}}}}p_g^{c'}$$

- **Bước 3 — Model Parameter Aggregation (Eq. 3):**
  $$\theta_g^t = \sum_{i \in \mathcal{S}^t} \frac{|\mathcal{D}_i|}{N_{\mathrm{total}}} \theta_i^t,\qquad N_{\mathrm{total}} = \sum_{j \in \mathcal{S}^t} |\mathcal{D}_j|$$

- **Bước 4 — Server-side Bidirectional Mutual Distillation (khi $t \ge 2$, tức `i >= 1` — Eq. 8–10):**
  - Tính phân phối đồng thuận trên các client đóng góp lớp $c$:
    $$\overline{p}^c = \frac{1}{|\mathcal{S}_c^t|}\sum_{i\in\mathcal{S}_c^t} p_i^c \quad (c \in \mathcal{C}_g)$$
  - Cập nhật **chỉ phần classifier head** $h_g(\cdot; \theta_g^{cls,t})$ của `self.global_model` qua $E_s$ bước bằng SGD với learning rate $\eta_{\text{server}}$ để tối thiểu hóa:
    $$\mathcal{L}_{\mathrm{mutual}} = \frac{1}{|\mathcal{C}_g|}\sum_{c\in\mathcal{C}_g}\left[\mathrm{KL}(p_g^c \,\|\, \overline{p}^c) + \eta_s \mathrm{KL}(\overline{p}^c \,\|\, p_g^c)\right],\qquad p_g^c = \mathrm{softmax}\!\left(\frac{h_g(\tilde{\mu}_g^c; \theta_g^{cls,t})}{T_s}\right)$$
  - Kết thúc $E_s$ bước, tính lại $p_g^c$ cuối cùng (không gradient) và ghi đè $\tilde{p}_g^c \leftarrow p_g^c$ vào $\mathcal{K}^t$.

### 2.4. Bảng siêu tham số mặc định chuẩn bài báo

| Tham số toán học | Cờ CLI trong `main.py` | Giá trị mặc định |
|---|---|---|
| $\xi$ | `--cdwa_xi` | `0.08` |
| $\alpha$ | `--cdwa_alpha` | `0.4` |
| $\gamma$ | `--cdwa_gamma` | `0.2` |
| $T_c$ | `--cdwa_tc` | `0.7` |
| $T_s$ | `--cdwa_ts` | `0.7` |
| $\eta_s$ | `--cdwa_eta_s` | `0.5` |
| $\lambda$ | `--cdwa_lambda` | `0.4` |
| $N_p$ | `--cdwa_np` | `256` |
| $E_s$ | `--cdwa_es` | `10` |
| $\eta_{\text{server}}$ | `--cdwa_server_lr` | `0.015` |
| $k_s$ | `--cdwa_ks` | `None` (tự động: `5` nếu `num_classes <= 10`, `70` nếu `num_classes >= 100`, `min(70, max(5, num_classes // 2))` cho trường hợp trung gian) |
| $\zeta, \epsilon$ | `--cdwa_zeta`, `--cdwa_eps` | `0.4`, `0.2` (bài báo yêu cầu $\zeta > 0, \epsilon > 0$; có fallback về $n_i^c$) |

---

## 3. Thiết kế chi tiết từng file cần tạo / chỉnh sửa

### 3.1. `system/utils/cdwa_utils.py` (tạo mới)

Chứa toàn bộ hàm thuần toán học, không giữ state của client/server:
1. `kl_divergence_probs(p, q, eps=1e-8)`: Tính $\frac{1}{M}\sum_{m=1}^M \sum_{k=1}^K p_{m,k}\log\frac{p_{m,k}+\epsilon}{q_{m,k}+\epsilon}$ bảo toàn gradient trên bất kỳ đối số nào cần tối ưu (`p` ở client, cả `p` và `q` tương ứng trong `L_mutual` server).
2. `compute_client_distribution_skew(class_counts, total_samples, num_classes)`: Trả về $Q_i \in \mathbb{R}^K$ và $d_i = \|Q_i - U\|_2$.
3. `compute_batch_class_variances(features, labels, global_classes_set)`: Tính $\{\sigma_{i,B}^c\}_{c \in \mathcal{C}_B \cap \mathcal{C}_g}$ theo công thức `((f - mean_c) ** 2).mean(dim=0)` (với $|B^c|=1$ đặt $\sigma_{i,B}^c = \mathbf{0}$).
4. `compute_cdwa_client_loss(logits, features, labels, head_module, global_protos, global_vars, global_softs, xi, alpha, gamma, tc)`: Tính $\mathcal{L}_{\mathrm{CE}} + \mathcal{L}_{\mathrm{KD}} + \mathcal{L}_{\mathrm{proto}} + \mathcal{L}_{\mathrm{var}}$ từ các tensor toàn cục đã xếp chỉ mục theo $\mathcal{C}_g$.
5. `hwa_intra_class_aggregation(local_knowledge_list, num_classes, zeta=0.4, eps=0.2, prev_knowledge=None)`:
   - Thực hiện Eq. (12)–(16) cho từng lớp $c \in \{0, \dots, K-1\}$.
   - Nếu lớp $c$ vắng mặt ở vòng hiện tại (`|S_c^t| == 0`) nhưng đã có trong `prev_knowledge`, giữ lại trạng thái vòng trước để hỗ trợ trường hợp tham gia không đầy đủ (`join_ratio < 1.0`).
6. `compute_sliced_wasserstein_matrix(proto_matrix, num_projections=256, device='cpu')`:
   - Sinh ma trận chiếu đơn vị $\Theta \in \mathbb{R}^{d \times N_p}$ (`torch.randn` rồi `F.normalize(..., dim=0)`), tính `proj = proto_matrix @ Theta` ($|\mathcal{C}_g| \times N_p$), `diff = proj.unsqueeze(1) - proj.unsqueeze(0)`, trả về `D_sw = torch.sqrt((diff ** 2).mean(dim=-1) + 1e-12)`.
7. `hwa_inter_class_refinement(intra_knowledge, num_projections=256, ks=5, lam=0.4, device='cpu')`:
   - Xây `proto_matrix` cho tập lớp quan sát $\mathcal{C}_g$, tính $D_{\mathrm{SW}}$, loại bỏ chính $c$ (đặt đường chéo $= +\infty$), chọn `topk(k_eff, largest=False)`, trộn $(\tilde{\mu}_g^c, \tilde{\sigma}_g^c, \tilde{p}_g^c)$ theo Eq. (19)–(21).
8. `server_mutual_distillation(global_model, refined_knowledge, local_knowledge_list, ts=0.7, eta_s=0.5, server_steps=10, server_lr=0.015, device='cpu')`:
   - Tính $\overline{p}^c$ cho các lớp $c \in \mathcal{C}_g$ có đóng góp trong vòng (`|S_c^t| > 0`).
   - Tách `head` từ `global_model` (`global_model.head` hoặc `global_model.classifier` hoặc fallback), tạo optimizer SGD riêng trên `head.parameters()` với `lr=server_lr`, lặp `server_steps` lần tối thiểu hóa Eq. (10).
   - Sau vòng lặp, chạy forward `torch.no_grad()` một lần cuối cập nhật $\tilde{p}_g^c \leftarrow \mathrm{softmax}(h_g(\tilde{\mu}_g^c)/T_s)$ vào `refined_knowledge[c]['soft_pred']`.

### 3.2. `system/flcore/clients/clientcdwa.py` (tạo mới)

Kế thừa `Client` từ `flcore.clients.clientbase`:
- `__init__(self, args, id, train_samples, test_samples, **kwargs)`:
  - Gọi `super().__init__(...)`.
  - Tách `self.base` và `self.head` từ `self.model` theo đúng pattern `clientGMKD` (`base`/`head`, fallback `features`/`classifier`, cuối cùng `self.model`/`nn.Identity()`).
  - Đọc các tham số `cdwa_xi`, `cdwa_alpha`, `cdwa_gamma`, `cdwa_tc`.
  - Khởi tạo `self.global_knowledge = {}`, `self.local_knowledge = {}` và cache Tensor biểu diễn $\mathcal{C}_g$: `self.cg_classes`, `self.tensor_cg_protos`, `self.tensor_cg_vars`, `self.tensor_cg_softs`, `self.class_to_cg_idx` (hoặc lookup tensor kích thước `num_classes` cho `L_proto`).
- `set_knowledge(self, global_knowledge)`:
  - Lưu bản sao `global_knowledge` và dựng các tensor trên `self.device` cho những lớp có mặt trong $\mathcal{C}_g$. Nếu `global_knowledge` rỗng (vòng đầu), đặt `self.has_global_knowledge = False`.
- `train(self)`:
  - Nạp `trainloader = self.load_train_data()`, đặt `self.model.to(self.device)`, `self.model.train()`.
  - Với mỗi epoch / minibatch `(x, y)`:
    - Forward `rep = self.base(x)` (flatten nếu `dim > 2`), `logits = self.head(rep)`.
    - Nếu `not self.has_global_knowledge`: `loss = self.loss(logits, y)`.
    - Ngược lại: gọi `compute_cdwa_client_loss(...)` tính tổng 4 thành phần.
    - `self.optimizer.zero_grad()`, `loss.backward()`, `self.optimizer.step()`.
  - Nếu `self.learning_rate_decay`: `self.learning_rate_scheduler.step()`.
  - Gọi `self.extract_local_knowledge()` ở chế độ `eval()` để điền `self.local_knowledge`.
- `extract_local_knowledge(self)`:
  - Đặt `self.model.eval()`, duyệt qua `trainloader = self.load_train_data()` trong `with torch.no_grad():` (nếu `len(trainloader) == 0` thì fallback sang `DataLoader(..., drop_last=False)`).
  - Gom embedding $f_i(x)$ và `softmax(logits / self.tc)` theo từng nhãn $c$.
  - Tính `mean`, `var = ((feats - mean) ** 2).mean(dim=0)`, `soft_pred = softs.mean(dim=0)`, `count = feats.size(0)`.
  - Tính `class_counts` và `skew_dist` ($d_i$) lưu trong `self.local_knowledge = {'classes': ..., 'class_counts': ..., 'total_samples': ..., 'skew_dist': ...}`.

### 3.3. `system/flcore/servers/servercdwa.py` (tạo mới)

Kế thừa `Server` từ `flcore.servers.serverbase`:
- `__init__(self, args, times)`:
  - Gọi `super().__init__(args, times)`, `self.set_slow_clients()`, `self.set_clients(clientCDWA)`.
  - Đọc đầy đủ tham số `--cdwa_*` (tự động giải `ks = 5` nếu `num_classes <= 10`, `70` nếu `num_classes >= 100`).
  - Khởi tạo `self.global_knowledge = {}`, `self.global_protos = {}` (đồng bộ với `utils/motivation_metrics.py` để log margin/overlap tự động trong `evaluate()`).
- `train(self)`:
  - Gọi `print_experiment_config(self.args, self.times)`.
  - Vòng lặp `for i in range(self.global_rounds + 1):`:
    1. `self.selected_clients = self.select_clients()`
    2. Nếu `i > 0`: `self.send_models()` & `self.send_knowledge()` (hoặc thực hiện ở cuối mỗi vòng giống `serverscd.py` — đặt ở cuối mỗi vòng ngay trước `evaluate()` giúp vòng `i == 0` chạy ngay với `global_knowledge = {}` và sau vòng `0` mọi client nhận mô hình + knowledge rồi mới `evaluate()`, đảm bảo 100% đồng nhất với `serverscd.py`).
    3. `for client in self.selected_clients: client.train()`
    4. `self.receive_models_and_knowledge()`
    5. Bước 1 & 2: `intra = hwa_intra_class_aggregation(...)`, `self.global_knowledge = hwa_inter_class_refinement(intra, ...)`
    6. Bước 3: `self.aggregate_parameters()`
    7. Bước 4: Nếu `i >= 1` ($t \ge 2$): `self.global_knowledge = server_mutual_distillation(...)`
    8. Cập nhật `self.global_protos = {c: v['mean'].detach().cpu() for c, v in self.global_knowledge.items()}`
    9. Broadcast `(self.global_model, self.global_knowledge)` tới tất cả `self.clients`.
    10. `if i % self.eval_gap == 0: self.evaluate()`
  - Kết thúc vòng lặp: xử lý `final evaluation` nếu `global_rounds % eval_gap != 0`, in `Best accuracy`, gọi `log_server_summary(self)` và `self.save_results()`.

### 3.4. `system/main.py` (chỉnh sửa tối thiểu)

- **Import Server** (khoảng dòng 24):
  `from flcore.servers.servercdwa import FedCDWA`
- **Nhánh khởi tạo thuật toán trong `run(args)`** (khoảng dòng 220, ngay sau `fedgmkd`):
  ```python
  elif algo_name in ["fedcdwa", "cdwa"]:
      args.model = split_base_head(args.model)
      server = FedCDWA(args, i)
  ```
  Và cập nhật chuỗi trợ giúp trong thông báo lỗi `NotImplementedError` và `-algo --help`.
- **Nhóm tham số `argparse` (`# FedCDWA Hyperparameters`)** (khoảng dòng 447, ngay sau `# FedGMKD Hyperparameters`):
  Thêm `--cdwa_xi` (`0.08`), `--cdwa_alpha` (`0.4`), `--cdwa_gamma` (`0.2`), `--cdwa_tc` (`0.7`), `--cdwa_ts` (`0.7`), `--cdwa_eta_s` (`0.5`), `--cdwa_lambda` (`0.4`), `--cdwa_np` (`256`), `--cdwa_es` (`10`), `--cdwa_server_lr` (`0.015`), `--cdwa_ks` (`None`), `--cdwa_zeta` (`0.4`), `--cdwa_eps` (`0.2`).

---

## 4. Xử lý các trường hợp biên (Edge Cases)

| Trường hợp biên | Cách xử lý cụ thể |
|---|---|
| **Vòng 1 ($t = 1$, tức `i == 0`) khi $\mathcal{C}_g = \emptyset$** | `clientCDWA.has_global_knowledge` là `False`, client chỉ tối ưu $\mathcal{L}_{\mathrm{CE}}$ (Eq. 7). Trên server tại `i == 0`, bỏ qua Bước 4 (Mutual Distillation chỉ chạy từ `i >= 1`, tức $t \ge 2$ theo Algorithm 1 dòng 37). |
| **Lớp chỉ có 1 mẫu trên client (`|D_i^c| == 1`) hoặc 1 mẫu trong minibatch (`|B^c| == 1`)** | Không dùng `torch.var(..., unbiased=True)` (vì trả về `NaN` khi `n == 1`). Dùng công thức phương sai lệch (`unbiased=False` hoặc `(f - mean).pow(2).mean(dim=0)`): khi `n == 1`, kết quả chính xác bằng vector `0` ($\sigma_i^c = \mathbf{0}$, $\sigma_{i,B}^c = \mathbf{0}$), khớp đúng Eq. (23). |
| **Lớp có mặt trong dữ liệu nhưng vắng mặt ở vòng $t$ (`|S_c^t| == 0`, khi `join_ratio < 1.0`)** | Bước 1 giữ lại tri thức toàn cục của lớp $c$ từ vòng trước nếu đã từng quan sát (`prev_knowledge`); Bước 4 chỉ tính `L_mutual` trên các lớp có $\overline{p}^c$ mới hoặc giữ nguyên $\tilde{p}_g^c$ cho lớp không có báo cáo mới. |
| **Minibatch không chứa lớp nào thuộc $\mathcal{C}_g$ ($B^{\mathcal{C}_g} = \emptyset$ hoặc $\mathcal{C}_B \cap \mathcal{C}_g = \emptyset$)** | Thành phần $\mathcal{L}_{\mathrm{proto}}$ hoặc $\mathcal{L}_{\mathrm{var}}$ tương ứng trả về `0.0` (không chia cho `0`). |
| **$k_s \ge |\mathcal{C}_g|$ (hoặc $|\mathcal{C}_g| \le 1$)** | Trong Bước 2, đặt $k_{\mathrm{eff}} = \min(k_s, |\mathcal{C}_g| - 1)$. Nếu $|\mathcal{C}_g| \le 1$ (hoặc $k_{\mathrm{eff}} \le 0$), bỏ qua trộn liên lớp và giữ nguyên $(\mu_g^c, \sigma_g^c, p_g^c)$. |
| **Tổng trọng số $\mathrm{ReLU}(n_i^c - \zeta d_i + \epsilon) = 0$ trong Bước 1** | Nếu $\sum_{j \in \mathcal{S}_c^t} \mathrm{ReLU}(n_j^c - \zeta d_j + \epsilon) \le 10^{-12}$, tự động fallback về trọng số chuẩn hóa theo số lượng mẫu lớp $w_i^c = n_i^c = \frac{|\mathcal{D}_i^c|}{\sum_{j \in \mathcal{S}_c^t}|\mathcal{D}_j^c|}$ (hoặc $1/|\mathcal{S}_c^t|$ nếu tổng mẫu bằng 0). |
| **Client có tổng mẫu `< batch_size`** | `load_train_data()` mặc định có `drop_last=True`; nếu `len(trainloader) == 0`, fallback đọc lại với `drop_last=False` khi trích xuất `local_knowledge` để tránh rỗng. |
| **Ổn định số học của KL divergence** | Mọi xác suất đưa vào `log` đều được kẹp cận dưới `clamp(min=1e-8)` và chuẩn hóa tổng về `1.0` trước khi tính $\mathrm{KL}(p \,\|\, q)$, tránh `NaN`/`Inf` khi `softmax` bão hòa. |

---

## 5. Lệnh kiểm thử nhanh sau khi triển khai

Sau khi bạn duyệt kế hoạch và hoàn tất tạo 3 file mới + cập nhật `system/main.py`, chạy kiểm thử nhanh 5 vòng trên CIFAR-10 (`alpha = 0.5`, `seed = 2006`, `CNN` chuẩn repo) từ thư mục `system/`:

```powershell
Set-Location C:\FedSCD\system
python main.py -algo FedCDWA -data Cifar10 -nb 10 -m cnn -nc 20 -jr 1.0 --noniid -alpha 0.5 -gr 5 -ls 1 -lbs 32 -lr 0.01 -sd 2006 -eg 1 --no_tsne -go smoke_fedcdwa
```

Tiêu chí đạt cho lần chạy kiểm thử:
1. Không phát sinh lỗi shape, device mismatch hoặc `NaN`/`Inf` trong `rs_train_loss` và `rs_test_acc`.
2. Độ dài `rs_test_acc` bằng `6` (`gr + 1`, đánh giá sau broadcast tại các vòng `0..5`), khớp đúng quy ước của `FedSCD`.
3. Tạo được file kết quả `../results/Cifar10_FedCDWA_smoke_fedcdwa_0.h5`.
