# FedSCD cấu hình C — tổng hợp model và statistics trên server

Chọn `--algorithm FedSCD-Avg` để bật cấu hình C. Chọn `--algorithm FedSCD` để chạy cấu hình A mặc định. So sánh C với A trả lời câu hỏi **thêm bước chia sẻ trọng số có giúp ích khi các client đã dùng statistics của FedSCD hay không?**

## Một round diễn ra như thế nào?

1. Server chọn nhóm client cho round. Mỗi client trong nhóm huấn luyện encoder và classifier head, rồi dùng encoder cục bộ vừa cập nhật để tính `mean`, `std`, `count` cho từng lớp.
2. Server lấy hai loại dữ liệu từ chính nhóm đó. Với **model**, mỗi tensor tham số của encoder và head được lấy trung bình theo `client.train_samples`. Với **statistics**, hàm `proto_aggregation_scd` gộp theo số mẫu của **từng lớp**, tính độ lệch chuẩn từ phương sai trong và giữa các client, rồi áp dụng EMA khi có thống kê từ round trước.
3. Ở cấu hình C, server gửi tham số tổng hợp và bộ `mean, std, count, phi` về **tất cả client**, kể cả client đứng ngoài round. Ở cấu hình A, server chỉ gửi bộ statistics. Server đánh giá trên tập test cục bộ theo lịch `eval_gap`, sau khi gửi xong. Ở lượt huấn luyện kế tiếp, client C bắt đầu từ tham số đã nhận và dùng statistics theo lịch warm-up của FedSCD.

Model ở đây gồm các tensor do `model.parameters()` trả về, bao gồm `weight` và `bias` của cả encoder và head. Optimizer tiếp tục ở client. Nếu backbone dùng BatchNorm, các buffer như `running_mean` và `running_var` cũng ở lại từng client. [Vòng lặp server](system/flcore/servers/serverscd.py) · [Phép trung bình trọng số](system/flcore/servers/serverbase.py) · [Cập nhật tham số client](system/flcore/clients/clientbase.py) · [Huấn luyện FedSCD](system/flcore/clients/clientscd.py)

## Kiểm tra phép tổng hợp trên CPU

Từ thư mục gốc dự án, dùng môi trường Python có các thư viện huấn luyện của FedSCD.

```powershell
Set-Location system
python -m unittest -v test_fedscd_model_aggregation
```

Bài test dùng đầu ra cục bộ cố định để kiểm tra server qua hai round. Hai client tham gia có 10 và 30 mẫu train. Client thứ ba có 50 mẫu, chỉ nhận kết quả.

| Đại lượng | Dữ liệu hai client gửi | Giá trị cần quan sát |
|---|---|---|
| Tham số encoder và head | Giá trị 2 và 6, trọng số 10 và 30 | C cho `(10×2 + 30×6)/40 = 5` trên server và cả ba client. A giữ giá trị riêng của từng client. |
| Mean của lớp 0 | Mean 3 và 6, số mẫu lớp 0 là 4 và 2 | Cả A và C cho `(4×3 + 2×6)/6 = 4`. |
| Std và count của lớp 0 | Std cục bộ đều bằng 1 | Std gộp bằng `√3`, count bằng 6. |

Test kiểm tra trạng thái sau khi gửi, ngay trước khi đánh giá, và lúc client bắt đầu round kế tiếp. [Mã kiểm thử](system/test_fedscd_model_aggregation.py)

**Kết quả kiểm tra ngày 03/12/2026.** Bài test trên đã đạt cho cả A và C. Một lần chạy riêng qua `main.py` cũng hoàn tất hai round cho mỗi cấu hình trên CPU, với Python 3.13.14, PyTorch 2.15.0 và NumPy 2.5.5. Đầu vào là ảnh nhiễu tổng hợp kích thước 1 × 28 × 28, sinh bằng `numpy.random.default_rng(2006)`. Hai client có 8 và 12 mẫu cho mỗi tập train và test, nhãn lặp tuần tự qua ba lớp. Hai lần chạy dùng cùng đối số dưới đây, chỉ đổi tên thuật toán.

```text
--dataset synthetic_mnist --device cpu --num_clients 2 --num_classes 3 --model cnn --global_rounds 1 --local_epochs 1 --batch_size 4 --seed 2006 --goal smoke
```

Mỗi cấu hình đã ghi được hai giá trị hữu hạn cho cả `rs_test_acc` và `rs_train_loss` vào file HDF5 riêng trong thư mục tạm. Kết quả này xác nhận luồng train, tổng hợp, đánh giá và lưu file. Hiệu quả trên CIFAR-10 vẫn cần đo bằng thực nghiệm bên dưới.

## Chạy đối chứng A và C trên dữ liệu thật

Từ thư mục `system`, dùng cùng partition, seed, model, số round và các siêu tham số của lần chạy FedSCD cần đối chiếu. Ví dụ dưới đây giả sử đã có partition CIFAR-10 tại `dataset/Cifar10/20/False_True_0.5/` với hai thư mục `train` và `test`. Thay các đối số cho khớp với partition thực tế. Một mã `goal` mới cho mỗi cặp lệnh giúp giữ riêng kết quả.

```powershell
$runGoal = 'modelagg_' + [guid]::NewGuid().ToString('N')
$common = @('--dataset','Cifar10','--num_classes','10','--num_clients','20',
            '--model','cnn','--noniid','--alpha','0.5','--seed','2006',
            '--global_rounds','99','--eval_gap','1','--goal',$runGoal)
python main.py --algorithm FedSCD @common
python main.py --algorithm FedSCD-Avg @common
```

Vòng lặp chạy từ 0 đến `global_rounds`, nên `99` tương ứng với 100 lần cập nhật. Trong thư mục `results`, hai file HDF5 mang tên thuật toán và cùng mã `goal`. So `rs_test_acc` ở cùng round, chẳng hạn round 99, rồi tính `100 × (acc_C − acc_A)` để được chênh lệch theo **điểm phần trăm**. Khi đánh giá hiệu quả, lặp lại phép so sánh với các seed ghép cặp. C cũng truyền thêm một bản tham số model cho mỗi lượt gửi lên và mỗi lượt gửi xuống.
