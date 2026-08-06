# Tài Liệu Kỹ Thuật Chi Tiết - Neural Machine Translation (Zh-Vi)

## Cấu trúc thư mục mới

Dự án đã được tái cấu trúc theo layout module hóa:

- data/ : dữ liệu thô, dữ liệu đã xử lý và dữ liệu bên ngoài
- configs/ : các file cấu hình YAML
- checkpoints/ : checkpoint và mô hình đã train
- logs/ : log và artifact huấn luyện
- src/ : code chính được chia theo data, models, trainers và utils
- tests/ : tests cho pipeline dữ liệu và mô hình

## Chạy dự án

```bash
python train.py
```

```bash
python evaluate.py
```

## Test

```bash
pytest -q
```

---

Dự án này là một hệ thống Neural Machine Translation (Dịch Máy Thần Kinh) cho cặp ngôn ngữ Tiếng Trung - Tiếng Việt. Đặc biệt, hệ thống được thiết kế và tối ưu hoá để **hoạt động cực kỳ hiệu quả trên dữ liệu tài nguyên thấp (Low-Resource Datasets)**. 

Bằng cách sử dụng mô hình Seq2Seq với cơ chế Attention kết hợp cùng các kỹ thuật regularization mạnh mẽ (như R-Drop, Label Smoothing) và thuật toán tối ưu phẳng SAM Optimizer, dự án đạt được chất lượng dịch vượt trội mà không cần dùng đến các lượng dữ liệu khổng lồ hay mô hình hàng tỷ tham số.

**Kết quả đánh giá:** Hệ thống đạt điểm **SacreBLEU: 32.9** trên tập kiểm thử (Test Set), một con số ấn tượng so với kích thước giới hạn của dữ liệu.

### Thông số tập dữ liệu (Dataset Specifications)

| Tập dữ liệu | Số lượng câu | Mô tả |
| :--- | :--- | :--- |
| **Train** | 25,648 | Tập dữ liệu huấn luyện song ngữ (Zh-Vi) |
| **Test** | 6,413 | Tập dữ liệu kiểm thử độc lập dùng để dự đoán |
| **Vocab Size** | 3,000 | Giới hạn số lượng token BPE cho cả bộ Tiếng Trung và Tiếng Việt |

Trong bản cập nhật mới nhất, cấu trúc mã nguồn đã được tách ra thành nhiều file khác nhau theo nguyên tắc hướng đối tượng và module hóa để dễ quản lý. Dưới đây là giải thích chi tiết về quy trình chạy của toàn bộ hệ thống.


---

## 1. Config (Cấu Hình Hệ Thống)
Tất cả cấu hình được quản lý tập trung tại file `config.py`.
- **Tham số dữ liệu:** Đường dẫn file train (`TRAIN_SRC`, `TRAIN_TGT`) và file test.
- **Siêu tham số mô hình (Hyperparameters):** 
  - Kích thước từ vựng (`VOCAB_SIZE = 3000`).
  - Chiều dài nhúng (`EMB_SIZE = 768`) và Hidden State (`HID_SIZE = 1408`).
  - `MAX_LEN = 40`: Cắt độ dài câu tối đa để tiết kiệm chi phí tính toán.
- **Tham số Training:** `BATCH_SIZE = 128`, số vòng đời huấn luyện (`EPOCHS = 50`), và Learning Rate (`LR = 5e-4`).

---

## 2. Preprocessing Data (Tiền Xử Lý Dữ Liệu)
Giai đoạn này xử lý văn bản thô để đưa vào không gian vector mà mô hình có thể hiểu, thực hiện qua file `tokenizer.py` và `dataset.py`:
- **BPE Tokenizer (SentencePiece):** Thay vì tách từ theo khoảng trắng (hoàn toàn vô dụng với tiếng Trung và dễ vỡ với tiếng Việt), hệ thống huấn luyện bộ **SentencePiece (BPE)** để tự động nhận diện các sub-word (âm tiết) phổ biến với tập từ vựng là 3000. Cả tiếng Trung và tiếng Việt đều có tokenizer riêng rẽ (`spm_zh` và `spm_vi`).
- **Thêm token đặc biệt:** Các token BOS (`id=2`, bắt đầu câu) và EOS (`id=3`, kết thúc câu) được tự động gá vào hai đầu của chuỗi token. PAD (`id=0`) và UNK (`id=1`) cũng được khởi tạo để chống nhiễu.
- **Dataset & Dataloader:** Bơm thêm chuỗi Padding (số 0) cho các câu có độ dài ngắn khác nhau để đồng bộ về một chiều dài chung lớn nhất trong cùng 1 Batch (`collate_fn`). Quá trình này giúp đưa qua GPU dạng ma trận hình học chuẩn, tránh lãng phí bộ nhớ.

---

## 3. Data Augmentation (Tăng Cường Dữ Liệu)
Thay vì sử dụng các phương pháp tăng cường dữ liệu văn bản truyền thống (như thay từ đồng nghĩa, dịch ngược) dễ làm hỏng ngữ nghĩa câu, hệ thống áp dụng các kỹ thuật "Data Augmentation" tiên tiến trực tiếp trong quá trình huấn luyện:
- **Label Smoothing (Tăng cường trên Nhãn):** Thay vì sử dụng nhãn cứng (one-hot vector) với xác suất 100% cho từ đúng và 0% cho từ sai, hệ thống thiết lập `label_smoothing=0.1` trong hàm Loss. Việc này làm "mờ" nhẹ nhãn gốc, biến xác suất đúng thành 90% và chia 10% còn lại cho tất cả các từ khác trong từ điển. Kỹ thuật này coi như tạo ra các nhãn nhiễu, ép mô hình không được học thuộc vẹt hay quá tự tin vào một đáp án duy nhất, giúp tăng sức đề kháng trước noise trong dữ liệu.
- **R-Drop (Tăng cường trên Đặc trưng ngầm):** Đây là một dạng "Data Augmentation từ bên trong mô hình". Cùng một batch dữ liệu, hệ thống đưa qua hàm forward của mạng mô hình **2 lần**. Nhờ lớp `nn.Dropout(0.3)`, mỗi lần chạy dữ liệu đi qua một nhánh mạng nơ-ron khác nhau, qua đó sinh ra 2 phân phối dự đoán khác nhau (P và Q) từ cùng 1 câu. Việc này giống như tạo ra vô số "phiên bản" ảo của một câu, tăng khả năng kháng nhiễu và sức mạnh tổng quát hoá cho Neural Network.

---

## 4. Model (Kiến Trúc Mô Hình)
Được triển khai trong `model.py`, đây là trái tim của hệ thống, xây dựng dựa trên kiến trúc **Seq2Seq RNN** kết hợp **Attention**.
- **Encoder (Mã hóa):** Sử dụng mạng RNN chuẩn GRU (Gated Recurrent Unit) để đọc lần lượt từng từ tiếng Trung, ghi nhớ và nén thông tin đó thành `Encoder Outputs` (chứa ngữ cảnh của toàn bộ câu).
- **Bahdanau Attention:** Đóng vai trò như một chiếc "kính lúp" nhắm mục tiêu. Ở mỗi bước nhả từ tiếng Việt, Attention sẽ quét lại ngược toàn bộ câu tiếng Trung để xem từ nào đang có ý nghĩa liên quan nhất tới bước dịch hiện tại, tạo ra **Context Vector**.
- **Decoder (Giải mã):** Mạng GRU của Decoder nhận vào từ tiếng Việt vừa dịch trước đó, kết hợp cùng `Context Vector` (của Attention) để sinh ra từ tiếp theo một cách chuẩn xác. Vòng lặp sinh tiếp diễn cho đến khi tự trả ra token `<EOS>` (End Of Sentence).

---

## 5. Quá trình Train (Huấn Luyện)
Toàn bộ logic tối ưu quá trình Train nằm ở `trainer.py` và `optimizer.py`, kết hợp nhiều công nghệ đỉnh cao:
- **SAM Optimizer (Sharpness-Aware Minimization):** Thuật toán tối ưu chống overfitting ưu việt. Ở mỗi bước, SAM đi tìm một điểm lân cận "xấu nhất", tính Gradient ở chỗ xấu đó rồi mới lùi về cập nhật trọng số chính thức. Nó ép mô hình tìm đến vùng "Flat Minima" - khu vực mà dù dữ liệu Test có hơi sai khác biệt, hàm loss cũng không bị dội lên cao.
- **R-Drop Loss:** Đây là sự kết hợp giữa Cross Entropy (đã tích hợp Label Smoothing) và *Kullback-Leibler Divergence (KL-Div)*. KL-Div sẽ tìm cách phạt sự chênh lệch giữa 2 phân phối P và Q sinh ra từ Data Augmentation. Bằng cách kéo P và Q lại sát vào nhau, mô hình bị ép phải có độ ổn định và nhất quán cao nhất.
- **Dynamic Teacher Forcing:** Trong 15 Epoch đầu tiên (`RLOSS_EPOCH = 15`), mạng được "cầm tay chỉ việc", mớm mồi 100% đáp án thật để đưa vào bước Decoder tiếp theo. Sau Epoch 15, mồi được giảm dần theo hàm suy giảm cực nhanh `0.95 ^ epoch` ép Decoder phải tự mình đứng vững, sát với thực tế khi dịch.

---

## 6. Inference (Quá trình Dự Đoán/Dịch)
Triển khai trong `inference.py`. Thay vì đưa vào mô hình và nhắm mắt lấy bừa từ có tỷ lệ xuất hiện cao nhất ở mỗi bước dịch (Greedy Decoding), hệ thống áp dụng kỹ thuật tinh tế hơn là **Beam Search Decoding** để tìm kết quả tối ưu trên cả câu dài:
- Hệ thống luôn giữ lại Top `K` (ở đây Beam Width = 3) những giả thuyết (phân nhánh) tốt nhất cùng một lúc.
- Tại mỗi bước khi mạng sinh ra từ mới, thuật toán phân chia 3 nhánh này tiếp thành 9 nhánh tiếp theo, cộng dồn điểm xác suất tổng bằng hàm `log_softmax`, sau đó lại chắt lọc loại trừ và chỉ giữ nguyên 3 nhánh mạnh nhất.
- Cách làm rà soát này giúp triệt tiêu hoàn toàn các lỗi dở khóc dở cười như: "Lỡ dịch sai một từ ở đầu câu làm cấu trúc toàn bộ câu đi tong". Hệ quả là câu dịch sẽ mượt mà, lưu loát và đúng ngữ pháp tự nhiên.

---

## 7. Hướng dẫn chạy bằng Docker (Tutorial)

Để giúp việc chạy hệ thống dễ dàng và không lo bị xung đột môi trường hay lỗi phiên bản thư viện (Dependency Hell), hệ thống đã được cấu hình sẵn file `Dockerfile`. Bạn có thể huấn luyện và chạy dự đoán mô hình trên bất cứ máy tính nào theo các bước sau:

**Bước 1: Chuẩn bị môi trường**
- Đảm bảo máy tính/server của bạn đã cài đặt Docker.
- *(Tùy chọn nhưng cực kỳ khuyến nghị)* Nếu máy có card đồ họa GPU NVIDIA, hãy cài thêm `nvidia-docker` hoặc `nvidia-container-toolkit` để Docker có thể kích hoạt GPU tăng tốc quá trình train.

**Bước 2: Build Docker Image**
Mở terminal tại thư mục chứa source code (nơi có file `Dockerfile`) và chạy lệnh sau để build môi trường ảo (ở đây tôi đặt tên image là `nmt_zh_vi`):
```bash
docker build -t nmt_zh_vi .
```

**Bước 3: Chạy hệ thống (Run Container)**
Sau khi build xong, bạn khởi động hệ thống bằng một lệnh duy nhất. Chọn một trong hai lệnh dưới đây tùy theo việc bạn có GPU hay không:

*Cách 3.1: Chạy với GPU (Nhanh hơn rất nhiều, Khuyên dùng)*
```bash
docker run -it --rm --gpus all \
    -v $(pwd)/dataset:/app/dataset \
    -v $(pwd)/checkpoints:/app/checkpoints \
    -v $(pwd):/app \
    nmt_zh_vi
```

*Cách 3.2: Chạy thuần túy bằng CPU (Chậm hơn)*
```bash
docker run -it --rm \
    -v $(pwd)/dataset:/app/dataset \
    -v $(pwd)/checkpoints:/app/checkpoints \
    -v $(pwd):/app \
    nmt_zh_vi
```

**Giải thích các thông số quan trọng (Volume Mapping):**
- `--rm`: Kích hoạt tự động xóa vùng chứa container sau khi file `main.py` chạy xong để tránh làm đầy ổ cứng.
- `-v $(pwd):/app`: Tham số cực kì quan trọng. Dòng lệnh này liên kết (map) trực tiếp ổ cứng thực tế của bạn vào container. Nhờ vậy, dữ liệu từ `/dataset` được nạp vào, đồng thời khi mô hình huấn luyện xong, các file kết quả như `submission.zip` hay checkpoint trọng số `.pt` sẽ được lưu trực tiếp ngược ra thư mục trên máy bạn. Không có cờ này, mọi kết quả sau vài tiếng train sẽ biến mất khi container tắt!
