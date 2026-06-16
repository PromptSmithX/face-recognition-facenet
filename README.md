# Realtime Face Recognition With FaceNet Embeddings

Project Python nhận diện khuôn mặt realtime bằng webcam cho bài tập môn học.
Project dùng pipeline **webcam enrollment + face identification**, không
fine-tune và không train lại model.

## Ý tưởng chính

- Dùng `MTCNN` từ `facenet-pytorch` để detect, crop và align khuôn mặt.
- Dùng `InceptionResnetV1(pretrained="vggface2")` để trích xuất face embedding.
- Khi enroll, webcam chụp vài mẫu khuôn mặt và lưu embedding vào `face_database.pkl`.
- Khi recognize, webcam quét mặt realtime, tạo embedding và so sánh với database bằng cosine similarity.
- Nếu điểm similarity cao nhất lớn hơn hoặc bằng `threshold`, chương trình hiển thị tên người.
- Nếu điểm similarity cao nhất nhỏ hơn `threshold`, chương trình hiển thị `Unknown`.

Lưu ý quan trọng: ảnh webcam chỉ dùng để tạo embedding database. Code không dùng
optimizer, không dùng loss, không gọi `loss.backward()` và không gọi
`optimizer.step()`. Model pretrained được giữ nguyên và chạy ở `eval mode`.

## Cài đặt

Nên dùng Python 3.10 hoặc 3.11 để tránh lỗi dependency với `facenet-pytorch`.

```bash
conda create -n faceid python=3.10
conda activate faceid
cd D:\DPL302m\landmark
pip install -r requirements.txt
```

`requirements.txt` đã pin các version tương thích với `facenet-pytorch` để tránh
lỗi NumPy/PyTorch khi dùng Python quá mới hoặc OpenCV bản mới kéo NumPy 2.x.

Lần chạy đầu tiên có thể cần internet để tải pretrained weights của
`InceptionResnetV1(pretrained="vggface2")`.

## Enroll người dùng bằng webcam

Chạy lệnh enroll, nhìn vào webcam, sau đó nhấn `SPACE` để chụp từng mẫu hợp lệ.
Nhấn `q` để thoát.

```bash
python main.py enroll --name "Huy Phan"
```

Enroll nhiều người:

```bash
python main.py enroll --name "Huy Phan" --samples 5
python main.py enroll --name "Hải" --samples 5
python main.py enroll --name "Qminh" --samples 5
python main.py enroll --name "Tùng" --samples 5
```

Nếu muốn enroll lại một người và xóa mẫu cũ của người đó:

```bash
python main.py enroll --name "Huy Phan" --samples 5 --replace
```

Mặc định chương trình dùng webcam index `0`. Nếu máy có nhiều camera:

```bash
python main.py enroll --name "Huy Phan" --camera-index 1
```

## Nhận diện realtime

Sau khi enroll ít nhất một người, chạy:

```bash
python main.py recognize
```

Chỉnh threshold:

```bash
python main.py recognize --threshold 0.7
```

Nhấn `q` trong cửa sổ webcam để thoát.

Threshold mặc định là `0.65`. Threshold càng cao thì chương trình càng khó nhận
diện nhầm nhưng dễ trả về `Unknown`; threshold càng thấp thì dễ nhận diện hơn
nhưng rủi ro nhận nhầm cao hơn.

## Xem database

Liệt kê các người đã enroll:

```bash
python main.py list
```

Database mặc định được lưu tại:

```text
face_database.pkl
```

Nếu muốn dùng file database khác:

```bash
python main.py enroll --name "Huy Phan" --database my_faces.pkl
python main.py recognize --database my_faces.pkl
python main.py list --database my_faces.pkl
```

## Output trên webcam

Khi nhận diện được người quen, màn hình webcam sẽ hiện dạng:

```text
Huy Phan 0.82
```

Nếu không vượt threshold:

```text
Unknown 0.58
```

Với tên tiếng Việt có dấu, database vẫn lưu đúng tên gốc. Riêng chữ overlay trên
cửa sổ OpenCV có thể được chuyển sang không dấu để hiển thị ổn định.

## Ghi chú demo

- Khi enroll, nên chụp đủ sáng, nhìn rõ mặt, ít che khuất.
- Mỗi người nên có khoảng 5 mẫu với góc mặt hơi khác nhau.
- Nếu có nhiều khuôn mặt trong khung hình, hệ thống ưu tiên khuôn mặt có
  confidence cao nhất từ MTCNN.
- Folder `dataset/` cũ có thể giữ lại, nhưng realtime flow mới không phụ thuộc
  vào `dataset/test` hoặc `dataset/enroll`.
