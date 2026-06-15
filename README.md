# Face Recognition With FaceNet Embeddings

Project Python nhận diện khuôn mặt cho bài tập môn học. Project này dùng
pipeline **enrollment + face identification/verification**, không fine-tune và
không train lại model.

## Ý tưởng chính

- Dùng `MTCNN` từ `facenet-pytorch` để detect, crop và align khuôn mặt.
- Dùng `InceptionResnetV1(pretrained="vggface2")` để trích xuất face embedding.
- Lưu embedding của ảnh mẫu trong `dataset/enroll/` thành database.
- Với ảnh test, trích xuất embedding rồi so sánh với database bằng cosine similarity.
- Nếu điểm similarity cao nhất lớn hơn hoặc bằng `threshold`, chương trình in tên người.
- Nếu điểm similarity cao nhất nhỏ hơn `threshold`, chương trình in `Unknown`.

Lưu ý quan trọng: ảnh của các thành viên chỉ dùng để tạo embedding database.
Code không dùng optimizer, không dùng loss, không gọi `loss.backward()` và không
gọi `optimizer.step()`. Model pretrained được giữ nguyên và chạy ở `eval mode`.

## Cài đặt

Nên dùng môi trường ảo Python trước khi cài thư viện.

```bash
pip install -r requirements.txt
```

Hoặc cài trực tiếp:

```bash
pip install torch torchvision facenet-pytorch pillow numpy scikit-learn
```

Lần chạy đầu tiên có thể cần internet để tải pretrained weights của
`InceptionResnetV1(pretrained="vggface2")`.

## Cấu trúc dataset

Sắp xếp ảnh theo cấu trúc sau:

```text
dataset/
  enroll/
    person1/
      01.jpg
      02.jpg
      03.jpg
      04.jpg
      05.jpg

    person2/
      01.jpg
      02.jpg
      03.jpg
      04.jpg
      05.jpg

    person3/
      01.jpg
      02.jpg
      03.jpg
      04.jpg
      05.jpg

  test/
    test_01.jpg
    test_02.jpg
    test_03.jpg
```

Tên folder trong `dataset/enroll/` chính là label được in ra khi nhận diện, ví
dụ `person1`, `person2`, `person3`.

Các định dạng ảnh được hỗ trợ: `.jpg`, `.jpeg`, `.png`, `.bmp`, `.webp`.

## Cách chạy

Chạy với cấu hình mặc định:

```bash
python main.py
```

Chỉnh threshold:

```bash
python main.py --threshold 0.7
```

Chỉ định folder dataset khác:

```bash
python main.py --enroll-dir dataset/enroll --test-dir dataset/test --threshold 0.65
```

Threshold mặc định là `0.65`. Threshold càng cao thì chương trình càng khó nhận
diện nhầm nhưng dễ trả về `Unknown`; threshold càng thấp thì dễ nhận diện hơn
nhưng rủi ro nhận nhầm cao hơn.

## Output mẫu

```text
Ảnh test: test_01.jpg

Similarity theo từng người:
- person1: 0.82
- person2: 0.41
- person3: 0.55

Kết quả: person1
Similarity cao nhất: 0.82
Threshold: 0.65
```

Nếu không vượt threshold:

```text
Kết quả: Unknown
Similarity cao nhất: 0.58
Threshold: 0.65
```

## Ghi chú demo

- Mỗi người nên có ảnh mẫu rõ mặt, đủ sáng, ít che khuất.
- Nếu một ảnh không phát hiện được khuôn mặt, chương trình sẽ bỏ qua ảnh đó và
  in cảnh báo.
- Khi một người có nhiều ảnh mẫu, chương trình tính similarity với tất cả ảnh
  mẫu của người đó rồi lấy điểm cao nhất để demo dễ hiểu.
