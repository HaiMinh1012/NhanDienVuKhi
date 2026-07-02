# Hệ thống nhận diện vũ khí sử dụng **YOLOv8** để phát hiện và phân loại các loại vũ khí trong ảnh và video thời gian thực.  
# Ứng dụng được xây dựng bằng **Python**, tích hợp giao diện desktop với **Tkinter** để hỗ trợ kiểm thử và đánh giá mô hình trực quan.

---

## Features

- Nhận diện vũ khí trên ảnh
- Nhận diện vũ khí trên video
- Hỗ trợ 3 lớp đối tượng:
  - Pistol
  - Knife
  - Long Weapon
- Hiển thị bounding box và nhãn dự đoán
- Tính accuracy tự động trên tập test
- Hỗ trợ pause/resume video bằng phím `Space`

---

## Technologies Used

- Python 3
- YOLOv8 (Ultralytics)
- OpenCV
- Tkinter
- NumPy
- Pillow

---

## Project Structure

```bash
NhanDienVuKhi/
│
├── nhandienvukhi.py      # Main application
├── best_v8n.pt          # Trained YOLO model
├── test_anh/            # Test images
├── test_video/          # Test videos
├── README.md
```

---

## Installation

Clone repository:

```bash
git clone https://github.com/HaiMinh1012/NhanDienVuKhi.git
cd NhanDienVuKhi
```

Install dependencies:

```bash
pip install ultralytics opencv-python pillow numpy
```

---

## Run Project

```bash
python nhandienvukhi.py
```

---

## Model Configuration

```python
CONF = 0.42
IOU = 0.5
```

- **CONF**: Confidence threshold
- **IOU**: IoU threshold for Non-Max Suppression

---

## GUI Functions

### Image Detection
- Chọn ảnh từ máy
- Chạy nhận diện
- Hiển thị bounding boxes

### Folder Evaluation
- Chạy toàn bộ ảnh trong thư mục test
- So sánh prediction với ground truth
- Tính accuracy

### Video Detection
- Chọn video
- Detect frame-by-frame
- Pause / Resume bằng Space

---

## Evaluation Method

Ground truth được trích xuất từ tên file.

Ví dụ:

```text
Test25_2Pistol.jpg
```

=> Ground truth:

```python
{"pistol": 2}
```

Kết quả prediction sẽ được so sánh với ground truth để tính accuracy.

---

## Results

Mô hình có thể:
- Detect nhiều loại vũ khí cùng lúc
- Nhận diện trên ảnh phức tạp
- Hỗ trợ inference trên video

Ví dụ output:

```text
Prediction: {'pistol': 2, 'knife': 1}
Ground Truth: {'pistol': 2, 'knife': 1}
Result: Correct
```

---

## Future Improvements

- Tích hợp webcam realtime
- Cải thiện accuracy với dataset lớn hơn
- Deploy thành web application
- Thêm cảnh báo tự động khi phát hiện vũ khí

---

## Author

**Hải Minh**  
GitHub: https://github.com/HaiMinh1012
