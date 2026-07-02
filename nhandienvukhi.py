import os
import re
import threading
import time 
from tkinter import (
    Tk, Label, Button, Text, filedialog, LEFT, RIGHT, BOTH, X, Y,
    Frame, Scrollbar, VERTICAL, END
)
from PIL import Image, ImageTk
import cv2
from ultralytics import YOLO
import numpy as np

MODEL_PATH = r"D:/BTLThiGiac/best_v8n.pt" 
CONF = 0.42
IOU = 0.5
IMAGE_EXTS = (".jpg", ".jpeg", ".png", ".bmp", ".jfif", ".webp")

def load_model(path):
    try:
        return YOLO(path)
    except Exception as e:
        print("Không tải được model:", e)
        return None


def get_predicted_counts(result, model):
    names_map = getattr(model, "names", None) or {}
    counts = {}

    if hasattr(result, "boxes") and len(result.boxes) > 0:
        cls_tensor = result.boxes.cls
        cls_array = cls_tensor.cpu().numpy().astype(int).ravel()
        for cid in cls_array:
            name = names_map.get(int(cid), str(cid)).lower()
            name = name.replace(" ", "")
            counts[name] = counts.get(name, 0) + 1

    return counts


def draw_result_image(result):
    img = result.plot()
    rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    return Image.fromarray(rgb)


def filename_ground_truth_counts(filename, model_names):
    base = os.path.splitext(os.path.basename(filename))[0].lower()
    gt_counts = {}

    # model_names: {0:"Pistol", 1:"Knife", 2:"LongWeapon"}
    for _, name in model_names.items():
        n = name.lower().replace(" ", "")
        pattern = rf'(\d+){n}'   # ví dụ "1pistol"
        match = re.search(pattern, base)
        if match:
            gt_counts[n] = int(match.group(1))

    return gt_counts


def compare_counts(pred_counts, gt_counts):
    if not gt_counts:
        return None
    return pred_counts == gt_counts


class WeaponEvalApp:
    def __init__(self, root):
        self.root = root
        root.title("Weapon Detection - Evaluation GUI")
        root.geometry("1000x700")

        root.bind('<space>', self.toggle_pause)

        # Left panel
        left = Frame(root, width=700, height=700)
        left.pack(side=LEFT, fill=BOTH, expand=True)
        self.img_label = Label(left)
        self.img_label.pack(fill=BOTH, expand=True)

        # Right panel
        right = Frame(root, width=300)
        right.pack(side=RIGHT, fill=Y)

        self.log_text = Text(right, height=30, wrap='word', font=("Arial", 14))
        self.log_text.pack(fill=BOTH, expand=True, padx=6, pady=6)
        scrollbar = Scrollbar(self.log_text, orient=VERTICAL, command=self.log_text.yview)
        self.log_text['yscrollcommand'] = scrollbar.set
        scrollbar.pack(side=RIGHT, fill=Y)

        Button(right, text="Chọn ảnh", command=self.choose_image,font=("Arial", 14)).pack(fill=X, pady=6, padx=6)
        Button(right, text="Nhận diện ảnh này", command=self.detect_current_image,font=("Arial", 14)).pack(fill=X, pady=6, padx=6)
        Button(right, text="Nhận diện tất cả (thư mục test)", command=self.detect_all_in_folder,font=("Arial", 14)).pack(fill=X, pady=6, padx=6)
        Button(right, text="Chọn video", command=self.choose_video,font=("Arial", 14)).pack(fill=X, pady=6, padx=6)

        Label(right, text="(Ấn SPACE để Pause/Resume video)", fg="blue").pack()

        self.current_image_path = None
        self.display_image_pil = None
        self.current_video_path = None
        self.stop_video = False
        self.is_paused = False

        # Load model
        self.log("🔹 Tải model từ: " + MODEL_PATH)
        self.model = load_model(MODEL_PATH)
        if self.model:
            self.log("✅ Model load OK — Classes: " + ", ".join(self.model.names.values()))
        else:
            self.log("❌ LỖI: Không tải được model.")

    def log(self, msg):
        print(msg)
        self.log_text.insert(END, msg + "\n")
        self.log_text.see(END)

    # ===================== IMAGE =====================
    def choose_image(self):
        self.stop_video = True
        path = filedialog.askopenfilename(filetypes=[("Ảnh", "*.jpg *.jpeg *.png *.bmp *.jfif *.webp")])
        if not path:
            return
        self.current_image_path = path
        self.load_and_show_image(path)
        self.log(f"🖼️ Đã chọn: {os.path.basename(path)}")

    def load_and_show_image(self, path):
        pil = Image.open(path).convert("RGB")
        w, h = pil.size
        scale = min(700 / w, 700 / h, 1)
        pil = pil.resize((int(w * scale), int(h * scale)), Image.LANCZOS)
        #TARGET_SIZE = (600, 600)
        #pil_resized = pil.resize(TARGET_SIZE, Image.LANCZOS)
        self.display_image_pil = ImageTk.PhotoImage(pil)
        self.img_label.config(image=self.display_image_pil)

    def detect_current_image(self):
        if not self.current_image_path:
            self.log("⚠️ Chưa chọn ảnh.")
            return
        threading.Thread(target=self._detect_and_check, args=(self.current_image_path,)).start()

    def _detect_and_check(self, image_path):
        r = self.model.predict(source=image_path, conf=CONF, iou=IOU, verbose=False)[0]

        pred_counts = get_predicted_counts(r, self.model)
        self.log(f"📊 Dự đoán: {pred_counts if pred_counts else 'Không phát hiện'}")

        # Hiển thị ảnh đã detect
        pil_det = draw_result_image(r)
        w, h = pil_det.size
        scale = min(700 / w, 700 / h, 1)
        pil_det = pil_det.resize((int(w * scale), int(h * scale)), Image.LANCZOS)
        #TARGET_SIZE = (600, 600)
        #pil_resized = pil_det.resize(TARGET_SIZE, Image.LANCZOS)
        self.display_image_pil = ImageTk.PhotoImage(pil_det)
        self.img_label.config(image=self.display_image_pil)

        # Ground-truth từ tên file
        gt_counts = filename_ground_truth_counts(image_path, self.model.names)
        if not gt_counts:
            self.log("⚪ Không tìm thấy Ground Truth trong tên file.")
            return {"preds": pred_counts, "gt": None, "correct": None}

        correct = compare_counts(pred_counts, gt_counts)
        self.log(f"🎯 Ground-truth: {gt_counts} → {'✅ ĐÚNG' if correct else '❌ SAI'}")

        return {"preds": pred_counts, "gt": gt_counts, "correct": correct}

    def detect_all_in_folder(self):
        self.stop_video = True
        folder = filedialog.askdirectory()
        if not folder:
            return
        threading.Thread(target=self._detect_all_worker, args=(folder,)).start()

    def _detect_all_worker(self, folder):
        self.log("🚀 Bắt đầu nhận diện tất cả trong: " + folder)

        files = [os.path.join(folder, f) for f in os.listdir(folder) if f.lower().endswith(IMAGE_EXTS)]
        if not files:
            self.log("Không có ảnh hợp lệ.")
            return

        total, correct, skipped = 0, 0, 0

        for idx, f in enumerate(files, 1):
            self.log(f"[{idx}/{len(files)}] {os.path.basename(f)}")
            res = self._detect_and_check(f)

            if res["correct"] is None:
                skipped += 1
            else:
                total += 1
                if res["correct"]:
                    correct += 1

        if total == 0:
            self.log("Không có ảnh có nhãn để tính accuracy.")
            return

        acc = correct / total * 100
        self.log(f"\n📈 KẾT QUẢ CUỐI: {correct}/{total} đúng → Accuracy = {acc:.2f}% (bỏ qua {skipped} ảnh không nhãn)")

    def choose_video(self):
        path = filedialog.askopenfilename(filetypes=[("Video", "*.mp4 *.avi *.mkv")])
        if not path:
            return

        self.current_video_path = path
        self.stop_video = True
        time.sleep(0.4)
        self.stop_video = False
        self.is_paused = False
        threading.Thread(target=self.play_video).start()

        self.log(f"🎬 Đã chọn video: {os.path.basename(path)}")

    def toggle_pause(self, event=None):
        if self.current_video_path:
            self.is_paused = not self.is_paused
            self.log("⏸️ Tạm dừng" if self.is_paused else "▶️ Tiếp tục")

    def play_video(self):
        cap = cv2.VideoCapture(self.current_video_path)
        if not cap.isOpened():
            self.log("❌ Không mở được video.")
            return

        while cap.isOpened() and not self.stop_video:
            if self.is_paused:
                time.sleep(0.1)
                continue

            ret, frame = cap.read()
            if not ret:
                break

            results = self.model.predict(frame, conf=CONF, iou=IOU, verbose=False)
            frame = results[0].plot()

            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            pil_img = Image.fromarray(rgb)

            TARGET_W = 700
            w, h = pil_img.size
            scale = TARGET_W / w
            pil_img = pil_img.resize((TARGET_W, int(h * scale)), Image.LANCZOS)


            self.display_image_pil = ImageTk.PhotoImage(pil_img)
            self.img_label.config(image=self.display_image_pil)

        cap.release()
        self.log("✅ Video kết thúc hoặc đã dừng.")


# ===================== RUN =====================
if __name__ == "__main__":
    root = Tk()
    app = WeaponEvalApp(root)
    root.mainloop()

