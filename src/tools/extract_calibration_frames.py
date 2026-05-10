import cv2
import os
from pathlib import Path

VIDEO_PATH = "D:/los1/pytonovskoe/diplomchik/data/videos/calibration_video.mp4"
OUTPUT_DIR = "D:/los1/pytonovskoe/diplomchik/data/calibration_images"
NUM_FRAMES = 25   # количество кадров для калибровки

def extract_frames():

    os.makedirs(OUTPUT_DIR, exist_ok=True)

    cap = cv2.VideoCapture(VIDEO_PATH)

    if not cap.isOpened():
        print("Ошибка открытия видео")
        return

    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    if total_frames <= 0:
        print("Не удалось определить количество кадров")
        return

    print("Всего кадров:", total_frames)

    # Шаг выборки кадров
    step = max(total_frames // NUM_FRAMES, 1)

    frame_indices = list(range(0, total_frames, step))[:NUM_FRAMES]

    saved = 0

    for idx in frame_indices:

        cap.set(cv2.CAP_PROP_POS_FRAMES, idx)

        ret, frame = cap.read()
        if not ret:
            continue

        # ⚠ НЕ МЕНЯЕМ РАЗРЕШЕНИЕ
        # сохраняем как есть

        save_path = Path(OUTPUT_DIR) / f"calib_{saved:02d}.jpg"
        cv2.imwrite(str(save_path), frame)

        print("Сохранён:", save_path)

        saved += 1

    cap.release()

    print("Готово. Сохранено кадров:", saved)


if __name__ == "__main__":
    extract_frames()