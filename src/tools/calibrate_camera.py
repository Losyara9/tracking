from pathlib import Path
import sys
import cv2
import numpy as np
import json
from datetime import datetime

import config


CHESSBOARD_SIZE = (7, 7)          # 8x8 клеток -> 7x7 внутренних углов
SQUARE_SIZE = 0.020               # размер клетки в метрах (20 мм)
IMAGE_EXTS = {'.jpg', '.jpeg', '.png', '.bmp'}

CALIBRATION_IMAGES_DIR = Path("D:\los1\pytonovskoe\diplomchik\data\calibration_images")
OUTPUT_JSON = Path("calibration_result.json")

CRITERIA = (
    cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER,
    30,
    0.001
)


def main():

    if not CALIBRATION_IMAGES_DIR.exists():
        print("Папка calibration_images не найдена")
        return 1

    image_paths = [
        p for p in CALIBRATION_IMAGES_DIR.iterdir()
        if p.suffix.lower() in IMAGE_EXTS and p.is_file()
    ]

    if len(image_paths) < 5:
        print(f'Нужно минимум 5 изображений, найдено: {len(image_paths)}')
        return 1

    print(f'Найдено изображений: {len(image_paths)}')

    # ---------- Подготовка 3D точек ----------
    objp = np.zeros((CHESSBOARD_SIZE[0] * CHESSBOARD_SIZE[1], 3), np.float32)

    # ВАЖНО: порядок (cols, rows)
    objp[:, :2] = np.mgrid[
        0:CHESSBOARD_SIZE[0],
        0:CHESSBOARD_SIZE[1]
    ].T.reshape(-1, 2)

    objp *= SQUARE_SIZE

    objpoints = []
    imgpoints = []

    image_size = None
    success_count = 0

    # ---------- Поиск углов ----------
    for path in sorted(image_paths):
        print(f'Обработка: {path.name}')
        img = cv2.imread(str(path))
        if img is None:
            print('  Ошибка чтения')
            continue

        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

        if image_size is None:
            image_size = (gray.shape[1], gray.shape[0])
        else:
            if image_size != (gray.shape[1], gray.shape[0]):
                print('  Разный размер изображения — пропуск')
                continue

        ret, corners = cv2.findChessboardCorners(
            gray,
            CHESSBOARD_SIZE,
            cv2.CALIB_CB_ADAPTIVE_THRESH +
            cv2.CALIB_CB_NORMALIZE_IMAGE
        )

        if not ret:
            print('  Углы не найдены')
            continue

        corners = cv2.cornerSubPix(
            gray,
            corners,
            (11, 11),
            (-1, -1),
            CRITERIA
        )

        objpoints.append(objp)
        imgpoints.append(corners)
        success_count += 1

        print('  OK')

    if success_count < 5:
        print(f'Недостаточно успешных кадров: {success_count}')
        return 1

    print(f'\nИспользовано кадров: {success_count}')
    print('Запуск калибровки...')

    # ---------- КАЛИБРОВКА ----------
    rms, camera_matrix, dist_coeffs, rvecs, tvecs = cv2.calibrateCamera(
        objpoints,
        imgpoints,
        image_size,
        None,
        None
    )

    print("\nRMS ошибка:", rms)

    # ---------- Ошибка репроекции ----------
    total_error = 0

    for i in range(len(objpoints)):
        projected, _ = cv2.projectPoints(
            objpoints[i],
            rvecs[i],
            tvecs[i],
            camera_matrix,
            dist_coeffs
        )

        error = cv2.norm(imgpoints[i], projected, cv2.NORM_L2) / len(projected)
        total_error += error

    mean_error = total_error / len(objpoints)

    print("Средняя ошибка репроекции:", mean_error)

    # ---------- Сохранение ----------
    calibration_data = {
        "date": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "chessboard_size_internal": CHESSBOARD_SIZE,
        "square_size_meters": SQUARE_SIZE,
        "image_size": image_size,
        "camera_matrix": camera_matrix.tolist(),
        "dist_coeffs": dist_coeffs.flatten().tolist(),
        "rms": float(rms),
        "reprojection_error": float(mean_error),
        "num_images": success_count
    }

    with open(OUTPUT_JSON, "w", encoding="utf-8") as f:
        json.dump(calibration_data, f, indent=2)

    print("\nКАЛИБРОВКА УСПЕШНА")
    print("Файл сохранён:", OUTPUT_JSON)

    return 0


if __name__ == '__main__':
    sys.exit(main())