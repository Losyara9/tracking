# Система видеоаналитики людей с проекцией траекторий на 2D-план

## 1. Overview системы

Проект реализует модульную систему компьютерного зрения для видеонаблюдения в помещении. Система принимает видеопоток или видеофайл, обнаруживает людей, выполняет многoобъектный трекинг, затем (опционально) преобразует координаты из пространства изображения в координаты плана пола через гомографию.

**Назначение:**
- автоматизированное извлечение траекторий перемещения людей;
- перевод траекторий в координаты 2D-плана (нормализованные и/или метрические);
- получение артефактов для аналитики: JSON, XLSX, PDF, визуализации на видео и карте.

**Вход:**
- видеофайл (`.mp4`, `.avi`, и т.д.) или поток (`url`/индекс камеры);
- веса детектора (YOLO);
- файл гомографии (`homography.json`) и, при необходимости, файл параметров камеры (`calibration_result.json`).

**Выход:**
- `tracking_results.json` (кадр, track_id, bbox, опорная точка);
- `mapped_results.json` (проекция в координаты карты);
- `metrics.json`, `session_summary.json`;
- визуализации (`*_feed.mp4`, `*_map.mp4`, `*_2d_trajectories.png`);
- экспортные таблицы/отчеты (`.json`, `.xlsx`, `.pdf`).

**Сценарий применения:** мониторинг перемещений людей в помещении с фиксированной камерой и известной плоскостью пола.

---

## 2. Общая архитектура

### 2.1 Логическая блок-схема (текстовая)

1. Источник кадров (видео или поток).
2. Предобработка (опционально undistort кадра по параметрам камеры).
3. Детекция людей (YOLO, класс `person`).
4. Трекинг (ByteTrack / BoT-SORT / DeepSORT / SORT / IoU).
5. Формирование и сохранение `tracking_results`.
6. Преобразование точек через гомографию в `mapped_results`.
7. Визуализация на видео и 2D-карте.
8. Расчет метрик и экспорт отчетов.

### 2.2 Структура модулей

Актуальная исполняемая логика находится в `src/`. Корневые `main.py` и `stream_processor.py` являются обертками, делегирующими выполнение в `src`.

- `src/main.py` - оркестрация офлайн pipeline по стадиям.
- `src/processors/video_processor.py` - детекция и трекинг для видеофайла.
- `src/processors/stream_processor.py` - многопоточная/мультипроцессная обработка потоков.
- `src/core/` - детектор и адаптеры трекеров.
- `src/transforms/homography_mapper.py` - применение гомографии к трекам.
- `src/utils/homography.py` - калибровка/загрузка/преобразование гомографии.
- `src/visualization/` - рендеринг видео и карты.
- `src/evaluation/` - метрики, тест точности гомографии, MOT-экспорт.
- `src/io_results/tracking_io.py` - валидация и формат трекинг-JSON.
- `src/tools/` - скрипты калибровки.

### 2.3 Взаимодействие компонентов

- `src/main.py` вызывает `DetectTrackRunner` -> `HomographyMapper` -> `VisualizationRunner` -> `MetricsRunner`.
- `src/processors/stream_processor.py` внутри процесса выполняет аналогичный цикл покадрово и формирует batch-артефакты.
- Формат данных между модулями стандартизирован через `tracking_results/v1` и `mapped_results/v1`.

---

## 3. Детекция людей

### 3.1 Реализация

Файл: `src/core/detector.py`, класс `HumanDetector`.

- Модель: `ultralytics.YOLO`.
- По умолчанию путь к весам: `config.MODEL_NAME` (в `src/config.py` это `models/yolov8n.pt`).
- Вызов инференса: `self.model(frame, conf=..., iou=..., classes=config.CLASS_IDS, imgsz=640)`.
- `CLASS_IDS = [0]`, то есть только класс `person`.

### 3.2 Формат детекций

Каждая детекция:
- `bbox = [x1, y1, x2, y2]` (координаты пикселей, XYXY);
- `confidence` - score детектора;
- `class_id`.

### 3.3 Постобработка

- Явная фильтрация по классу: сохраняется только `class_id == 0`.
- В `HumanDetector` присутствует `set_roi(...)`, но в текущей реализации `detect()` не содержит геометрической фильтрации детекций по ROI-полигону.

---

## 4. Трекинг объектов

### 4.1 Поддерживаемые алгоритмы

Выбор трекера - `src/core/tracker_factory.py::create_tracker(name)`:
- `bytetrack` -> `src/core/bytetrack_adapter.py`
- `botsort`/`bot` -> `src/core/bot_tracker_adapter.py`
- `deepsort` -> `src/core/deepsort_tracker_adapter.py`
- `sort` -> `src/core/sort_tracker_adapter.py`
- `iou` -> `src/core/iou_tracker_adapter.py`

### 4.2 Назначение ID и ассоциация

- **ByteTrack**: ассоциация внутри `supervision.ByteTrack`.
- **BoT-SORT**: `boxmot` + ReID веса `models/osnet_x0_25_msmt17.pt`.
- **DeepSORT**: appearance + motion модель библиотеки `deep_sort_realtime`.
- **SORT**: классический Kalman + assignment (в `src/core/external/sort.py`).
- **IoU tracker**: Hungarian (`scipy.optimize.linear_sum_assignment`) по матрице IoU.

### 4.3 Обработка пропусков

- Для IoU трекера: `MAX_AGE`, `MIN_HITS` из `src/config.py`.
- Для ByteTrack: параметры в адаптере (`lost_track_buffer`, пороги matching/activation).
- Для прочих трекеров - внутренняя логика соответствующих библиотек/адаптеров.

---

## 5. Геометрическая модель системы

Система использует модель центральной проекции (pinhole camera model) и проективное преобразование плоскости пола.

### 5.1 Модель камеры

Для точки в координатах камеры:

\[
\mathbf{x} \sim \mathbf{K} [\mathbf{R}|\mathbf{t}] \mathbf{X}
\]

где:
- \(\mathbf{X}\) - 3D-точка в мировой системе;
- \(\mathbf{x}\) - пиксельная проекция;
- \(\mathbf{K}\) - матрица внутренних параметров;
- \(\mathbf{R}, \mathbf{t}\) - внешние параметры.

В проекте, для задачи проекции на пол, используется плоская модель через гомографию.

### 5.2 Внутренние параметры и дисторсия

Формат `calibration_result.json` содержит:
- `camera_matrix` (матрица \(\mathbf{K}\));
- `dist_coeffs` (коэффициенты искажений);
- `rms`, `reprojection_error`.

Искажения:
- радиальная дисторсия (обычно \(k_1, k_2, k_3\));
- тангенциальная дисторсия (\(p_1, p_2\)).

В коде применяются:
- `cv2.undistort(...)` в `src/processors/video_processor.py` и `src/processors/stream_processor.py`;
- `cv2.undistortPoints(...)` в `src/evaluation/homography_accuracy_tester.py` (опционально).

---

## 6. Гомография

### 6.1 Математическая постановка

Для точек на плоскости пола используется:

\[
\lambda
\begin{bmatrix}
u \\
v \\
1
\end{bmatrix}
=
\mathbf{H}
\begin{bmatrix}
x \\
y \\
1
\end{bmatrix},
\quad \mathbf{H}\in\mathbb{R}^{3\times3}
\]

или обратное отображение (в зависимости от направления соответствий).

В проекте `HomographyTransformer` калибрует соответствие `image_points -> world_points` и затем применяет `cv2.perspectiveTransform`.

### 6.2 DLT и SVD

Теоретически гомография оценивается методом DLT:
1. Формируется линейная система \(\mathbf{A}\mathbf{h}=0\).
2. \(\mathbf{h}\) находится как правый сингулярный вектор, соответствующий минимальному сингулярному значению (SVD).
3. Вектор \(\mathbf{h}\) нормируется и преобразуется в \(\mathbf{H}\).

Практически в проекте используется `cv2.findHomography(...)`, который инкапсулирует решение и поддерживает robust-оценку (RANSAC).

### 6.3 Нормализация координат и переход в метры

`src/transforms/homography_mapper.py` формирует:
- `x_norm`, `y_norm` - нормализованные координаты после `H`;
- `x_m = x_norm * map_width_m`;
- `y_m = y_norm * map_height_m`;
- `x_cal_m = x_m - offset_x_m`;
- `y_cal_m = y_m - offset_y_m`.

Если `has_real_scale=false`, масштаб карты фактически относительный.

---

## 7. Калибровка камеры

### 7.1 Калибровка intrinsics

Скрипт: `src/tools/calibrate_camera.py`.

Метод:
- шахматный паттерн (chessboard);
- извлечение углов;
- `cv2.calibrateCamera(...)`;
- сохранение `camera_matrix`, `dist_coeffs`, `rms`, `reprojection_error`.

### 7.2 Применение в pipeline

- При наличии JSON калибровки кадры можно корректировать (`undistort`) перед детекцией/трекингом.
- В тестере точности гомографии (`src/evaluation/homography_accuracy_tester.py`) точки также могут undistort перед трансформацией.

### 7.3 Влияние на точность

Корректная коррекция дисторсии уменьшает систематическую ошибку проекции вблизи краев кадра. На практике эффект зависит от:
- угла обзора;
- уровня бочкообразной/подушкообразной дисторсии;
- точности калибровочного набора.

---

## 8. RANSAC в системе

RANSAC используется при вычислении гомографии:
- `src/utils/homography.py`: `cv2.findHomography(src_pts, dst_pts, cv2.RANSAC, 5.0)`.

Назначение:
- устойчивость к ошибочным соответствиям точек;
- снижение влияния выбросов при ручной разметке.

Идея:
1. Многократная выборка минимальных подмножеств;
2. оценка кандидатов \(\mathbf{H}\);
3. выбор модели с максимальным числом инлаеров;
4. финальная оценка на согласованном наборе.

---

## 9. Система координат

### 9.1 Координаты изображения

- `bbox = [x1, y1, x2, y2]` в пикселях.
- Опорная точка для пола: \((x_1+x_2)/2, y_2\) (нижний центр bbox, "точка стопы").

### 9.2 Координаты карты

- Нормализованные: `x_norm`, `y_norm` (выход `transform_point`).
- Масштабированные: `x_m`, `y_m`.
- Координаты относительно зоны калибровки: `x_cal_m`, `y_cal_m` с учетом `offset`.

### 9.3 Параметры масштаба

В `src/config.py`:
- `FLOOR_MAP_WIDTH_METERS = 2.0`
- `FLOOR_MAP_HEIGHT_METERS = 2.25`
- `CALIBRATION_AREA_WIDTH = 1.0`
- `CALIBRATION_AREA_HEIGHT = 1.5`

Пример в `data/homography.json`:
- `map_width_m=2.0`, `map_height_m=2.25`, `offset_x_m=0.5`, `offset_y_m=0.375`.

---

## 10. Экспериментальная часть

Ниже приведены сценарии, которые подтверждаются артефактами репозитория.

### 10.1 Сценарий A: офлайн видео, полный pipeline

Артефакты: `results/sample_01-1/*`.

Факты из `sample_01-1_metrics.json`:
- `frames_processed = 614`
- `processing_fps = 6.13`
- `track_count = 5`
- `avg_track_length_frames = 184.8`
- `total_pixel_path = 4609.98`
- `mean_pixel_step = 5.02`
- `std_pixel_step = 10.61`
- `has_mapped_results = true`
- `has_real_scale = false`

Интерпретация:
- система стабильно извлекает треки и карту траекторий;
- метрики шага имеют заметную дисперсию, что типично для неравномерных движений и occasional ID-switch/изменений bbox.

### 10.2 Сценарий B: потоковая обработка с батчами

Артефакты: `outputs/cam0/*`.

Факты:
- `laptop_cam_batch_000001_metrics.json`: 59 кадров за ~15.07 c, `avg_fps ~ 3.91`, `processing_fps ~ 4.32`, `tracks_seen=2`.
- `laptop_cam_session_summary.json`: 262 кадра, `batch_seconds=15`, `batches_exported=4`, `processing_fps ~ 4.56`.

Интерпретация:
- механизм batch-rotation работает как запланировано;
- в online режиме throughput ниже офлайна, что ожидаемо из-за I/O и многопроцессной синхронизации.

### 10.3 Сценарий C: оценка гомографии по контрольным точкам

Инструмент: `src/evaluation/homography_accuracy_tester.py`.

Контрольные наборы:
- `data/homgraphies/control_points_10.json`
- `data/homgraphies/control_points_15.json`
- `data/homgraphies/control_points_10_for_15.json`
- варианты без camera calibration: `data/homgraphies/no_cam_calib/*`

Метрики тестера:
- `mean_error_m`
- `max_error_m`
- `std_error_m`
- `point_count`

Смысл зон калибровки и тестирования:
- калибровка задает базовые 4 соответствия для `H`;
- контрольные точки оценивают пространственную ошибку проекции относительно эталонных координат.

---

## 11. Форматы данных

### 11.1 `tracking_results.json` (`tracking_results/v1`)

Генерация/валидация: `src/io_results/tracking_io.py`.

Структура:
- `schema`
- `metadata`
- `items[]`, где элемент:
  - `frame_id: int`
  - `track_id: int`
  - `bbox: [x1,y1,x2,y2]`
  - `center: [cx, cy]` (в pipeline обычно foot-point)
  - optional: `confidence`, `source`

### 11.2 `mapped_results.json` (`mapped_results/v1`)

Формирование: `src/transforms/homography_mapper.py`.

`metadata` включает:
- `tracking_schema`, `tracking_metadata`
- `homography_path`
- `has_real_scale`
- `map_width_m`, `map_height_m`
- `offset_x_m`, `offset_y_m`
- `calibration_area_width_m`, `calibration_area_height_m`
- `image_points`

`items[]`:
- поля трекинга + `x_norm`, `y_norm`, `x_m`, `y_m`, `x_cal_m`, `y_cal_m`.

### 11.3 `homography.json`

Формат (`src/utils/homography.py::save`):
- `homography_matrix` (3x3)
- `calibrated`
- `has_real_scale`
- `real_width_m`, `real_height_m`
- `version`
- optional metadata: `image_points`, `map_width_m`, `map_height_m`, `offset_x_m`, `offset_y_m`, `calibration_area_width_m`, `calibration_area_height_m`.

### 11.4 `calibration_result.json`

Формат камеры:
- `camera_matrix`
- `dist_coeffs`
- `rms`
- `reprojection_error`
- служебные поля (`date`, `image_size`, параметры паттерна, число изображений).

### 11.5 MOT-выход

`src/evaluation/mot_benchmark_runner.py` формирует строки:

`frame,id,x,y,w,h,score,1,-1,-1`

---

## 12. Pipeline работы системы (сквозной)

1. **Входное видео/поток**: получение кадра из `VideoCapture`.
2. **Детекция людей**: YOLO с порогами confidence/IoU.
3. **Трекинг**: ассоциация детекций с track_id (выбранным алгоритмом).
4. **Извлечение координат**: bbox и опорной точки (обычно нижний центр).
5. **Undistort (опционально)**: коррекция кадра/точки по intrinsics+distortion.
6. **Гомография**: преобразование из image в map coordinates.
7. **Координаты на плане**: `x_norm/y_norm`, затем `x_m/y_m`, затем `x_cal_m/y_cal_m`.
8. **Запись результатов**: tracking/mapped JSON, визуализация, метрики, exports.

---

## 13. Скрипты проекта и запуск

### 13.1 Основные точки входа

- Офлайн оркестратор:
  - `python main.py --video <path>`
- Потоки:
  - `python stream_processor.py --streams-json <path>`

### 13.2 Инструментальные скрипты

- Гомография: `python -m src.tools.calibrate_homography ...`
- Калибровка камеры: `python -m src.tools.calibrate_camera`
- Извлечение кадров для калибровки: `python -m src.tools.extract_calibration_frames`
- Точность гомографии: `python -m src.evaluation.homography_accuracy_tester ...`
- Метрики и экспорт: `python -m src.evaluation.metrics_runner ...`
- MOT export: `python -m src.evaluation.mot_benchmark_runner ...`

### 13.3 Экспериментальные наборы артефактов

- `results/imgsz640/*` - серии прогонов разных комбинаций detector/tracker.
- `results/imgsz1280/*` - прогоны с большим размером входа.
- `results/sample_01-1/*` - полный пример pipeline.
- `outputs/*`, `outputs_fps/*`, `outputs_test/*` - потоковые/тестовые результаты.

---

## 14. Ограничения системы

1. **Зависимость от ракурса камеры**: при сильной перспективе и неплоскостности пола ошибка гомографии возрастает.
2. **Качество гомографии зависит от разметки**: ручной выбор 4 точек чувствителен к неточности.
3. **Калибровка камеры может отсутствовать**: без undistort периферийные ошибки выше.
4. **Плотные сцены/окклюзии**: вероятность ID-switch и потерь трека увеличивается.
5. **Метрики MOT не считаются внутри проекта**: MOTA/IDF1/HOTA не реализованы, есть только экспорт MOT-формата.
6. **ROI-фильтрация в детекторе не завершена логически**: `set_roi` есть, но фильтрация внутри `detect` не применяется.
7. **Часть калибровочных tool-скриптов содержит hardcoded пути**, требует адаптации под среду запуска.

---

## 15. Возможные улучшения

1. **Neural homography**: обучение модели оценки плоскостного преобразования с учетом сцены.
2. **Multi-camera fusion**: склейка траекторий между камерами и глобальный re-identification.
3. **Усиление трекинга**:
   - адаптивные пороги ассоциации;
   - motion+appearance fusion;
   - post-hoc коррекция ID-switch.
4. **Online calibration**: автоматическая подстройка `H` во времени при дрейфе камеры.
5. **Стандартизованный benchmarking**: интеграция `motmetrics` для MOTA/MOTP/IDF1/HOTA.
6. **Улучшение конфигурируемости**:
   - вынос всех численных параметров и `imgsz` в единый конфиг;
   - унификация путей и удаление дублирующихся legacy-модулей.

---

## 16. Соответствие файлов и ответственности (для главы "Разработка системы")

- `src/main.py` - декомпозиция pipeline на стадии `detect_track`, `map_to_metric`, `visualize`, `metrics`.
- `src/processors/video_processor.py` - офлайн цикл кадр->детекция->трекинг->JSON.
- `src/processors/stream_processor.py` - production-like потоковый режим с батчированием и экспортом.
- `src/core/detector.py` - детектор людей YOLO.
- `src/core/tracker_factory.py` + `src/core/*_adapter.py` - абстракция над несколькими трекерами.
- `src/io_results/tracking_io.py` - канонический JSON формат треков и валидация.
- `src/utils/homography.py` - хранение/применение матрицы `H`.
- `src/transforms/homography_mapper.py` - перевод треков в координаты плана.
- `src/visualization/runner.py`, `src/visualization/visualizer.py` - визуальные артефакты.
- `src/evaluation/metrics_runner.py` - агрегированные метрики и экспорты.
- `src/evaluation/homography_accuracy_tester.py` - эксперимент по пространственной точности.
- `src/evaluation/mot_benchmark_runner.py` - генерация MOTChallenge-совместимого результата.

---

## 17. Краткие выводы

Проект представляет завершенный прикладной CV pipeline для задачи "люди на видео -> траектории на плане". Сильная сторона - модульность и наличие нескольких трекеров/режимов исполнения (офлайн и поток). Ключевые направления для научно-технического развития: повышение геометрической точности, формализация benchmark-метрик MOT и расширение до мультикамерной аналитики.

