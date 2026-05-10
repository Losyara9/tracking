## 1. Project Overview

Система предназначена для **детекции людей на видео**, **трекинга траекторий движения** и **визуализации этих траекторий на 2D‑плане помещения** (вид сверху).  
Основной сценарий: на вход подаётся видео с фиксированной камеры, система автоматически находит людей, отслеживает их во времени, переводит координаты из пикселей изображения в координаты «на полу» через гомографию и строит визуальные и табличные отчёты по траекториям.

Ключевые задачи:
- автоматический анализ потока с камеры (или заранее записанного видео);
- устойчивое отслеживание людей (ID‑консистентность по кадрам);
- отображение посещаемости/маршрутов на плане помещения;
- экспорт метрик и траекторий для последующего анализа (Excel / JSON / PDF).

Основной entrypoint для запуска пайплайна — `main.py`.

---

## 2. Main Features

- **Детекция людей**
  - Используется модель `YOLO` (через библиотеку `ultralytics`), на вход подаётся RGB‑кадр.
  - Фильтрация по классу `person` (`class_id = 0`).
  - Дополнительные фильтры по размеру бокса, aspect‑ratio и по ROI‑области.

- **Трекинг**
  - **IoU‑трекер**: собственная реализация в `core.tracker.HumanTracker`, сопоставление детекций и треков по IoU‑матрице.
  - **DeepSORT**: адаптер к библиотеке `deep_sort_realtime` в `core.deepsort_tracker_adapter.DeepSortTrackerAdapter`.
  - Выбор трекера осуществляется фабрикой `core.tracker_factory.create_tracker("iou" | "deepsort" | "bytetrack" | "sort")`.

- **Визуализация траекторий**
  - Отрисовка bbox’ов, ID и «нижней точки» человека (ступни) на исходном видео.
  - Построение 2D‑карты пола и отрисовка траекторий в мировых координатах (вид сверху).

- **Преобразование координат (гомография)**
  - Класс `utils.homography.HomographyTransformer` вычисляет матрицу гомографии между изображением и плоскостью пола.
  - Поддержка относительного масштаба (нормализованные координаты) и реального масштаба (метры).

- **Опциональная калибровка камеры**
  - Скрипт `scripts/extract_calibration_frames.py` — извлечение кадров для калибровки внутренней оптики.
  - Скрипт `scripts/calibrate_camera.py` — классическая калибровка камеры по шахматной доске, сохранение `calibration_result.json`.
  - В `main.py` калибровка камеры используется для undistort кадров перед детекцией.

- **Экспорт данных**
  - Класс `utils.export.TrajectoryExporter` экспортирует:
    - **JSON** — список треков и точек;
    - **Excel (XLSX)** — детальные точки и сводка по трекам;
    - **PDF** — отчёт с таблицами метрик по каждому треку.
  - Отдельный JSON с общими метриками по видео (FPS, длина пути и др.) сохраняется в `results/`.

---

## 3. Project Architecture

Проект логически делится на несколько подсистем:

- **Ядро трекинга (`core/`)**
  - `core.detector.HumanDetector` — обёртка над YOLO, детекция людей + фильтры.
  - `core.tracker.HumanTracker` — реализация IoU‑трекера.
  - `core.base_tracker.BaseTracker` — абстрактный интерфейс для любых трекеров.
  - `core.iou_tracker_adapter.IOUTrackerAdapter` — адаптер IoU‑трекера к `BaseTracker`.
  - `core.deepsort_tracker_adapter.DeepSortTrackerAdapter` — адаптер DeepSORT.
  - `core.tracker_factory.create_tracker` — фабрика, выбирающая реализацию трекера по имени.

- **Утилиты и геометрия (`utils/`)**
  - `utils.homography.HomographyTransformer` — расчёт и применение гомографии.
  - `utils.floor_map.FloorMapGenerator` + `interactive_calibration` — генерация карты пола и интерактивная разметка 4 углов.
  - `utils.visualization.TrajectoryVisualizer` — отрисовка треков на видео и на 2D‑карте.
  - `utils.smoothing.CoordinateSmoother` — сглаживание координат «ступни» трека.
  - `utils.export.TrajectoryExporter` — экспорт траекторий в JSON/XLSX/PDF.

- **Скрипты калибровки (`scripts/`)**
  - `scripts/extract_calibration_frames.py` — подготовка кадров для калибровки камеры.
  - `scripts/calibrate_camera.py` — вычисление `camera_matrix` и `dist_coeffs`.

- **Конфигурация (`config.py`)**
  - Глобальные параметры модели, трекинга, гомографии, путей к данным, цветов и т.п.

- **Главный пайплайн (`main.py`)**
  - Парсинг аргументов командной строки.
  - Инициализация детектора, трекера, гомографии, карты пола, визуализатора и экспортера.
  - Основной цикл обработки видео.
  - Подсчёт и сохранение метрик, финальная генерация 2D‑карт.

### Основной pipeline обработки видео

1. Парсинг аргументов (`--video`, `--output`, `--calibration`, `--export`, `--show`, `--no-2d`).
2. Инициализация:
   - `HumanDetector` (YOLO + фильтры);
   - трекер через `create_tracker("bytetrack")` (используется по умолчанию в `main.py`);
   - `HomographyTransformer` и `FloorMapGenerator` (по наличию/отсутствию файла гомографии и аргумента `--no-2d`);
   - `TrajectoryVisualizer` и при необходимости `CoordinateSmoother`.
3. Открытие видео через `cv2.VideoCapture`, чтение базовых параметров (FPS, ширина, высота, количество кадров).
4. Загрузка параметров **калибровки камеры** (если есть `calibration_result.json`) и настройка undistort.
5. При отсутствии файла гомографии и если 2D не отключена:
   - интерактивная калибровка (`interactive_calibration`), пользователь кликает 4 маркера на первом кадре;
   - `FloorMapGenerator` генерирует мировые точки;
   - `HomographyTransformer.calibrate` строит матрицу гомографии;
   - опционально сохраняется файл гомографии.
6. Основной цикл кадров:
   - чтение кадра и undistort (если есть калибровка камеры);
   - детекция людей (`HumanDetector.detect`);
   - обновление трекера (`tracker.update`);
   - отрисовка bbox’ов и треков на видео (`TrajectoryVisualizer.draw_track_video_feed`);
   - при наличии гомографии и карты пола — перевод всех точек треков в мировые координаты и отрисовка траекторий на 2D‑карте (`draw_trajectory_on_map`);
   - вывод окон (если указан `--show`) и/или запись видеофайлов с разметкой;
   - логирование прогресса и FPS.
7. После завершения:
   - подсчёт итоговых метрик (FPS, количество треков, длина пути и др.) и сохранение в `results/<video>_metrics.json`;
   - дополнительный расчёт экспериментальных метрик и генерация финального изображения `*_2d_trajectories.png` (вид сверху) при наличии гомографии;
   - при указании `--export` — формирование JSON/XLSX/PDF отчётов.

---

## 4. Folder Structure

Фактическая структура может быть шире, но ключевые директории следующие (логически):

```text
.
├── main.py                  # Главный CLI‑entrypoint, полный видео‑пайплайн
├── config.py                # Глобальные настройки (пути, модель, трекинг, визуализация, экспорт)
├── core/
│   ├── detector.py          # YOLO‑детектор людей с фильтрами
│   ├── tracker.py           # IoU‑трекер (HumanTracker)
│   ├── base_tracker.py      # Абстрактный базовый интерфейс трекера
│   ├── iou_tracker_adapter.py      # Адаптер HumanTracker к BaseTracker
│   ├── deepsort_tracker_adapter.py # Адаптер DeepSORT к BaseTracker
│   └── tracker_factory.py   # Фабрика выбора трекера по имени
├── utils/
│   ├── homography.py        # Гомография: калибровка, трансформация точек/траекторий
│   ├── floor_map.py         # Генерация карты пола и интерактивная калибровка (4 точки)
│   ├── visualization.py     # Отрисовка bbox’ов и траекторий на видео и карте
│   ├── export.py            # Экспорт траекторий и метрик (JSON/XLSX/PDF)
│   └── smoothing.py         # Сглаживание координат траекторий
├── scripts/
│   ├── extract_calibration_frames.py  # Извлечение кадров для калибровки камеры
│   └── calibrate_camera.py            # Калибровка камеры по шахматной доске
├── data/
│   ├── videos/               # Входные видео (в т.ч. для калибровки)
│   ├── floor_plans/          # Планы помещений / вспомогательные данные (опционально)
│   └── yolo/                 # Модели YOLO (например, yolov8n.pt)
├── outputs/                  # Генерируемые финальные артефакты (изображения, отчёты)
├── logs/                     # Логи работы системы
└── results/                  # JSON‑файлы с метриками по видео
```

Назначение директорий:
- **`core/`**: низкоуровневая логика детекции и трекинга.
- **`utils/`**: поддерживающие модули для гомографии, карты пола, визуализации, экспорта и сглаживания.
- **`scripts/`**: вспомогательные одноразовые/сервисные скрипты (калибровка камеры и подготовка данных).
- **`data/`**: входные данные (видео, модели, планы помещений).
- **`outputs/`**: итоговые визуализации и экспорты.
- **`results/`**: агрегированные числовые метрики по запускам.

---

## 5. Core Components

### 5.1 Human detection

Реализовано в `core.detector.HumanDetector`:

- Используется модель `YOLO` из пакета `ultralytics` (`YOLO(self.model_name)`).
- Детектор запускается на каждом кадре с параметрами:
  - `conf = config.CONFIDENCE_THRESHOLD`;
  - `iou = config.IOU_THRESHOLD`;
  - `classes = config.CLASS_IDS` (по умолчанию `[0]`, только люди).
- На выходе получается список детекций с полями:
  - `bbox = [x1, y1, x2, y2]` в пикселях;
  - `confidence` — уверенность детекции;
  - `class_id` — ID класса (0 для `person`).

После «сырых» детекций выполняются фильтры:
- **Фильтр по размеру** (`size_filter`):
  - минимальная ширина/высота бокса как доли размера кадра (`MIN_BBOX_*_RATIO`) и как абсолютное значение в пикселях (`MIN_BBOX_*_ABS`);
  - отсеиваются слишком маленькие боксы.
- **Фильтр по aspect‑ratio** (`aspect_ratio_filter`):
  - допустимый диапазон `height/width` задаётся в `config.MIN_ASPECT_RATIO` и `config.MAX_ASPECT_RATIO`;
  - отсеиваются вытянутые/плоские боксы, не похожие на человека.
- **Фильтр по ROI** (`roi_filter`):
  - если включён `config.ENABLE_ROI_FILTER` и задан полигон `roi_points`, проверяется, попадает ли нижняя центральная точка бокса (ступни) в расширенный ROI‑полигон;
  - расширение полигона на `config.ROI_MARGIN_PIXELS` пикселей для учёта неточности кликов;
  - при `ROI_ONLY_LOW_CONFIDENCE = True` фильтр применяется только к детекциям с `confidence` ниже `ROI_CONFIDENCE_THRESHOLD`.
- **NMS (Non‑maximum suppression)**:
  - через `cv2.dnn.NMSBoxes`, удаляются перекрывающиеся детекции.

Таким образом, трекер получает уже очищенный набор детекций, минимизирующий ложные срабатывания.

### 5.2 Tracking

Общий интерфейс трекеров описан в `core.base_tracker.BaseTracker`:
- `update(detections, frame=None) -> List[Dict]` — обновить состояние по текущим детекциям;
- `get_all_tracks()` — получить список текущих активных треков;
- `get_all_tracks_history()` — получить полную историю треков (включая завершённые);
- `reset()` — сбросить состояние.

#### 5.2.1 IoU tracker

Реализация в `core.tracker.HumanTracker` + адаптер `core.iou_tracker_adapter.IOUTrackerAdapter`:

- Каждый трек хранится в объекте `Track`:
  - `track_id` — уникальный ID;
  - `bbox` — текущий бокс;
  - `frame_id`, `hits`, `age`, `time_since_update`;
  - `trajectory` — список `(frame_id, bbox)` на всём протяжении трека;
  - `center` — центр bbox.
- На каждом кадре:
  - возраст всех треков увеличивается;
  - строится матрица IoU между текущими треками и новыми детекциями (`calculate_iou`);
  - формируется список кандидатов `(iou, track_idx, det_idx)`, отфильтрованных по порогу (например `IoU > 0.3`);
  - кандидаты сортируются по убыванию IoU и greedily матчингует детекции к трекам, пока ни один трек и детекция не будут использованы более одного раза;
  - совпавшие треки обновляются (новый bbox, `hits`, `trajectory`, `center`);
  - по несопоставленным детекциям создаются новые треки.
- Удаление треков:
  - если `time_since_update >= max_age` (из `config.MAX_AGE`), трек считается завершённым и переносится в `completed_tracks`.
- На выход для визуализации/аналитики отдаются только подтверждённые треки (`hits >= MIN_HITS`).

Такой трекер прост и быстрый, хорошо работает при умеренном числе людей и относительно малых перекрытиях.

#### 5.2.2 DeepSORT

Реализовано как адаптер `core.deepsort_tracker_adapter.DeepSortTrackerAdapter`:

- Внутри используется `deep_sort_realtime.deepsort_tracker.DeepSort`.
- На вход `update`:
  - детекции переводятся в формат DeepSORT: список кортежей `([x, y, w, h], score, "person")`;
  - опционально передаётся целый кадр (`frame`) для возможностей re‑id.
- DeepSORT возвращает список объектов `track`, для каждого:
  - проверяется `track.is_confirmed()`;
  - берутся bbox в формате LTRB (`track.to_ltrb()`);
  - ID трека (`track.track_id`);
  - обновляется `track_history[track_id]` — список `(frame_id, bbox)`.
- На выход:
  - список треков с полями:
    - `track_id`, `bbox`, `center`, `trajectory` (полная история).
- `get_all_tracks_history`:
  - собирает «замороженную» историю по всем трекам.

DeepSORT даёт более устойчивый трекинг при сложных пересечениях и перекрытиях, используя appearance‑фичи, но требует больше вычислительных ресурсов.

#### 5.2.3 Выбор трекера

Фабрика `core.tracker_factory.create_tracker(name)`:
- `"iou"` → `IOUTrackerAdapter`;
- `"deepsort"` → `DeepSortTrackerAdapter`;
- при неизвестном имени — `ValueError("Unknown tracker")`.

В `main.py` сейчас явно используется `create_tracker("bytetrack")`.  
Переключение реализаций можно сделать через параметр конфигурации или аргумент CLI.

### 5.3 Homography and floor mapping

#### 5.3.1 Homography

Класс `utils.homography.HomographyTransformer`:

- **Калибровка гомографии**:
  - метод `calibrate(image_points, world_points, real_width_m, real_height_m, knows_real_dimensions)`:
    - `image_points` — список \((x, y)\) в координатах кадра;
    - `world_points` — список \((x, y)\) в «мировых» координатах (0..1 или реальные метры);
    - вызывается `cv2.findHomography` с RANSAC для вычисления матрицы 3×3;
    - если заданы реальные размеры и `knows_real_dimensions=True`, сохраняется информация о масштабе (метры).
- **Преобразование точки**:
  - `transform_point(point)`:
    - если матрица гомографии определена, применяет `cv2.perspectiveTransform`;
    - возвращает координаты в «мировой» системе (как правило нормализованные [0..1]).
- **Преобразование траектории**:
  - `transform_trajectory(trajectory)`:
    - для каждого bbox берёт нижнюю центральную точку (ступни), применяет `transform_point`, формирует список `(frame_id, world_point)`.
- **Сохранение/загрузка**:
  - `save(filepath)` / `load(filepath)`:
    - JSON с матрицей гомографии, флагом калиброванности и параметрами масштаба.

#### 5.3.2 Floor map

Класс `utils.floor_map.FloorMapGenerator`:

- Определяется прямоугольная карта пола с размерами:
  - `FLOOR_MAP_WIDTH_METERS` × `FLOOR_MAP_HEIGHT_METERS`,
  - с разрешением `FLOOR_MAP_PIXELS_PER_METER`.
- Внутри карты выделяется «зона калибровки» (`CALIBRATION_AREA_WIDTH` × `CALIBRATION_AREA_HEIGHT`), располагаемая по центру.
- Вычисляются **мировые точки калибровки** (`calibration_points_world`) — нормализованные координаты четырёх углов зоны калибровки.
- Метод `generate_map()`:
  - создаёт белое изображение;
  - рисует сетку с шагом 0.1m и выделенными линиями каждые 0.5m;
  - подписывает значения координат по осям X/Y (в метрах);
  - при наличии калибровочных точек рисует прямоугольник зоны калибровки и метки TL/TR/BR/BL.

Функция `interactive_calibration(frame)`:
- запускает окно OpenCV, где пользователь кликает 4 маркера в порядке:
  - Top‑Left, Top‑Right, Bottom‑Right, Bottom‑Left;
- на кадре интерактивно рисуются точки, подписи и контуры;
- доступно:
  - `R` — сброс точек;
  - `ESC` — отмена;
  - `ENTER` — завершить, вернуть список 4 точек.

### 5.4 Camera calibration

Калибровка внутренней оптики камеры реализована отдельными скриптами:

- `scripts/extract_calibration_frames.py`:
  - читает видео `VIDEO_PATH`;
  - с равными интервалами выбирает `NUM_FRAMES` кадров;
  - сохраняет их в `OUTPUT_DIR` без изменения разрешения.

- `scripts/calibrate_camera.py`:
  - читает все изображения из `CALIBRATION_IMAGES_DIR`;
  - для каждого ищет внутренние углы шахматной доски размером `CHESSBOARD_SIZE` (7×7 внутренних углов → доска 8×8 клеток);
  - вычисляет 3D‑координаты углов в системе шахматной доски с шагом `SQUARE_SIZE` (в метрах);
  - вызывает `cv2.calibrateCamera`, получает:
    - `camera_matrix`, `dist_coeffs`, векторы вращения/сдвига и RMS‑ошибку;
  - рассчитывает среднюю ошибку репроекции и выводит её;
  - сохраняет `camera_matrix` и `dist_coeffs` в `calibration_result.json`.

В `main.py`:
- при наличии файла `calibration_result.json`:
  - параметры загружаются;
  - для каждого кадра выполняется `cv2.undistort` (или с `getOptimalNewCameraMatrix`);
  - при отсутствии файла — undistort отключён.

> **Важно:** калибровка камеры *опциональна*, но улучшает геометрию и точность проекции на пол, особенно для широкоугольных объективов.

### 5.5 Trajectory generation

Траектории формируются на стороне трекеров:

- **IoU‑трекер**:
  - в `Track.trajectory` записываются пары `(frame_id, bbox)` при каждом обновлении;
  - при завершении трека история переносится в `completed_tracks`;
  - `get_all_tracks_history` возвращает как активные, так и завершённые треки.

- **DeepSORT**:
  - `DeepSortTrackerAdapter` ведёт `track_history[track_id]` с аналогичными парами `(frame_id, bbox)`;
  - `trajectory` включается в структуру трека, возвращаемую из `update` и `get_all_tracks_history`.

В `main.py`:
- для 2D‑карты:
  - для каждого трека берётся история `trajectory`;
  - для каждого bbox считается нижняя центральная точка (ступни);
  - по желанию через `CoordinateSmoother` выполняется экспоненциальное или скользящее сглаживание;
  - точка пропускается через `HomographyTransformer.transform_point`, получая координаты в «мировой» системе;
  - формируется список `(frame_id, world_point)` для всего трека (`world_trajectory`).

### 5.6 Visualization

Реализовано в `utils.visualization.TrajectoryVisualizer`:

- **На видео:**
  - `draw_detection` — рисует прямоугольник bbox, фон и подписи (ID / confidence).
  - `draw_track_video_feed`:
    - вызывает `draw_detection` для bbox’а;
    - рисует жёлтую точку в позиции ступни;
    - используется в основном цикле `main.py` для формирования `video_feed_frame`.

- **На 2D‑карте:**
  - `draw_trajectory_on_map(floor_map, world_trajectory, track_id, current_position)`:
    - переводит нормализованные координаты \((x, y) \in [0,1]\) в пиксели карты;
    - рисует линии траектории и отдельные точки;
    - выделяет стартовую точку зелёным, текущее положение — другим цветом;
    - для разных треков используется различный цвет (HSV hue на основе ID).

В `main.py`:
- при `--show`:
  - отображаются окна `Video feed` и (если есть гомография) `2D floor map`;
  - по нажатию `ESC` — досрочное завершение обработки.
- при указании `--output`:
  - создаются два `VideoWriter`:
    - `*_feed.*` — видео с bbox’ами и треками;
    - `*_map.*` — видео с 2D‑картой и траекториями (если доступна гомография).
- в конце при наличии гомографии:
  - формируется итоговая карта с полными траекториями и сохраняется как `*_2d_trajectories.png`.

---

## 6. Processing Pipeline (step‑by‑step)

Ниже последовательность действий при стандартном запуске:

1. **Запуск из консоли**:
   - пользователь вызывает `python main.py --video path/to/video.mp4 [опции]`.
2. **Проверка входных данных**:
   - проверяется существование видеофайла;
   - инициализируется `HumanDetector` с параметрами из `config.py`;
   - инициализируется трекер через `create_tracker("bytetrack")`.
3. **Загрузка параметров камеры (опционально)**:
   - при наличии `scripts/calibration_result.json` загружаются `camera_matrix` и `dist_coeffs`.
4. **Подготовка гомографии и 2D‑карты**:
   - если указан `--calibration` и файл существует:
     - создаётся `HomographyTransformer` и загружается матрица из файла;
   - если файл не найден и 2D‑режим не отключён (`--no-2d` не указан):
     - берётся первый кадр;
     - выполняется интерактивная калибровка (`interactive_calibration`);
     - создаётся `FloorMapGenerator` и вычисляются мировые точки;
     - `HomographyTransformer.calibrate` строит гомографию и, при указанном `--calibration`, сохраняет её.
5. **Инициализация визуализации и сглаживания**:
   - создаётся `TrajectoryVisualizer`;
   - при наличии гомографии и включённом сглаживании (`SMOOTHING_METHOD != "none"`) создаётся `CoordinateSmoother`.
6. **Настройка записи видео (опционально)**:
   - если указан `--output`:
     - создаются `VideoWriter` для исходного видео с разметкой и, при возможности, для 2D‑карты.
7. **Основной цикл кадров**:
   - читается очередной кадр из `cv2.VideoCapture`;
   - при наличии параметров камеры кадр undistort’ится;
   - детектор `HumanDetector.detect` возвращает список детекций людей;
   - трекер `tracker.update(detections, frame)` обновляет треки и формирует `tracks`;
   - на копии кадра рисуются bbox’ы, ID и точки ступней для всех треков;
   - если есть гомография и 2D‑карта:
     - генерируется карта пола (`floor_map_generator.generate_map()`);
     - для каждого трека:
       - текущая и исторические bbox’ы переводятся в мировые координаты;
       - строится `world_trajectory`;
       - визуализатор рисует траекторию на карте;
   - на видео выводится вспомогательный текст (номер кадра, FPS, число треков);
   - по желанию кадры показываются в реальном времени (`--show`) и/или записываются на диск (`--output`);
   - каждые 30 кадров логируются прогресс и оценочный FPS обработки.
8. **Завершение обработки**:
   - освобождение ресурсов (видео, `VideoWriter`, окна OpenCV);
   - подсчёт итоговой статистики (общее время, средний FPS, общее число треков);
   - сохранение JSON с метриками (`results/<video>_metrics.json`);
   - расчёт экспериментальных метрик движения (длина пути, средний шаг, стабильность траектории);
   - формирование финальной 2D‑карты с полной историей треков и сохранение в PNG.
9. **Экспорт траекторий (опционально)**:
   - при указании `--export` (`xlsx` / `json` / `pdf`) через `TrajectoryExporter`:
     - формируются подробные таблицы с точками, скоростями, зонами и паттернами движения;
     - при наличии реальных размеров и гомографии значения выдаются в метрах, иначе в пикселях.

---

## 7. Configuration

Все основные параметры задаются в `config.py`. Ниже ключевые группы:

- **Пути и директории**
  - `BASE_DIR`, `DATA_DIR`, `VIDEOS_DIR`, `FLOOR_PLANS_DIR`, `OUTPUT_DIR`, `LOGS_DIR`;
  - при импорте модуля директории создаются автоматически, если отсутствуют.

- **Модель детекции**
  - `MODEL_PATH` / `MODEL_NAME` — путь/имя YOLO‑модели;
  - `CONFIDENCE_THRESHOLD` — порог уверенности;
  - `IOU_THRESHOLD` — порог IoU для NMS;
  - `CLASS_IDS` — список классов (по умолчанию люди).

- **Фильтры детекции**
  - `MIN_BBOX_HEIGHT_RATIO`, `MIN_BBOX_WIDTH_RATIO` — минимальные размеры бокса в долях кадра;
  - `MIN_BBOX_HEIGHT_ABS`, `MIN_BBOX_WIDTH_ABS` — минимальные абсолютные размеры в пикселях;
  - `MIN_ASPECT_RATIO`, `MAX_ASPECT_RATIO` — допустимый диапазон отношения сторон;
  - `ENABLE_ROI_FILTER`, `ROI_MARGIN_PIXELS`, `ROI_ONLY_LOW_CONFIDENCE`, `ROI_CONFIDENCE_THRESHOLD` — настройки ROI‑фильтра.

- **Трекинг**
  - `TRACKING_METHOD` (сейчас не используется напрямую в `main.py`, но может быть использован для выбора трекера);
  - `MAX_AGE` — сколько кадров «терпеть» потерянный трек;
  - `MIN_HITS` — сколько обновлений нужно для того, чтобы трек считался валидным.

- **Видео**
  - `VIDEO_FPS`, `VIDEO_WIDTH`, `VIDEO_HEIGHT` — дефолтные значения, если не удаётся прочитать из файла.

- **Гомография и калибровка**
  - `CALIBRATION_FILE`, `HOMOGRAPHY_FILE` — дефолтные пути для сохранения калибровок;
  - `FLOOR_MAP_WIDTH_METERS`, `FLOOR_MAP_HEIGHT_METERS`, `FLOOR_MAP_PIXELS_PER_METER`;
  - `CALIBRATION_AREA_WIDTH`, `CALIBRATION_AREA_HEIGHT` — размеры рабочей зоны.

- **Визуализация**
  - `TRAJECTORY_COLOR`, `BBOX_COLOR`, `TEXT_COLOR`;
  - `TRAJECTORY_LENGTH` — сколько последних точек траектории показывать.

- **Сглаживание**
  - `SMOOTHING_METHOD` — `"exponential"`, `"moving_average"` или `"none"`;
  - `SMOOTHING_ALPHA` — параметр экспоненциального сглаживания;
  - `SMOOTHING_WINDOW_SIZE` — окно для скользящего среднего.

- **Экспорт**
  - `EXPORT_FORMATS = ["xlsx", "json", "pdf"]` — допустимые форматы экспорта.

---

## 8. How to Run

### 8.1 Зависимости

Минимальный набор библиотек (примерно, может отличаться по версии):
- `python >= 3.9`;
- `opencv-python`;
- `numpy`;
- `ultralytics` (YOLO);
- `deep-sort-realtime`;
- `pandas`;
- `openpyxl`;
- `reportlab`.

Рекомендуется использовать виртуальное окружение:

```bash
python -m venv .venv
.venv\Scripts\activate  # Windows
pip install -r requirements.txt  # если файл есть
```

Или установить пакеты вручную, опираясь на импорты в коде.

### 8.2 Подготовка моделей и данных

1. Скачайте модель YOLO (например `yolov8n.pt`) и поместите её в `data/yolo/` или укажите путь через переменную окружения `MODEL_PATH`.
2. Поместите входное видео в `data/videos/` (или используйте любой путь).
3. (Опционально) выполните калибровку камеры:
   - `python scripts/extract_calibration_frames.py`;
   - `python scripts/calibrate_camera.py`;
   - убедитесь, что `calibration_result.json` доступен по пути, который использует `main.py`.

### 8.3 Запуск основного пайплайна

Базовый запуск:

```bash
python main.py --video path/to/video.mp4 --show
```

Полезные опции:
- `--output path/to/output.mp4` — сохранить видео с разметкой (`*_feed.mp4`) и 2D‑карту (`*_map.mp4`, если доступна гомография).
- `--calibration path/to/homography.json` — использовать заранее сохранённую гомографию (иначе будет предложена интерактивная калибровка).
- `--export xlsx` / `json` / `pdf` — экспортировать траектории и метрики в указанный формат.
- `--show` — показывать окна `Video feed` и `2D floor map` во время обработки.
- `--no-2d` — отключить 2D‑визуализацию (гомография и карта пола не используются).

---

## 9. Outputs

Система может генерировать несколько типов выходных данных:

- **Видео**
  - `*_feed.<ext>` — ролик с исходным видео и наложенными bbox’ами/ID/статистикой.
  - `*_map.<ext>` — ролик с 2D‑картой пола и движущимися траекториями (если есть гомография).

- **Статистические JSON‑метрики (per‑video)**
  - сохраняются в директорию `results/`:
    - `<video_stem>_metrics.json` — базовые метрики (число кадров, средний FPS, число треков и др.);
    - дополнительные файлы (например, `_metrics_raw.json`, `_metrics_withcalib.json`, `_metrics_iou.json`) могут использоваться для сравнения разных режимов.

- **Финальная 2D‑визуализация**
  - PNG‑изображение `*_2d_trajectories.png` — вид сверху с полностью отрисованными траекториями всех треков.

- **Экспорт траекторий (через `TrajectoryExporter`)**
  - **JSON**:
    - структура треков и точек, включая bbox’ы, ID, нормализованные координаты и (опционально) координаты в метрах.
  - **Excel (XLSX)**:
    - лист `summary` — сводные метрики по каждому треку:
      - длительность, длина пути, средняя и максимальная скорость, зона наибольшего пребывания, паттерн движения (линейный/хаотичный/смешанный), время в разных квадрантах (NW/NE/SW/SE) и др.;
    - лист `points` — помеченные поминутно/покадрово точки траекторий (bbox, ступня, нормализованные координаты, координаты в метрах и т.п.).
  - **PDF**:
    - отчёт с заголовком, резюме и вертикальными таблицами по каждому треку (метрики аналогичны Excel‑summary).

---

## 10. Limitations

- **Одна камера/одна плоскость пола**
  - Система рассчитана на одну статичную камеру, направленную на одну плоскость пола.
  - Нет natively поддержки нескольких камер или 3D‑реконструкции.

- **Требовательность к качеству калибровки**
  - Точность проекции на пол сильно зависит от:
    - корректной разметки калибровочных точек (4 угла);
    - стабильной калибровки внутренней оптики камеры;
    - отсутствия деформаций (например, «fish‑eye» без учёта undistort).

- **Окклюзии и плотные толпы**
  - При сильных перекрытиях людей возможны переприсвоения ID и ошибки трекинга, особенно в режиме IoU‑трекера.
  - DeepSORT уменьшает проблему, но полностью её не устраняет.

- **Аппаратные требования**
  - YOLO и DeepSORT требуют достаточной вычислительной мощности (желательно GPU) для работы в реальном времени на высоком разрешении.

- **Жёстко прописанные пути в некоторых скриптах**
  - В скриптах калибровки используются абсолютные пути под Windows (`D:/...`), что ограничивает переносимость.

- **Отсутствие полноценного API/UI**
  - Сейчас основной интерфейс — консоль и окна OpenCV.
  - Веб‑интерфейс/REST API не являются основными точками входа (часть веб‑кода удалена).

---

## 11. Possible Improvements

- **Конфигурируемый выбор трекера**
  - Вынести выбор между `"iou"` и `"deepsort"` в CLI (`--tracker iou|deepsort`) и/или конфиг.

- **Лучшее управление конфигурацией**
  - Ввести единый YAML/JSON‑конфиг, из которого подхватывать параметры модели, трекинга, гомографии и экспорта;
  - убрать жёстко прописанные пути из скриптов калибровки.

- **Поддержка нескольких камер / зон**
  - Добавить возможность агрегации траекторий из нескольких камер и перевода в общую мировую систему координат.

- **Улучшение калибровки**
  - Автоматические подсказки/оценка качества калибровки (проверка геометрии, предупреждение о высокой ошибке);
  - сохранение и повторное использование настроек калибровки пола/плана помещения.

- **Расширенный UI и отчёты**
  - Веб‑панель для:
    - загрузки видео;
    - запуска обработки и мониторинга прогресса;
    - просмотра интерактивных траекторий и heatmap’ов.
  - Интерактивные отчёты (например, Jupyter/Plotly) поверх экспортируемых данных.

- **Дополнительные аналитические метрики**
  - Heatmap плотности посещения;
  - статистика по времени пребывания в заданных пользовательских зонах (не только фиксированные квадранты);
  - детекция «подозрительных» паттернов (долгое пребывание, частые возвраты и т.п.).

- **Оптимизация производительности**
  - Батчинг детекций (обработка нескольких кадров сразу при оффлайн‑режиме);
  - адаптивное изменение частоты детекции (реже запускать YOLO на статичных сценах);
  - дополнительная оптимизация отрисовки и экспорта.

Этот README описывает текущее состояние системы и её архитектуру, и может служить отправной точкой для новых разработчиков, которым нужно быстро понять устройство пайплайна, взаимосвязи модулей и возможные направления дальнейшего развития.

# Docker / Multi-stream processing (без интерактивной калибровки)

Новый сценарий для Docker и оффлайн/потоковой обработки нескольких камер:
`stream_processor.py`.

Он принимает список видеопотоков (RTSP/HTTP), для каждой камеры использует заранее сохранённую гомографию и независимо прогоняет детектор YOLO + трекер ByteTrack. Интерактивная разметка 4 точек не выполняется.

## Что нужно подготовить заранее

Для каждой камеры:

1. `homography_path` — JSON-файл с гомографией, загружаемый через `utils.homography.HomographyTransformer.load()`.
2. (Опционально) `camera_calibration_path` — JSON с `camera_matrix` и `dist_coeffs` для `cv2.undistort()`.

Гомография калибруется интерактивно отдельным скриптом и затем переиспользуется в Docker/стрим-режиме.

## Как откалибровать гомографию для камеры (1 раз)

Интерактивная калибровка для RTSP/HTTP/видеофайла:

```bash
python scripts/calibrate_homography.py \
  --url "rtsp://user:pass@192.168.1.10:554/stream" \
  --output data/homographies/cam1_homography.json \
  --real-size 3.2 4.8
```

Опционально (если есть intrinsics для undistort перед кликами):

```bash
python scripts/calibrate_homography.py \
  --url "rtsp://user:pass@192.168.1.10:554/stream" \
  --output data/homographies/cam1_homography.json \
  --camera-calibration data/camera_calibration/cam1_camera_intrinsics.json \
  --real-size 3.2 4.8
```

Скрипт попросит кликнуть 4 точки в порядке TL → TR → BR → BL и сохранит JSON, который затем указывается в `streams.json` как `homography_path`.

## Входной формат потоков

JSON-файл со списком камер. Пример: `data/streams_example.json`.

Пример структуры:

```json
[
  {
    "camera_id": "cam1",
    "url": "rtsp://user:password@192.168.1.10:554/stream",
    "homography_path": "data/homographies/cam1_homography.json",
    "camera_calibration_path": "data/camera_calibration/cam1_camera_intrinsics.json",
    "output_stem": "cam1"
  }
]
```

Поле `url` может быть:
- **`0`, `1`, ...** — индекс локальной камеры (встроенная вебка ноутбука обычно `0`);
- **`rtsp://...` / `http(s)://...`** — сетевой поток;
- **`path/to/video.mp4`** — видеофайл.

## Структура выходных данных

Все результаты складываются в:
`outputs/<camera_id>/`

Внутри:
- `videos/` — видео с `bbox + ID` (и “ступнями”);
- `maps/` — 2D-карта траекторий;
- `exports/` — `tracks.json`, `tracks.xlsx`, `tracks.pdf`;
- `*_batch_XXXXXX_metrics.json` — метрики каждого батча;
- `*_session_summary.json` — сводка по всей сессии обработки камеры.

### Батч-сохранение для 24/7 потоков

Для realtime-режима реализована ротация результатов:
- задаётся `--batch-seconds N`;
- каждые `N` секунд закрывается текущий батч и сохраняется отдельный набор артефактов;
- имена файлов получают суффикс `batch_000001`, `batch_000002`, ...

Примеры файлов одного батча:
- `videos/cam1_batch_000012_feed.mp4`
- `maps/cam1_batch_000012_2d_trajectories.png`
- `exports/cam1_batch_000012_tracks.json` (и `.xlsx`, `.pdf`)
- `cam1_batch_000012_metrics.json`

## Пайплайн обработки одного потока

`process_one_stream()`:
1. Инициализирует `HumanDetector` (YOLO) и `ByteTrack` через `core.tracker_factory.create_tracker("bytetrack")`.
2. Загружает `HomographyTransformer` из `homography_path`.
3. Создаёт `FloorMapGenerator` для 2D-плана.
4. **НЕ открывает** `cv2.VideoCapture`. Кадры приходят из `multiprocessing.Queue`, которую наполняет `FrameGrabber` (thread в главном процессе).
5. На каждом кадре (из очереди):
   - детектит людей (`detector.detect`);
   - обновляет треки (`tracker.update`);
   - берёт нижнюю точку bbox (“ступни”), преобразует через гомографию в world-координаты;
   - аккумулирует `world_trajectories` для финальной карты.
6. После завершения:
   - генерирует финальную 2D-карту и сохраняет PNG;
   - экспортирует метрики и траектории в `json/xlsx/pdf` через `utils.export.TrajectoryExporter`.

## Важное про Windows и встроенную веб‑камеру (url=0)

На Windows некоторые backend’ы OpenCV (например MSMF) **не позволяют открыть встроенную камеру внутри spawn-процесса**.  
Поэтому в `stream_processor.py` камера/поток открывается **в главном процессе** (в потоке `FrameGrabber`), а воркеры читают только кадры из очередей.

## Гайд запуска

### Локально

```bash
python stream_processor.py \
  --streams-json data/streams_example.json \
  --output-root outputs \
  --tracker bytetrack \
  --export-formats json,xlsx,pdf \
  --batch-seconds 15 \
  --queue-size 8 \
  --max-concurrency 4 \
  --duration-seconds 600
```

Если поток бесконечный (RTSP), используйте `--duration-seconds` или `--max-frames`.

### Подключение к локальной веб‑камере (ноутбук, Windows)

В `streams.json` для встроенной камеры укажите `url: 0` (числом; строка `"0"` тоже поддерживается, но лучше числом):

```json
[
  {
    "camera_id": "cam0",
    "url": 0,
    "homography_path": "data/homographies/cam0.json",
    "camera_calibration_path": null,
    "output_stem": "laptop_cam"
  }
]
```

Запуск (пример — 300 кадров, без 2D-карты и без видео, только экспорты):

```bash
python stream_processor.py --streams-json data/streams_webcam.json --max-frames 300 --no-2d --no-save-video --export-formats json,xlsx,pdf
```

### В Docker (headless)

Код не использует `cv2.imshow`, флаг `--show` не нужен.

```bash
python stream_processor.py \
  --streams-json /app/data/streams.json \
  --output-root /app/outputs \
  --tracker bytetrack \
  --export-formats json,xlsx,pdf \
  --batch-seconds 10 \
  --queue-size 8 \
  --max-concurrency 4 \
  --max-frames 1800
```

#### Про камеры в контейнере

- **RTSP/HTTP камеры**: контейнеру нужен доступ в сеть до камер (и DNS/маршрутизация).
- **Локальная USB/встроенная камера**:
  - Linux: обычно нужно пробросить устройство (`--device=/dev/video0:/dev/video0`) и права.
  - Windows + Docker Desktop: проброс встроенной камеры в Linux-контейнер часто проблемный; для нескольких камер обычно используют **RTSP** (камеры или RTSP-сервер/граббер на хосте).

### CLI для одного видео (legacy)

Если нужно остаться на старом сценарии (может быть интерактивная калибровка при отсутствии гомографии):
```bash
python main.py --video data/videos/sample.mp4 --export json
```

## Modular architecture for experiments

Проект теперь поддерживает два режима работы:
- полный пользовательский pipeline через `main.py`;
- модульный запуск отдельных этапов для экспериментов и независимого тестирования.

Новый основной поток данных:

```text
detect_track -> tracking_results.json -> map_to_metric -> mapped_results.json -> visualize -> metrics/export
```

### Универсальный промежуточный формат

После этапа detect+track сохраняется `tracking_results.json` со схемой `tracking_results/v1`.

Каждая запись содержит:
- `frame_id`
- `track_id`
- `bbox` в пикселях: `[x1, y1, x2, y2]`
- `center` в пикселях: `[(x1 + x2)/2, y2]`

`center` хранит нижний центр bbox (foot-point), чтобы файл можно было напрямую подавать в модуль гомографии без повторного запуска YOLO.

### Новые модули

- `tracking/detect_track_runner.py`
  - запускает только YOLO + tracker;
  - сохраняет `tracking_results.json`.
- `homography/homography_mapper.py`
  - принимает `tracking_results.json` и homography JSON;
  - сохраняет `mapped_results.json` с `x_norm`, `y_norm`, `x_m`, `y_m`, `x_cal_m`, `y_cal_m`.
- `visualization/visualize_runner.py`
  - строит видео overlay из `tracking_results.json`;
  - строит 2D карту из `mapped_results.json`.
- `evaluation/metrics_runner.py`
  - считает pixel-метрики из `tracking_results.json`;
  - при наличии `mapped_results.json` вызывает `TrajectoryExporter` для `json/xlsx/pdf`.
- `evaluation/mot_benchmark_runner.py`
  - запускает только detect+track;
  - экспортирует MOTChallenge файл в формате `frame,id,x,y,w,h,score,1,-1,-1`.
- `evaluation/homography_accuracy_tester.py`
  - оценивает точность гомографии по контрольным пиксельным и метрическим точкам.

### Полный pipeline через оркестратор

Полный запуск как раньше:

```bash
python main.py --video data/videos/sample.mp4 --output outputs/sample.mp4 --calibration data/homographies/cam1.json --export json
```

По умолчанию `main.py` теперь работает как оркестратор этапов:
- `detect_track`
- `map_to_metric`
- `visualize`
- `metrics`

Можно запускать и отдельную стадию:

```bash
python main.py --video data/videos/sample.mp4 --stage detect_track
python main.py --video data/videos/sample.mp4 --stage map_to_metric --tracking-results results/sample/sample_tracking_results.json --calibration data/homographies/cam1.json
python main.py --video data/videos/sample.mp4 --stage visualize --tracking-results results/sample/sample_tracking_results.json --mapped-results results/sample/sample_mapped_results.json --output outputs/sample.mp4
python main.py --video data/videos/sample.mp4 --stage metrics --tracking-results results/sample/sample_tracking_results.json --mapped-results results/sample/sample_mapped_results.json --export json
```

### Автономный запуск модулей

Только detect+track:

```bash
python tracking/detect_track_runner.py --video data/videos/sample.mp4 --output results/sample_tracking_results.json --tracker bytetrack
```

Только гомографический маппинг:

```bash
python homography/homography_mapper.py --tracking-results results/sample_tracking_results.json --homography data/homographies/cam1.json --output results/sample_mapped_results.json
```

Только визуализация:

```bash
python visualization/visualize_runner.py --video data/videos/sample.mp4 --tracking-results results/sample_tracking_results.json --mapped-results results/sample_mapped_results.json --output-video outputs/sample_feed.mp4 --output-map-video outputs/sample_map.mp4 --output-map-image outputs/sample_2d.png
```

Только метрики и экспорт:

```bash
python evaluation/metrics_runner.py --tracking-results results/sample_tracking_results.json --mapped-results results/sample_mapped_results.json --metrics-output results/sample_metrics.json --export-dir results/exports --export-formats json,xlsx,pdf
```

MOTChallenge / MOT17 без гомографии:

```bash
python evaluation/mot_benchmark_runner.py --mot-seq-dir path/to/MOT17-02-FRCNN --output results/MOT17-02.txt --tracking-output results/MOT17-02_tracking.json
```

Проверка точности гомографии:

```bash
python evaluation/homography_accuracy_tester.py --homography data/homographies/cam1.json --control-points data/homography_points.json --output results/homography_accuracy.json
```

Формат `control-points`:

```json
{
  "pixel_points": [[100, 200], [300, 400]],
  "real_points_m": [[0.5, 1.2], [1.1, 2.0]]
}
```

### Что это даёт

- можно прогонять MOT17 без гомографии;
- можно оценивать точность гомографии без YOLO и трекинга;
- можно повторно строить визуализацию и метрики без повторного запуска детектора;
- при этом полный пользовательский сценарий через `main.py` остаётся рабочим.


