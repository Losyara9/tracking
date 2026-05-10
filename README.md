# Система детекции и трекинга людей с проекцией на 2D‑карту

Проект реализует модульный конвейер: **детекция людей (YOLO)** → **мультиобъектный трекинг** → **(опционально) гомография и метрическая карта пола** → **визуализация и экспорт**. Поддерживается обработка **записанного видео** (офлайн) и **живых потоков** (веб‑камера, RTSP, MJPEG и т.п.).

---

## Содержание

1. [Краткое назначение](#1-краткое-назначение)
2. [Архитектура репозитория](#2-архитектура-репозитория)
3. [Основной функционал](#3-основной-функционал)
4. [Пайплайн обработки записанного видео](#4-пайплайн-обработки-записанного-видео)
5. [Пайплайн живого потока](#5-пайплайн-живого-потока)
6. [Взаимодействие компонентов](#6-взаимодействие-компонентов)
7. [Ключевые модули, файлы и функции](#7-ключевые-модули-файлы-и-функции)
8. [Форматы промежуточных данных](#8-форматы-промежуточных-данных)
9. [Сценарии запуска](#9-сценарии-запуска)
10. [Установка и запуск в разных конфигурациях](#10-установка-и-запуск-в-разных-конфигурациях)
11. [Дополнительные скрипты и оценка качества](#11-дополнительные-скрипты-и-оценка-качества)
12. [Конфигурация (`src/config.py`)](#12-конфигурация-srcconfigpy)

---

## 1. Краткое назначение

- Обнаружение людей на кадре с помощью **Ultralytics YOLO** (по умолчанию класс «person»).
- Сопоставление детекций во времени одним из трекеров: **ByteTrack**, **DeepSORT**, **SORT**, **IoU**, **BoT‑SORT** (через адаптеры и `boxmot` / `supervision` где применимо).
- Перенос опорной точки (по умолчанию **«ступня»**: середина низа bbox) в координаты **нормализованной 2D‑карты** и при наличии метаданных — в **метры**.
- **Визуализация**: видео с bbox/ID и отдельно карта / видео карты; экспорт **JSON / XLSX / PDF** и расчёт **метрик** по сохранённым результатам.

---

## 2. Архитектура репозитория

Исполняемая логика сосредоточена в каталоге **`src/`**. В корне проекта лежат тонкие **точки входа**, которые добавляют `src` в `sys.path` и делегируют вызов внутрь пакета.

```text
.
├── main.py                    # Запуск офлайн‑пайплайна по видеофайлу (обёртка над src/main.py)
├── stream_processor.py        # Запуск обработки потоков (обёртка над src/processors/stream_processor.py)
├── requirements.txt
├── data/                      # Видео, JSON гомографий, пример конфигурации потоков
├── models/                    # Веса YOLO, Re-ID и т.д. (часть файлов может подтягиваться при первом запуске)
├── outputs/                   # Результаты потоковой обработки по умолчанию
├── results/                   # Артефакты по конкретным роликам (по умолчанию для main)
└── src/
    ├── config.py              # Пути, пороги, трекер по умолчанию, карта пола, сглаживание
    ├── main.py                # Оркестратор этапов: детекция/трек → карта → визуализация → метрики
    ├── core/                  # Детектор и фабрика/адаптеры трекеров
    ├── processors/            # Офлайн (видео) и онлайн (потоки)
    ├── transforms/            # Постобработка: гомография по сохранённому JSON трекинга
    ├── visualization/         # Отрисовка поверх видео и карты
    ├── evaluation/            # Метрики, MOT‑экспорт, проверка точности гомографии
    ├── io_results/            # Схема и чтение/запись tracking_results.json
    ├── utils/                 # Гомография, карта пола, экспорт, сглаживание, вспомогательная визуализация
    └── tools/                 # Интерактивная калибровка гомографии, кадры для калибровки камеры и др.
```

---

## 3. Основной функционал

| Область | Реализация |
|--------|------------|
| Детекция | `src/core/detector.py` — класс `HumanDetector`, YOLO, фиксированный `imgsz=640` в вызове |
| Трекинг | `src/core/tracker_factory.py` + адаптеры в `src/core/*_adapter.py` |
| Запись треков | `src/io_results/tracking_io.py` — `build_tracking_row`, `write_tracking_results`, `read_tracking_results` |
| Карта / метры | `src/utils/homography.py` + `src/transforms/homography_mapper.py` |
| Визуализация офлайн | `src/visualization/runner.py` — `VisualizationRunner.render` |
| Метрики и экспорт | `src/evaluation/metrics_runner.py` + `src/utils/export.py` |
| Потоки | `src/processors/stream_processor.py` — очередь кадров, процессы, батчи по времени |

---

## 4. Пайплайн обработки записанного видео

Оркестратор — **`src/main.py`** (запускается через **`python main.py`** из корня репозитория).

```mermaid
flowchart LR
  subgraph stage1 [Этап detect_track]
    V[Видео] --> UD[Undistort опционально]
    UD --> D[HumanDetector]
    D --> T[Трекер]
    T --> J[tracking_results.json]
  end
  subgraph stage2 [Этап map_to_metric]
    J --> HM[HomographyMapper]
    G[homography JSON] --> HM
    HM --> M[mapped_results.json]
  end
  subgraph stage3 [Этап visualize]
    J --> Vis[VisualizationRunner]
    M --> Vis
    Vis --> OV[Видео с разметкой]
    Vis --> MapV[Видео или PNG карты]
  end
  subgraph stage4 [Этап metrics]
    J --> Met[MetricsRunner]
    M --> Met
    Met --> MetJ[metrics.json]
    Met --> Exp[Экспорт xlsx json pdf]
  end
```

**Этапы (`--stage`):**

| Значение | Действие |
|----------|----------|
| `full` | Полный цикл (ниже по порядку) |
| `detect_track` | Видео → детекция/трекинг → `*_tracking_results.json`, метаданные в JSON |
| `map_to_metric` | Трекинг + файл гомографии → `*_mapped_results.json` |
| `visualize` | Видео + JSON треков (+ опционально mapped) → выходные ролики/PNG |
| `metrics` | Метрики и при `--export` — файлы в `results/.../exports/` |

**Гомография при офлайн‑запуске:**

- Если не передан `--no-2d` и не указан `--calibration`, на **первом кадре** видео вызывается интерактивная разметка четырёх точек (`utils/floor_map.interactive_calibration`), затем строится гомография и результат сохраняется (по умолчанию в `data/homography.json`, либо в путь из `--calibration`).
- Те же четыре точки при успешной загрузке из файла используются как **ROI** для `DetectTrackRunner.set_roi` (передача в детектор).

**Калибровка камеры (опционально):** путь задаётся `--camera-calibration`. В `src/main.py` по умолчанию указан путь `scripts/calibration_result.json` — при отсутствии файла шаг undistort просто пропускается. Имеет смысл явно передать, например, `src/tools/calibration_result.json`, если файл лежит там.

---

## 5. Пайплайн живого потока

Модуль **`src/processors/stream_processor.py`** (через **`python stream_processor.py`** из корня) рассчитан на **одну или несколько камер**, конфигурация — **JSON‑массив** (`--streams-json`).

Архитектура процесса (важно для Windows и встроенных веб‑камер):

1. **Поток захвата кадров (`FrameGrabber`)** работает в **основном процессе** (тред): открывает `cv2.VideoCapture`, кладёт кадры в `multiprocessing.Queue` с политикой «хранить самые свежие» при переполнении.
2. **Рабочий процесс** для каждой камеры выполняет детекцию, трекинг, (опционально) гомографию, сглаживание, отрисовку, накопление батча и **экспорт**.
3. Для локальных индексов камеры (`0`, `"0"`) на Windows по умолчанию предпочитается backend **DirectShow** (`CAP_DSHOW`).

Режим **батчей по времени** (`--batch-seconds`): удобно для длительных/круглосуточных сценариев — периодически сбрасываются видео фида, карта 2D, метрики и экспорты.

---

## 6. Взаимодействие компонентов

- **`DetectTrackRunner`** (`video_processor.py`) на каждом кадре вызывает `HumanDetector.detect` и `tracker.update`. Для каждого активного трека формируется строка через **`build_tracking_row`**: в поле `center` попадает **центр ног** (середина по X, низ bbox), что согласовано с последующей гомографией «по полу».
- **`HomographyMapper`** читает `center` из `tracking_results` и через **`HomographyTransformer.transform_point`** получает нормализованные координаты на карте; дополнительно вычисляются `x_m`, `y_m` и координаты относительно зоны калибровки (`x_cal_m`, `y_cal_m`).
- **`VisualizationRunner`** строит покадровую отрисовку bbox/ID по группировке `items` по `frame_id` и синхронно наращивает траектории на 2D‑карте из `mapped_results`.
- **`MetricsRunner`** агрегирует треки, считает пиксельные метрики (длина пути, шаги по центрам), при наличии mapped — готовит **world_trajectories** для экспорта через **`TrajectoryExporter`**.

---

## 7. Ключевые модули, файлы и функции

### `src/main.py`

- **`_prepare_homography`** — интерактивная или файловая инициализация гомографии перед трекингом.
- **`_load_roi_points`** — загрузка четырёх точек из JSON для ROI.
- **`main()`** — разбор CLI, вызов этапов в зависимости от `--stage`, `--no-2d`, `--export`, `--show`.

### `src/processors/video_processor.py`

- **`DetectTrackRunner`** — конструктор создаёт `HumanDetector` и трекер через `create_tracker`.
- **`run_video`** — цикл по кадрам, опциональный undistort, запись `tracking_results.json` и словарь метаданных (FPS обработки, число треков и т.д.).
- Точка входа `if __name__ == "__main__"` — только детекция+трекинг в указанный JSON.

### `src/processors/stream_processor.py`

- **`StreamSpec` / `_load_stream_specs`** — разбор JSON камер.
- **`FrameGrabber`** — захват в главном процессе.
- **`process_one_stream`** — полный цикл для одной камеры (гомография из файла, батчи, экспорт, `session_summary.json`, при ошибке — `error.json`).
- **`main()`** — CLI: `--streams-json`, `--output-root`, `--tracker`, `--batch-seconds`, лимиты по кадрам/времени, очередь и т.д.

### `src/core/detector.py`

- **`HumanDetector.detect`** — инференс YOLO, список словарей `bbox`, `confidence`, `class_id`.
- **`set_roi`** — сохраняет четыре точки (используется пайплайном для согласованности; при необходимости фильтрации по полигону её нужно реализовать/проверить в актуальной версии `detect`).

### `src/core/tracker_factory.py`

- **`create_tracker(name)`** — нормализация имени и выбор адаптера (`bytetrack`, `deepsort`, `sort`, `iou`, `bot` / `botsort` и алиасы).

### `src/transforms/homography_mapper.py`

- **`HomographyMapper.map_rows` / `run`** — чтение треков, запись `mapped_results` с метаданными гомографии.

### `src/visualization/runner.py` и `visualizer.py`

- **`VisualizationRunner.render`** — синхронное проигрывание видео, запись выходных файлов, опционально окна OpenCV.

### `src/evaluation/metrics_runner.py`

- **`MetricsRunner.run`** — `metrics.json`, опционально экспорт в `export_dir`.

### `src/evaluation/mot_benchmark_runner.py`

- **`MOTBenchmarkRunner`** — проход по видео или папке кадров MOT, генерация **MOTChallenge‑совместимого `.txt`** (и опционально `tracking_results.json`).

### `src/utils/homography.py`

- **`HomographyTransformer`** — `calibrate`, `transform_point`, `save` / `load`, флаги реального масштаба и размеры карты.

### `src/utils/floor_map.py`

- **`FloorMapGenerator`**, **`interactive_calibration`** — генерация сетки карты и клики по кадру для четырёх углов зоны.

### `src/utils/export.py`

- **`TrajectoryExporter`** — `export_json`, `export_excel`, `export_pdf`.

### `src/utils/smoothing.py`

- **`CoordinateSmoother`** — используется в потоковом процессоре для сглаживания точки «ступни» (настройки из `config`: метод, alpha, окно).

---

## 8. Форматы промежуточных данных

- **`tracking_results.json`**: `schema: tracking_results/v1`, блок `metadata` (источник, FPS, `processing_fps`, размеры кадра и т.д.), массив `items` с полями `frame_id`, `track_id`, `bbox`, `center`, опционально `confidence`, `source`.
- **`mapped_results.json`**: `schema: mapped_results/v1`, ссылки на исходный трекинг, нормализованные и метрические координаты в каждой строке.

---

## 9. Сценарии запуска

| Сценарий | Команда / модуль |
|----------|------------------|
| Полный офлайн‑пайплайн по файлу | `python main.py --video ...` |
| Только детекция и трекинг | `--stage detect_track` |
| Повторная визуализация без пересчёта треков | `--stage visualize` + пути к JSON |
| Только метрики и экспорт | `--stage metrics` + `--export xlsx` |
| Без 2D‑ветки | `--no-2d` |
| Смена трекера | `--tracker deepsort` (и др.) |
| Ограничение длины | `--max-frames N` |
| Несколько живых потоков | `python stream_processor.py --streams-json data/streams_example.json` |
| MOT / бенчмарк | `python -m src.evaluation.mot_benchmark_runner` (из корня, см. ниже) |

---

## 10. Установка и запуск в разных конфигурациях

### 10.1. Окружение

```bash
cd d:\moya\ucheba\4kurs\diplomchik_cursor
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

Поместите веса детектора в **`models/`** (или укажите путь в `src/config.py`, переменная `MODEL_NAME`). Для **DeepSORT** может потребоваться файл Re‑ID (например, `osnet_x0_25_msmt17.pt` в `models/`).

Все примеры ниже предполагают **текущий каталог = корень репозитория**.

### 10.2. Локально: одно записанное видео

**Базовый полный прогон** (интерактивная гомография при первом запуске, если нет `--calibration`):

```bash
python main.py --video data\videos\your_clip.mp4 --show
```

Артефакты по умолчанию: каталог **`results/<stem_ролика>/`** — `*_tracking_results.json`, `*_mapped_results.json`, `*_metrics.json`.

**С заранее подготовленной гомографией** (без интерактива):

```bash
python main.py --video data\videos\your_clip.mp4 --calibration data\homography.json --show
```

**С коррекцией дисторсии камеры** (если есть JSON с `camera_matrix` и `dist_coeffs`):

```bash
python main.py --video data\videos\your_clip.mp4 --calibration data\homography.json --camera-calibration src\tools\calibration_result.json --output out\run.mp4
```

При `--output out\run.mp4` дополнительно формируются имена вида `out\run_feed.mp4`, `out\run_map.mp4`, `out\run_2d_trajectories.png`.

**Только трекинг в JSON:**

```bash
python main.py --video data\videos\your_clip.mp4 --stage detect_track --no-2d
```

**Альтернатива без оркестратора** (только детекция+трекинг):

```bash
cd src
python -m processors.video_processor --video ..\data\videos\your_clip.mp4 --output ..\results\tracks.json
cd ..
```

(При запуске модулей из `src` текущий каталог должен позволять импортировать `config`, `core`, … — проще использовать корневой `main.py`.)

### 10.3. Онлайн: одна веб‑камера или поток URL

1. **Подготовьте файл гомографии** для этой камеры (один раз). Удобно использовать интерактивный скрипт (см. [раздел 11](#11-дополнительные-скрипты-и-оценка-качества)) с `--url 0` или путём к тестовому видео с тем же ракурсом.

2. **Создайте JSON** со списком потоков. Пример структуры — `data/streams_example.json`:

```json
[
  {
    "camera_id": "cam0",
    "url": 0,
    "homography_path": "data/homography.json",
    "camera_calibration_path": null,
    "output_stem": "laptop_cam"
  }
]
```

Поле **`url`**: целое число или строка с цифрами для индекса устройства, либо строка **RTSP / HTTP MJPEG / путь к файлу** — всё, что понимает `cv2.VideoCapture`.

3. **Запуск:**

```bash
python stream_processor.py --streams-json data\streams_example.json --output-root outputs
```

Полезные опции:

- `--tracker bytetrack` — выбор трекера.
- `--no-2d` — отключить карту и мировые координаты.
- `--no-save-video` — не накапливать покадровое видео с разметкой (экономия места).
- `--batch-seconds 300` — каждые 5 минут новый комплект артефактов.
- `--max-frames 1000` или `--duration-seconds 60` — ограничение для теста.
- `--max-concurrency 2` — число одновременных рабочих процессов.

Результаты: **`outputs/<camera_id>/`** — подкаталоги `videos/`, `exports/`, `maps/`, файлы `*_metrics.json`, `*_session_summary.json`, при сбое — `error.json`.

---

## 11. Дополнительные скрипты и оценка качества

| Файл | Назначение |
|------|------------|
| `src/tools/calibrate_homography.py` | Интерактивная гомография по кадру с камеры/файла/URL; сохранение JSON; опция `--real-size` для метров. Запуск из корня: `python -m src.tools.calibrate_homography --url 0 --output data\my_cam.json` |
| `src/tools/calibrate_camera.py` | Калибровка по шахматной доске; в коде могут быть **жёстко заданные пути** к папке снимков — перед использованием отредактируйте константы под свою машину. |
| `src/tools/extract_calibration_frames.py` | Равномерная выборка кадров из видео для набора калибровочных изображений; также использует **жёстко заданные пути** — правьте `VIDEO_PATH` / `OUTPUT_DIR`. |
| `src/evaluation/mot_benchmark_runner.py` | Экспорт треков в формате MOT Challenge (`--video` или `--mot-seq-dir`, `--output ...txt`). Запуск: `python -m src.evaluation.mot_benchmark_runner --mot-seq-dir MOT17\train\MOT17-02\img1 --output results\MOT17-02.txt --tracker bytetrack` |
| `src/evaluation/homography_accuracy_tester.py` | Оценка ошибки гомографии по контрольным точкам (JSON с `pixel_points` и `real_points_m`). Импорт внутри модуля рассчитан на пакет `src.*`; запускайте из корня: `python -m src.evaluation.homography_accuracy_tester --homography data\homography.json --control-points data\homgraphies\control_points_10.json` |
| `src/transforms/homography_mapper.py` | Автономное применение гомографии к уже сохранённому `tracking_results.json`. |
| `src/visualization/runner.py` | Автономная визуализация по CLI (`--video`, `--tracking-results`, …). |
| `src/evaluation/metrics_runner.py` | Автономный расчёт метрик и экспорт. |

---

## 12. Конфигурация (`src/config.py`)

Наиболее важные параметры:

- **`MODEL_NAME`** — путь к весам YOLO.
- **`CONFIDENCE_THRESHOLD`**, **`IOU_THRESHOLD`**, **`CLASS_IDS`** — пороги и классы.
- **`TRACKING_METHOD`** — трекер по умолчанию для модулей, где CLI не переопределяет.
- **`FLOOR_MAP_*`**, **`CALIBRATION_AREA_*`** — логика размеров карты и зоны калибровки при интерактиве в `main`.
- **`SMOOTHING_*`** — сглаживание в потоковом режиме.
- **`EXPORT_FORMATS`** — допустимые значения для `--export` в `main.py`.

---

## Зависимости

См. **`requirements.txt`**: `ultralytics`, `opencv-python`, `numpy`, `pandas`, `openpyxl`, `reportlab`, `matplotlib`, `supervision`, `boxmot` и др.

---

## Примечания

- Для **GPU** убедитесь, что установлена подходящая сборка **PyTorch** под вашу CUDA (часто ставится отдельно до/после `ultralytics`).
- Кодеки выходного MP4 зависят от сборки OpenCV; при проблемах с записью проверьте доступность **mp4v** на системе.
- В репозитории могут сосуществовать устаревшие файлы в корне (`config.py`, `core/` и т.д. по истории git); **актуальная логика** — в **`src/`** и корневых **`main.py`** / **`stream_processor.py`**.
