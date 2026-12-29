# Лабораторная работа № 4. Регрессия по одному кадру лица

**Го ЦЗЯКУНЬ** · группа **8ВМ53**

[Отчёт в PDF](../../reports/8ВМ53_Го_ЦЗЯКУНЬ_ЛР_4.pdf) · [Все работы](../../README.md)

Исходные данные и результаты запусков в репозиторий не включены. Команды ниже создают выходные файлы локально.

Основа — https://github.com/IlyaKalinovskiy/NeuralNetworks/tree/ef37d375af422dd9c4caf354e5562ceb25562ccf/pytorch
Сохранена лицензия MIT.
Цель — регрессия двух координат по одной фотографии.

## Что изменено

- common/image_processor.py реализует чтение, масштабирование, обрезку, отражение и нормализацию. prepare.py сохраняет uint8 до случайных преобразований.
- common/datasets_parsers/av_parser.py сохраняет имена полей и порядок целей. Для OMG добавлена возможность пропустить точки лица и обработать разделители пути на Linux.
- VEmotionNet/models/pretrained_net.py реализует CNNNet для одного кадра. Готовые веса для старта не требуются.
- common/losses.py реализует TotalLoss, включая формулы (3) и (5) из https://arxiv.org/pdf/1704.08619 .
- VEmotionNet/main.py и config.yml адаптированы для локального запуска. Вместо старых очередей и NetTrainer используются кэш, случайная перестановка и цикл PyTorch. Исходный Accuracy.by_frames и by_clips сохранены и сверяются с расчётом попаданий.
- Запуски MSE и CCC имеют одинаковые параметры. Сравниваются веса после 6-й эпохи, без отбора по валидации.

## Подготовка

Откройте PowerShell в `code/Lab4`. Используйте Python 3.10 x64. Замените путь в `$data` на свой.

```powershell
python -m venv .venv
$py = (Resolve-Path .\.venv\Scripts\python.exe).Path
& $py -m pip install -r requirements.txt
$data = 'D:\NeuralNetworksData\NeuralNetworksData\data.part1'
```

После установки можно проверить код без исходных данных и весов.

```powershell
& $py .\test_lab.py
```

## Обучение

В `$data\OMGEmotionChallenge` нужны две папки. В `omg_TrainVideos` должны находиться `frames/` и `train_data_with_landmarks.txt`, в `omg_ValidVideos` — `frames/` и `valid_data_with_landmarks.txt`. Начните с пустых выходных каталогов или с новой копии проекта. При смене данных используйте новый кэш.

Сравниваются функции потерь MSE и CCC. Веса обеих моделей записываются в `results/`. На CPU программа отключает AMP. Изменение размера пакета может повлиять на обучение и CCC.

```powershell
Push-Location .\pytorch\VEmotionNet
& $py .\main.py --config=config.yml --host=server --data $data --out ../../results
Pop-Location
```

## Проверка после обучения

Сохраните в одну папку две таблицы OMG — [обучение](https://raw.githubusercontent.com/knowledgetechnologyuhh/OMGEmotionChallenge/master/omg_TrainVideos.csv) как `omgTrain.csv` и [валидацию](https://raw.githubusercontent.com/knowledgetechnologyuhh/OMGEmotionChallenge/master/omg_ValidationVideos.csv) как `omgValid.csv`. Замените путь в `$labels` на путь к этой папке. Выполните команды после возврата из каталога сети.

```powershell
$labels = 'D:\OMG-labels'
& $py .\check_labels.py $labels --save results/source_check.csv
& $py .\verify.py --save
& $py .\verify.py
```

Скрипт `check_labels.py` сверяет разметку и записывает идентификаторы источников в `results/source_check.csv`. Эти сведения используются для анализа групп после обучения. Команда `verify.py --save` создаёт `results/metrics_OMG.csv`. Для повторной проверки готовых таблиц достаточно последней команды.

## Повторная оценка без обучения

Параметр `--eval` загружает веса предыдущего локального запуска. Потребуются исходные данные и сохранённые результаты. Для новых прогнозов используйте пустой каталог `replay/`.

```powershell
Push-Location .\pytorch\VEmotionNet
& $py .\main.py --config=config.yml --host=server --data $data --eval ../../results --out ../../replay
Pop-Location
& $py .\verify.py --repeat replay
```

Для сверки кэша с исходными данными выполните следующую команду.

```powershell
& $py .\check_cache.py $data pytorch/VEmotionNet/cache
```

## Как читать результаты

В results/metrics.csv, *_predictions.csv и *_history.csv буквы V и A следуют полям учебного парсера. По исходной разметке OMG **V означает arousal (активация), A означает valence (валентность)**. Отчёт и results/metrics_OMG.csv используют официальные значения. Переставлять выходы модели перед передачей в Accuracy не нужно. На вход сети подаются только пиксели. Файлы для проверки названий полей и источников в обучении не используются.

- frame_predictions.csv и clip_predictions.csv содержат цели и прогнозы. Обозначение Mean соответствует среднему по обучающим кадрам.
- metrics_OMG.csv дополнительно делит клипы валидации на shared_link и unseen_link по наличию исходной ссылки в обучении. Это срезы одной валидации. Нет гарантии, что на разных ссылках показаны разные люди.
- run.json содержит хэши списков и число папок. common_sources относится к именам папок, а не к исходным URL. Анонимные идентификаторы ссылок находятся в source_check.csv.
- MSE.pt и CCC.pt содержат state_dict. Переобучение на другом оборудовании может немного изменить результат. Для проверки используйте сохранённые веса и исходные версии библиотек.
