# Лабораторная работа № 5. Регрессия по последовательности кадров с помощью 3D-CNN

**Го ЦЗЯКУНЬ** · группа **8ВМ53**

[Отчёт в PDF](../../reports/8ВМ53_Го_ЦЗЯКУНЬ_ЛР_5.pdf) · [Все работы](../../README.md)

Исходные данные и результаты запусков в репозиторий не включены. Команды ниже создают выходные файлы локально.

Основа — https://github.com/IlyaKalinovskiy/NeuralNetworks/tree/ef37d375af422dd9c4caf354e5562ceb25562ccf/pytorch . Лицензия MIT сохранена. Включены используемые модули курса. Цели — две координаты OMG по последовательности из восьми кадров.

## Содержимое

- pytorch/VEmotionNet/models/pretrained_net.py реализует CNNNet с четырьмя Conv3d, BatchNorm3d и двумя линейными выходами.
- pytorch/common/group_random_sampler.py формирует упорядоченные окна без перехода с конца на начало. Для L доступных кадров шаг d = min(s, (L-1)//7). В обучении случайное начало, в валидации пять фиксированных относительных позиций с округлением к ближайшему чётному в случае половин. При совпадении начал сохраняются все пять весов.
- common/image_processor.py и VEmotionNet/prepare.py читают кадры с помощью OpenCV и формируют кэш 72 × 72. Случайные обрезка и отражение общие для всей последовательности. Вызов batches возвращает [N,1,8,64,64]. При валидации из центра каждого кадра вырезается область 64 × 64. По времени используются пять окон.
- AVDBParser сохранён с опцией пропуска неиспользуемых координат точек для OMG и поддержкой разделителей путей. Для локальной работы вместо старой очереди и NetTrainer используется цикл PyTorch с тензорным кэшем. Исходная функция Accuracy3D.by_clips проверяет доли попаданий.

## Файлы после запуска

- `results/` — серия 12 эпох. extended — серия 36 эпох с собственной инициализацией и косинусным расписанием. По 4 шага и 3 начальных числа, итоговые веса последней эпохи. Команда `dense.py` записывает в `dense/` результаты дополнительной проверки всех допустимых стартов для extended. У каждого клипа одинаковый вес.
- summary.csv содержит средние по трём запускам и выборочные стандартные отклонения. audit.csv содержит метрики каждого запуска, в том числе по группам. all — все 226 реплик, long — 189 реплик длиной от 57 кадров. shared_source и new_source — 125 и 101 реплика по совпадению исходной ссылки с обучением. Группы не эквивалентны разбиению по лицам.
- В train_clips.csv и valid_clips.csv V и A следуют именам парсера. Первое значение V — активация OMG, второе A — валентность OMG. Таков же порядок в логах Accuracy3D и в сырых массивах. В predictions.csv, metrics.csv, summary.csv и отчёте названия приведены по официальным полям OMG.
- Имя s8_r1234 означает шаг 8 и seed 1234. В *_train.npz находятся абсолютные индексы кэша до перемешивания клипов, оси [эпоха, клип, кадр]. В *_valid.npz индексы имеют оси [клип, окно, кадр], массив raw — [клип, окно, выход]. Файлы *_numbers.npy переводят позиции кэша в номера изображений. В dense строки идут по клипам, затем по возрастанию начала.

## Подготовка

Откройте PowerShell в `code/Lab5`. Используйте Python 3.10 x64. Замените путь в `$data` на свой.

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

Для полного сравнения нужны обе серии, по 12 и 36 эпох. Флаг `--sweep` запускает четыре шага по три раза в каждой серии. Без него используется только один шаг из конфигурации.

```powershell
Push-Location .\pytorch\VEmotionNet
& $py .\main.py --config=config.yml --host=server --data $data --out ../../results --sweep
& $py .\main.py --config=config36.yml --host=server --data $data --out ../../extended --sweep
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

Скрипт `check_labels.py` сверяет разметку и записывает идентификаторы источников в `results/source_check.csv`. Эти сведения используются для анализа групп после обучения. Команда `verify.py --save` создаёт `audit.csv` и `summary.csv` в корне `Lab5`. Для повторной проверки готовых таблиц достаточно последней команды.

## Дополнительная проверка всех временных окон

После серии из 36 эпох можно оценить все допустимые начала последовательностей и сопоставить результат с оценкой по пяти окнам.

```powershell
Push-Location .\pytorch\VEmotionNet
& $py .\dense.py --config=config36.yml --data $data --weights ../../extended --out ../../dense
Pop-Location
& $py .\verify_dense.py
```

## Повторная оценка без обучения

Параметр `--eval` загружает веса предыдущего локального запуска. Потребуются исходные данные и сохранённые результаты. Для новых прогнозов используйте пустой каталог `replay/`.

```powershell
Push-Location .\pytorch\VEmotionNet
& $py .\main.py --config=config.yml --host=server --data $data --eval ../../results --out ../../replay/results --sweep
& $py .\main.py --config=config36.yml --host=server --data $data --eval ../../extended --out ../../replay/extended --sweep
Pop-Location
& $py .\verify.py --replay replay
```

Для сверки кэша с исходными данными выполните следующую команду.

```powershell
& $py .\check_cache.py $data pytorch/VEmotionNet/cache
```

## Парный бутстрэп для среднего CCC

Для оценки интервалов после полного запуска выполните команду из каталога работы.

```powershell
& $py .\bootstrap.py
```

Скрипт читает файл extended/predictions.csv и записывает paired_CCC.csv. Генератор с начальным значением 2026 формирует 2 000 выборок по 226 клипов с возвращением. Для каждой модели и каждого из трёх запусков вычисляются два CCC. Разности сравниваются после усреднения по координатам и запускам. Интервал образован процентилями 2,5 и 97,5. Обученные веса фиксированы. Возможная зависимость реплик одного видео не учитывается.
