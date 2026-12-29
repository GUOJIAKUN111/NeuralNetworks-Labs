# Лабораторная работа № 6. Регрессия по спектрограммам речи со статистическим пулингом

**Го ЦЗЯКУНЬ** · группа **8ВМ53**

[Отчёт в PDF](../../reports/8ВМ53_Го_ЦЗЯКУНЬ_ЛР_6.pdf) · [Все работы](../../README.md)

Исходные данные и результаты запусков в репозиторий не включены. Команды ниже создают выходные файлы локально.

Регрессия активации и валентности на OMG-Emotion Challenge. Основа — [AEmotionNet ТПУ](https://github.com/IlyaKalinovskiy/NeuralNetworks/tree/ef37d375af422dd9c4caf354e5562ceb25562ccf/pytorch/AEmotionNet). Лицензия MIT сохранена.

## Структура

- pytorch/AEmotionNet/models/stp_net.py содержит четыре Conv1d по времени, нормализацию каналов в каждой позиции, маскирование и StatisticsPooling. Главный вариант mean_var конкатенирует среднее и дисперсию с делителем L. В контроле mean второй блок из 128 чисел обнуляется. Контроль mean_std использует корень из дисперсии с добавкой 1e-8. Все варианты используют равные веса временных позиций.
- common/audio_processor.py сохраняет параметры мел-спектрограммы учебного проекта. Для локальной совместимости применены SciPy и NumPy, полифазная передискретизация, предыскажение 0,97, центрированное окно Ханна, 80 фильтров Slaney с нормировкой по площади, логарифм амплитуды и шкала от −4 до 4. Побитовое совпадение со старой версией librosa не предполагается.
- В AVDBParser путь к WAV берётся из первого элемента текущей группы, что исключает сдвиг на следующую запись. Для OMG отключено чтение координат лица. Параметр max_num_samples=1 ограничивает число строк кадров на клип и не укорачивает аудио.
- В prepare.py порядок целей совпадает с исходным кодом и соответствует [arousal, valence] по таблицам OMG. Текстовые названия Valence и Arousal в выводе неизменённого Accuracy3D следуют старым именам и идут в обратном смысловом порядке. Во всех CSV и predict.py использованы названия OMG. Значения проверены по 2 180 парам идентификаторов.
- В main.py используются пакеты с близкой длительностью и масками вместо очередей изображений. Длины пакетов кратны 32 после дополнения по времени. Валидация не меняет веса. При повторной оценке статистика нормировки берётся из norm.npz.
- Функция потерь объединяет MSE и 0,08 × (1 − средний CCC). Три варианта пулинга обучены для трёх одинаковых начальных чисел. Сравниваются веса 30-й эпохи, без отбора по валидации.

## Подготовка

Откройте PowerShell в `code/Lab6`. Используйте Python 3.10 x64. Замените путь в `$data` на свой.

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

В `$data\OMGEmotionChallenge` нужны две папки. В `omg_TrainVideos` должны находиться `wave/` и `train_data_with_landmarks.txt`, в `omg_ValidVideos` — `wave/` и `valid_data_with_landmarks.txt`. Начните с пустых выходных каталогов или с новой копии проекта. При смене данных используйте новый кэш.

Программа обучает три варианта пулинга с тремя начальными значениями генератора. Девять файлов весов создаются в `results/`. Режим `--one` подходит для пробного запуска в отдельном каталоге, но его недостаточно для полной проверки.

```powershell
Push-Location .\pytorch\AEmotionNet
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

Скрипт `check_labels.py` сверяет разметку и записывает идентификаторы источников в `results/source_check.csv`. Эти сведения используются для анализа групп после обучения. Команда `verify.py --save` создаёт `results/summary.csv` и `results/subgroups.csv`. Для повторной проверки готовых таблиц достаточно последней команды.

## Повторная оценка без обучения

Параметр `--eval` загружает веса предыдущего локального запуска. Потребуются исходные данные и сохранённые результаты. Для новых прогнозов используйте пустой каталог `replay/`.

```powershell
Push-Location .\pytorch\AEmotionNet
& $py .\main.py --config=config.yml --host=server --data $data --eval ../../results --out ../../replay
Pop-Location
& $py .\verify.py --replay replay
```

Для сверки с исходными WAV и проверки дополнения последовательностей нулями используйте кэш полного запуска. Вторая команда записывает `results/padding.csv`.

```powershell
& $py .\verify.py --data $data --cache pytorch/AEmotionNet/cache
& $py .\test_lab.py --cache pytorch/AEmotionNet/cache --save
```

## Прогноз без разметки

После обучения укажите путь к монофоническому WAV в формате PCM16. По умолчанию используется одна модель `mean_var_1234.pt`. В отчёте метрики усредняются по трём запускам.

```powershell
Push-Location .\pytorch\AEmotionNet
& $py .\predict.py 'D:\Audio\example.wav' --weights ../../results
Pop-Location
```

## Файлы после запуска

При обучении в `results/` создаются таблицы `train.csv` и `valid.csv` с длинами и хэшами, `norm.npz`, девять файлов весов, `history.csv`, `predictions.csv`, `metrics.csv` и `run.json`. В summary.csv каждое значение усреднено по запускам после расчёта отдельных метрик. SD относится к среднему из двух CCC в каждом запуске. constant — прогноз средних координат обучения. short и long разделены границей 5 с, unseen и shared — по исходной ссылке ролика. Отдельные ссылки не гарантируют разных говорящих.

## Парный бутстрэп для среднего CCC

Для оценки интервалов после полного запуска выполните команду из каталога работы.

```powershell
& $py .\bootstrap.py
```

Скрипт читает файл results/predictions.csv и записывает paired_CCC.csv. Генератор с начальным значением 2026 формирует 2 000 выборок по 226 клипов с возвращением. Для каждой модели и каждого из трёх запусков вычисляются два CCC. Разности сравниваются после усреднения по координатам и запускам. Интервал образован процентилями 2,5 и 97,5. Обученные веса фиксированы. Возможная зависимость реплик одного видео не учитывается.
