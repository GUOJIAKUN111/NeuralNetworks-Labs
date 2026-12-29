# Лабораторная работа 4. VEmotionNet

**Го ЦЗЯКУНЬ** · группа **8ВМ53**

В этой версии опубликованы исходный код и отчёт. Для проверки по сохранённым результатам сначала выполните эксперимент. Описание выходных файлов ниже относится к полному запуску.

Основа — https://github.com/IlyaKalinovskiy/NeuralNetworks/tree/ef37d375af422dd9c4caf354e5562ceb25562ccf/pytorch
Сохранена лицензия MIT. В архив включены зависимости программы из учебного проекта.
Цель — регрессия двух координат по одной фотографии. Изображения OMG и кэш в архив не входят.

## Что изменено

- common/image_processor.py реализует чтение, масштабирование, обрезку, отражение и нормализацию. prepare.py сохраняет uint8 до случайных преобразований.
- common/datasets_parsers/av_parser.py сохраняет имена полей и порядок целей. Для OMG добавлена возможность пропустить точки лица и обработать разделители пути на Linux.
- VEmotionNet/models/pretrained_net.py реализует CNNNet для одного кадра. Готовые веса для старта не требуются.
- common/losses.py реализует TotalLoss, включая формулы (3) и (5) из https://arxiv.org/pdf/1704.08619 .
- VEmotionNet/main.py и config.yml адаптированы для локального запуска. Вместо старых очередей и NetTrainer используются кэш, случайная перестановка и цикл PyTorch. Исходный Accuracy.by_frames и by_clips сохранены и сверяются с расчётом попаданий.
- Запуски MSE и CCC имеют одинаковые параметры. Сравниваются веса после 6-й эпохи, без отбора по валидации.

## Запуск из корня распакованного архива

Проверено с Python 3.10.20 и PyTorch 2.12.0+cu126 на RTX 3060 Laptop 6 ГБ. Для CPU программа отключает AMP. Для меньшей видеопамяти можно уменьшить batch или использовать CPU, но изменение batch влияет на обучение и CCC.

    python -m pip install -r requirements.txt
    python test_lab.py
    python verify.py
    cd pytorch/VEmotionNet
    python main.py --config=config.yml --host=server

Стандартный путь задаётся в config.yml. Аргумент --data указывает родительский каталог OMGEmotionChallenge. Для повторного запуска задайте новый пустой --out. После смены изображений используйте новый --cache. Для проверки сохранённых весов без обучения выполните из pytorch/VEmotionNet следующие команды.

    python main.py --config=config.yml --host=server --eval ../../results --out ../../replay
    cd ../..
    python verify.py --repeat replay
    python check_cache.py D:/NeuralNetworksData/NeuralNetworksData/data.part1 pytorch/VEmotionNet/cache

## Как читать результаты

В results/metrics.csv, *_predictions.csv и *_history.csv буквы V и A следуют полям учебного парсера. По исходной разметке OMG **V означает arousal (активация), A означает valence (валентность)**. Отчёт и results/metrics_OMG.csv используют официальные значения. Переставлять выходы модели перед передачей в Accuracy не нужно. На вход сети подаются только пиксели. Файлы для проверки названий полей и источников в обучении не используются.

- frame_predictions.csv и clip_predictions.csv содержат цели и прогнозы. Обозначение Mean соответствует среднему по обучающим кадрам.
- metrics_OMG.csv дополнительно делит клипы валидации на shared_link и unseen_link по наличию исходной ссылки в обучении. Это срезы одной валидации. Нет гарантии, что на разных ссылках показаны разные люди.
- run.json содержит хэши списков и число папок. common_sources относится к именам папок, а не к исходным URL. Анонимные идентификаторы ссылок находятся в source_check.csv.
- MSE.pt и CCC.pt содержат state_dict. Переобучение на другом оборудовании может немного изменить результат. Для проверки используйте сохранённые веса и исходные версии библиотек.
- Для повторной сверки с первоисточником сохраните https://raw.githubusercontent.com/knowledgetechnologyuhh/OMGEmotionChallenge/master/omg_TrainVideos.csv как omgTrain.csv и https://raw.githubusercontent.com/knowledgetechnologyuhh/OMGEmotionChallenge/master/omg_ValidationVideos.csv как omgValid.csv в одну папку. Из корня архива выполните python check_labels.py ПУТЬ_К_ПАПКЕ.

