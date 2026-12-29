# Нейронные сети · Лабораторные работы № 1–6

**Го ЦЗЯКУНЬ** · группа **8ВМ53**

| № | Тема | Отчёт | Программа | Инструкция |
|---|---|---|---|---|
| 1 | Визуализация многомерных данных с помощью PCA и t-SNE | [PDF](reports/8ВМ53_Го_ЦЗЯКУНЬ_ЛР_1.pdf) | [`dataviz.py`](code/Lab1/data_visualization/dataviz.py) | [Запуск](code/Lab1/README.md) |
| 2 | Классификация эмоций по ключевым точкам лица | [PDF](reports/8ВМ53_Го_ЦЗЯКУНЬ_ЛР_2.pdf) | [`main.py`](code/Lab2/video_feature_classification/main.py) | [Запуск](code/Lab2/README.md) |
| 3 | Классификация эмоций по речи с помощью openSMILE | [PDF](reports/8ВМ53_Го_ЦЗЯКУНЬ_ЛР_3.pdf) | [`main.py`](code/Lab3/audio_feature_classification/main.py) | [Запуск](code/Lab3/README.md) |
| 4 | Регрессия валентности и активации по одному кадру лица | [PDF](reports/8ВМ53_Го_ЦЗЯКУНЬ_ЛР_4.pdf) | [`main.py`](code/Lab4/pytorch/VEmotionNet/main.py) | [Запуск](code/Lab4/README.md) |
| 5 | Регрессия по последовательности кадров с помощью 3D-CNN | [PDF](reports/8ВМ53_Го_ЦЗЯКУНЬ_ЛР_5.pdf) | [`main.py`](code/Lab5/pytorch/VEmotionNet/main.py) | [Запуск](code/Lab5/README.md) |
| 6 | Регрессия по спектрограммам речи со статистическим пулингом | [PDF](reports/8ВМ53_Го_ЦЗЯКУНЬ_ЛР_6.pdf) | [`main.py`](code/Lab6/pytorch/AEmotionNet/main.py) | [Запуск](code/Lab6/README.md) |

## Структура репозитория

- [reports](reports/) — шесть отчётов в формате PDF.
- [code](code/) — исходный код, настройки и инструкции по запуску для каждой работы.

## Запуск

Для каждой работы откройте каталог `code/LabN`, где `N` — номер работы. Установите зависимости из `requirements.txt` в отдельном виртуальном окружении и следуйте инструкции в `README.md` этой работы.

Таблицы, графики и выводы приведены в отчётах. Для проверки результатов по сохранённым прогнозам сначала выполните соответствующий эксперимент. Архивы прогнозов и весов в эту версию не входят.

## Исходный проект

За основу взят [учебный проект NeuralNetworks](https://github.com/IlyaKalinovskiy/NeuralNetworks/tree/ef37d375af422dd9c4caf354e5562ceb25562ccf). Лицензия исходного проекта сохранена в каждом каталоге с кодом. Исходные записи RAVDESS и OMG-Emotion в репозиторий не включены.
