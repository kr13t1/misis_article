# Материалы эксперимента

- blocks.csv.gz и chest_blocks.csv.gz — результаты авторского эксперимента с искусственными пропусками в открытых записях PhysioNet и UCI (по пять оценок на пропуск).
- stress_paths.csv.gz — сформированный в работе набор результатов модельного эксперимента: 2400 независимо сгенерированных траекторий, 9600 комбинаций окна и шума. initial, final — параметры Хёрста, sigma — шум, window — длина окна, rep — номер траектории, correct — правильность определения параметра; остальные столбцы — оценки ошибок.
- recheck_summary.csv, stress.csv, wisdm_recheck.csv — агрегированные результаты проверок.
- reference_manifest.csv, coverage.csv, chest_coverage.csv — манифест исходных файлов и масок.

Источники измерений: [PhysioNet Gait in Parkinson's Disease](https://physionet.org/content/gaitpdb/1.0.0/), [WISDM](https://archive.ics.uci.edu/dataset/507), [UCI Chest-Mounted Accelerometer](https://archive.ics.uci.edu/dataset/287); использованная копия последнего: [Kaggle](https://www.kaggle.com/datasets/imsparsh/single-chestmounted-accelerometer), SHA-256 в chest_sha256.txt.

## Повторный расчёт
Python 3 с numpy, scipy и pandas. Из этой папки:

    python recheck.py
    python audit.py

Первый скрипт пересчитывает статистику по сохранённым ошибкам, второй заново генерирует модельные траектории и проводит модельный опыт. Для повторного расчёта по исходным записям силы: python fetch.py, затем python evaluate.py. Для нагрудного акселерометра: скачать архив выше, сверить SHA-256, выполнить python chest.py chest287.zip. Сырые записи участников не дублируются. Предобработанные WISDM-ряды хранятся отдельно; опубликован итоговый пересчёт wisdm_recheck.csv.
