# MarketScreener · Развороты RD

Воспроизводимое учебное решение для `TURN_UP`, `TURN_DOWN` и `NO_TURN`. Прежняя версия `rd-lightgbm-v2` использует 127 признаков из тех же 64 минутных строк и работает на CPU. На 23 октября её macro F1 составил **0,6292** против **0,6030** у v1. Пороги для этого сравнения выбирались 22 октября. На повторном тесте 24–27 октября macro F1 вырос с **0,6135 до 0,6392**, доля ложных разворотов среди `NO_TURN` снизилась с **8,22% до 7,24%**.

[Сравнение версий и повторный аудит](reports/reaudit-v2.md) · [Карточка v2](reports/model-card-v2.md) · [Проверка API и адаптера](reports/online-inference.md)

## Версии для защиты на 1, 5 и 15 минутах

По уточнению организатора теперь есть отдельная модель **направления цены** и отдельная модель **разворота RD** для каждого из трёх таймфреймов. [Сценарий защиты и команды](reports/defense-guide.md) · [Сравнение с базовыми правилами](reports/multitimeframe.md).

```bash
.venv/bin/python -m src.multitimeframe.data --dataset "$HOME/Downloads/marketscreener-2026-10-v1"
for minutes in 1 5 15; do
  .venv/bin/python -m src.multitimeframe.train --minutes "$minutes"
done
.venv/bin/python -m src.multitimeframe.evaluate
.venv/bin/python -m src.multitimeframe.predict --demo
```

Для включения прежней модели разворота в сравнение 1m поместите её комплект в `artifacts/model-v2/`. Готовые новые модели хранятся в `artifacts/timeframes/models/`.

## Как воспроизвести v2

Нужны Python 3.12, комплект `marketscreener-2026-10-v1` с папками `raw/` и `manifests/` и CPU. На macOS, если LightGBM сообщает об отсутствии OpenMP, установите `libomp` через Homebrew. Исходную выгрузку можно оставить в Downloads.

```bash
python3.12 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python -m src.data --dataset "$HOME/Downloads/marketscreener-2026-10-v1" \
  --config configs/october-v2.json --out artifacts/cache-v2
.venv/bin/python -m src.train --config configs/october-v2.json \
  --cache artifacts/cache-v2 --bundle artifacts/model-v2
.venv/bin/python -m src.evaluate --config configs/october-v2.json \
  --cache artifacts/cache-v2 --bundle artifacts/model-v2 --out artifacts/evaluation-v2.json
.venv/bin/python -m unittest discover -s tests -v
```

`src.data` сверяет 5 698 хешей CSV и строит метки и матрицы. `src.train` сохраняет нативные модели `event.txt`, `state.txt` и манифесты. `src.evaluate` проверяет конфигурацию по манифесту и рассчитывает итоговые метрики. `src.replay` проверяет логику адаптера на исторической последовательности. При наличии обоих комплектов `src.compare_development` сравнивает версии на одинаковых окнах валидации.

## Локальный инференс и API

```bash
.venv/bin/python -m src.infer --config configs/october-v2.json --bundle artifacts/model-v2 \
  --fixture fixtures/online-ready.json --now 2026-06-02T01:03:30Z --state-db :memory:
```

Для одного живого запроса укажите `--online --state-db artifacts/shadow-v2.sqlite3` вместо аргументов `--fixture`, `--now` и `--state-db :memory:`. Учётные данные `MS_DS_USER` и `MS_DS_PASSWORD` загружаются из локального `.env`. Адаптер возвращает payload в локальный JSON после проверки состояния и события. SQLite защищает от повторной обработки. Git исключает `.env`, исторические CSV, обученные файлы, кэш и сырые логи.

- [Манифесты v2](manifests/v2/)
- [Первый аудит данных](reports/data-audit.md)
- [Результаты v1](reports/evaluation.md)

Команды с прежней `configs/october.json` и `artifacts/model` воспроизводят v1. Загрузчик поддерживает обе схемы признаков.
