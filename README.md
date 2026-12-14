# MarketScreener — учебный проект

Два самостоятельных прогноза на свечах 1, 5 и 15 минут. Первая модель распознаёт разворот RD на последней закрытой свече. Вторая оценивает направление цены через три свечи. Подготовлены шесть обученных моделей, исторический прогон и презентация с демонстрацией.

## Комплект для сдачи

- [Скачать HTML-презентацию](https://github.com/alexmart1997/marketscreener-rd-turn/releases/download/defense-2026-12-14/MarketScreener-defense.html) и открыть её в браузере. Слайды и интерактивный пример работают офлайн. Стрелки листают слайды, `N` открывает заметки докладчика. Файл также лежит в [репозитории](presentation/MarketScreener-defense.html).
- [Выпуск с обученными моделями и контрольными суммами](https://github.com/alexmart1997/marketscreener-rd-turn/releases/tag/defense-2026-12-13).
- [Отчёт](reports/multitimeframe.md) · [метрики JSON](reports/multitimeframe.json) · [график](reports/multitimeframe.png) · [текст выступления до 10 минут](reports/defense-talk.md) · [сценарий демо](reports/defense-guide.md).
- [Эмуляция сделок и распределение сигналов](reports/trading.md).

На ретротесте 24–27 октября 2026 все шесть моделей лучше своих базовых правил. На 15 минутах пригодные окна покрывают 25–27 октября. В таблице приведён macro F1 модели и правила на одних и тех же окнах.

| Свечи | Разворот RD | Направление цены | Горизонт цены |
| --- | ---: | ---: | ---: |
| 1 мин | **0,640** / 0,427 | **0,544** / 0,349 | 3 мин |
| 5 мин | **0,597** / 0,458 | **0,471** / 0,351 | 15 мин |
| 15 мин | **0,584** / 0,461 | **0,424** / 0,362 | 45 мин |

## Демо из чистой копии репозитория

Понадобятся Python 3.12, CPU и [архив `marketscreener-models.zip`](https://github.com/alexmart1997/marketscreener-rd-turn/releases/download/defense-2026-12-13/marketscreener-models.zip). Если на macOS LightGBM сообщает об отсутствии OpenMP, установите `libomp` через Homebrew.

Скачайте архив моделей в `Downloads`. Из корня репозитория выполните:

```bash
python3.12 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python -m zipfile -e "$HOME/Downloads/marketscreener-models.zip" .
.venv/bin/python -m src.multitimeframe.predict --demo --timeframe all
.venv/bin/python -m unittest discover -s tests -v
```

Распаковка кладёт шесть моделей в `artifacts/timeframes/models/` и архивные комплекты в `artifacts/model/` и `artifacts/model-v2/`. Загрузчики проверяют контрольные суммы. Демо возвращает шесть прогнозов на синтетическом ряду без сети и исходного датасета.

## Исторический прогон и повторное обучение

Нужна выданная организатором выгрузка `marketscreener-2026-10-v1` с папками `raw/` и `manifests/`. Держите её локально. Учётные данные, исходные CSV, кэш и сырые логи исключены из Git и файлов выпуска.

```bash
.venv/bin/python -m src.multitimeframe.replay --dataset "$HOME/Downloads/marketscreener-2026-10-v1"
.venv/bin/python -m src.multitimeframe.data --dataset "$HOME/Downloads/marketscreener-2026-10-v1"
for minutes in 1 5 15; do
  .venv/bin/python -m src.multitimeframe.train --minutes "$minutes"
done
.venv/bin/python -m src.multitimeframe.evaluate
```

Историческое демо сохраняет прогнозы и отдельно фактические метки в `artifacts/timeframes/defense-replay.json`. Подготовка данных сверяет SHA‑256 файлов и разделяет выборки по времени. Тренировка использует прежний минутный `model-v2` как контроль при отборе модели разворота, если архив моделей распакован. Полные результаты сохраняются в `artifacts/timeframes/evaluation.json`.

## Статус живого API

13 декабря 2026 запрос актуальных окон вернул **HTTP 401**. Окна `READY` не получены, поэтому проверка на реальном потоке остаётся открытой. Для интеграции моделей 5m и 15m нужно 320 и 960 последовательных минутных записей соответственно либо готовые старшие свечи. Организатор сообщил, что проверит интеграцию в платформу отдельно.

[Проверка API и адаптера](reports/online-inference.md) · [аудит исторической выгрузки](reports/data-audit.md) · [прежняя модель v2](reports/model-card-v2.md) · [манифесты для защиты](manifests/timeframes/).
