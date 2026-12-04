# MarketScreener · Развороты RD

Воспроизводимое учебное решение для обнаружения `TURN_UP`, `TURN_DOWN` и `NO_TURN`. LightGBM обучается на CPU, использует одно и то же 64-минутное окно для обучения и инференса и сохраняет нативный комплект из моделей события и состояния. Вероятности калибруются на отдельном временном отрезке.

| Метод на тесте 24–27 октября 2026 | Macro F1 | Balanced accuracy |
| --- | ---: | ---: |
| Всегда `NO_TURN` | 0,3184 | 0,3333 |
| Правило по RD | 0,4267 | 0,5107 |
| **LightGBM** | **0,6135** | **0,6717** |

Отложенная выборка — 1 312 107 окон. Точность направленных классов 38–39%; [поклассовые результаты и ограничения](reports/evaluation.md).

## Как воспроизвести

Нужны Python 3.12, комплект `marketscreener-2026-10-v1` с папками `raw/` и `manifests/` и CPU. На macOS, если LightGBM не загружается из-за OpenMP, установите `libomp` через Homebrew. Исторические CSV можно оставить в Downloads.

```bash
python3.12 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python -m src.data --dataset "$HOME/Downloads/marketscreener-2026-10-v1"
.venv/bin/python -m src.train
.venv/bin/python -m src.evaluate
.venv/bin/python -m unittest discover -s tests -v
```

`src.data` проверяет инвентарь и хеши, генерирует метки и матрицы в `artifacts/cache/`. `src.train` создаёт `artifacts/model/` с нативными файлами `event.txt`, `state.txt` и манифестами. `src.evaluate` пишет JSON метрик и итоговые показатели в манифест. Источник, версии, калибровка и SHA-256 моделей фиксируются в артефакте. `src.plot` строит график из агрегированных метрик.

## Локальный инференс и API

```bash
.venv/bin/python -m src.infer --fixture fixtures/online-ready.json \
  --now 2026-06-02T01:03:30Z --state-db :memory:
```

Для живого DS-запроса заполните `MS_DS_USER` и `MS_DS_PASSWORD` в локальном файле `.env` по шаблону `.env.example` и запустите `.venv/bin/python -m src.infer --online`. Стандартный файл SQLite используется для защиты от повторной обработки. Payload выводится в локальный JSON через dry-run shim. Git исключает `.env`, исторические данные, обученные модели, кэш и сырые логи.

- [Аудит данных и временное разбиение](reports/data-audit.md)
- [Карточка модели](reports/model-card.md)
- [Проверка API и адаптера](reports/online-inference.md)
- [Схема признаков и манифесты](manifests/)
