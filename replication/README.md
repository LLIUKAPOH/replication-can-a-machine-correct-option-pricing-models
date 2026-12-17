# Репликация исследования

В [разделе 5](surface/README.md) модели оцениваются заново в каждый торговый день. В [разделе 6](panel/README.md) одна модель обучается на всей ранней части панели. Для обеих задач используем единые функции подготовки данных и оценки ошибки.

| Файл | За что отвечает |
|---|---|
| [data.py](data.py) | Проверки календаря, выборки, входных переменных и разбиения по срокам |
| [baselines.py](baselines.py) · [heston.py](heston.py) | BS, AHBS, Carr–Wu и Heston |
| [network.py](network.py) | Инициализация, стандартизация, прямой проход, обратное распространение и SCG |
| [metrics.py](metrics.py) | Ошибки IV и цен, попадание в спред, выпуклость и монотонность |
| [report.py](report.py) · [reference.py](reference.py) | Сводные оценки и сопоставление с таблицами статьи |
| [inference.py](inference.py) · [joint.py](joint.py) | Добавленные командой тесты разности MSE, бутстрэп и общая поправка Холма |
| [storage.py](storage.py) | Хеши входов и кода, контрольные точки и возобновление |
| [preflight.py](preflight.py) · [pricing_checks.py](pricing_checks.py) | Контроль производных, ценообразования и независимости обучающей выборки |

Для вариантов параметров откройте справку `python -m replication surface --help` или `python -m replication panel --help`. Основные команды `python reproduce.py surface` и `python reproduce.py panel` выставляют параметры полного эксперимента. Прямой вызов модуля без списка моделей и глубин запускает сокращённый набор.

В папках расчётов `settings.json` хранит параметры, `daily_sse.csv` — дневные суммы ошибок, `metrics.csv` — метрики по группам, `sensitivity.csv` — проверку влияния отдельных сессий и бутстрэп. В `hypotheses.csv` основной строке соответствует `primary=True`. Итоговую поправку по обеим панельным моделям берите из [совместной таблицы](../results/inference/hypotheses_joint.csv).

[К результатам](../results/README.md) · [Методика и отклонения от статьи](../docs/METHODS.md)
