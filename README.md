# LLM_HW4 — DPO и GRPO

Камышанский Андрей, M05-603a

Точность на dev: base — 0.23, DPO — 0.50, GRPO — 0.52.

- [Ноутбук](LLM_hw4.ipynb)
- [Отчёт](report.md)
- [Таблица экспериментов](experiments.csv)
- [Кривая награды GRPO](reward_curve.png)
- [DPO-адаптер](https://huggingface.co/kamyshanskii/qwen3.5-0.8b-hw4-dpo)
- [GRPO-адаптер](https://huggingface.co/kamyshanskii/qwen3.5-0.8b-hw4-grpo)

## Окружение и данные

Все команды выполняются из корня репозитория. Для обучения и инференса используется CUDA GPU (проверено на Colab T4, 16 ГБ).

```bash
python -m pip install -r requirements.txt
python download_data.py
python py_modules/validate.py
```

PyTorch используется из окружения Colab (в исходном прогоне — 2.14.1+cu130, Python 3.13.18). Версии остальных основных зависимостей закреплены в `requirements.txt`; фактические версии сохранены в `results/logs/*/environment.json`.

`download_data.py` загружает [HW4_data.zip](https://disk.360.yandex.ru/d/n3acP-rbP8QdXQ) и проверяет SHA-256 исходных файлов. При наличии локального архива можно выполнить `python download_data.py --archive /path/to/HW4_data.zip`. Если датасеты уже получены из материалов курса (`homeworks/hw04_dpo_grpo/data`), достаточно разместить их в `data/`; повторная загрузка не потребуется.

Веса базовой модели автоматически загружаются с Hugging Face на зафиксированной ревизии. 

## Инференс опубликованных моделей

```bash
python predict.py --adapter none --input data/test_inputs.jsonl --output runs/predict/test_answers_base.jsonl
python predict.py --adapter kamyshanskii/qwen3.5-0.8b-hw4-dpo --input data/test_inputs.jsonl --output runs/predict/test_answers_dpo.jsonl
python predict.py --adapter kamyshanskii/qwen3.5-0.8b-hw4-grpo --input data/test_inputs.jsonl --output runs/predict/test_answers_grpo.jsonl
```

Для быстрой проверки можно добавить `--limit 4`, указав другой путь вывода. Поддерживается локальный путь к адаптеру. Параметры генерации одинаковы: жадная генерация, 256 новых токенов, batch size 16, thinking отключён.

## Повторное обучение

### Baseline и DPO

```bash
python py_modules/prepare.py --run runs/retrain --n 500
python py_modules/evaluate.py --run runs/retrain --mode base
python py_modules/collect_dpo_pairs.py --run runs/retrain
python py_modules/train_dpo.py --run runs/retrain --beta 0.1
python py_modules/train_dpo.py --run runs/retrain --beta 0.3
```

Абляция использует исходные пары, повторная генерация не требуется.

### GRPO

```bash
python py_modules/train_grpo.py --run runs/retrain
```

500 задач, 4 решения на задачу, 8 генераций на шаг. Награда: корректность ответа + 0.1 за строгий формат.

## Оценка и анализ

```bash
python py_modules/evaluate.py --run runs/retrain --mode dev
python py_modules/evaluate.py --run runs/retrain --mode test
python py_modules/analyze.py --run runs/retrain
```

DPO-адаптер выбирается по dev. Все результаты нового прогона сохраняются в `runs/retrain/`. Результаты первоначального обучения приведены в корне и `results/`.


### Проверка метрик и воспроизводимости

Тест Макнемара на сохранённых dev-предсказаниях:

```bash
python score.py --pred results/dev_answers_dpo.jsonl --ref data/dev.jsonl --base results/dev_answers_base.jsonl
python score.py --pred results/dev_answers_grpo.jsonl --ref data/dev.jsonl --base results/dev_answers_base.jsonl
python score.py --pred results/dev_answers_grpo.jsonl --ref data/dev.jsonl --base results/dev_answers_dpo.jsonl
```

Повторный инференс на 128 test ID с локальными копиями опубликованных адаптеров:

```bash
hf download kamyshanskii/qwen3.5-0.8b-hw4-dpo adapter_config.json adapter_model.safetensors --local-dir weights/dpo/adapter
hf download kamyshanskii/qwen3.5-0.8b-hw4-grpo adapter_config.json adapter_model.safetensors --local-dir weights/grpo/adapter
python py_modules/repro_check.py --out runs/repro_final --n 128
```

Результаты последней выполненной проверки сохранены в `results/repro_final/`. В строгой метрике не засчитываются совпадающие null: DPO — 77.34%, GRPO — 89.84%. При учёте null — 99.22% и 95.31%. Порог 90% по строгой метрике не достигнут.

## Ноутбук

В `LLM_hw4.ipynb` по умолчанию выключены все флаги нового обучения и инференса. Сохранённые метрики и графики доступны без повторного использования GPU. При отсутствии файлов ноутбук восстанавливает их из независимых архивов кода, данных и адаптеров. Для повторного запуска используются соответствующие флаги в разделе 1.
