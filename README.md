# Abstractive Text Summarization

Сравнительный анализ абстрактивной суммаризации русскоязычных новостей на основе дообученных моделей **ruT5** и **mT5**.

## Описание проекта

Ежедневно публикуются тысячи новостных материалов, из-за чего пользователям становится сложно быстро получать ключевую информацию. Одним из решений является автоматическая суммаризация — создание краткого содержания текста.

В данной работе исследуется задача **абстрактивной суммаризации**, при которой модель не копирует фрагменты текста, а формирует новую краткую версию, сохраняя основной смысл.

Цель проекта — сравнить эффективность Transformer-моделей **ruT5** и **mT5** для суммаризации русскоязычных новостей.

В ходе работы:

- выполнено дообучение моделей;
- проведено сравнение baseline и fine-tuned версий;
- измерено качество генерации;
- использованы метрики ROUGE;
- применён подход LLM-as-a-Judge;
- проведён анализ скорости обучения.

---

## Абстрактивная и экстрактивная суммаризация

### Экстрактивная суммаризация
Выбирает наиболее важные предложения из исходного текста.

### Абстрактивная суммаризация
Генерирует новый текст, пересказывая исходный материал собственными словами.

Данный проект посвящён именно **абстрактивному подходу**.

---

## Используемые модели

### ruT5

Русскоязычная версия T5:

```python
cointegrated/rut5-small
```

Модель специально адаптирована под русский язык.

---

### mT5

Мультиязычная версия T5:

```python
google/mt5-small
```

Поддерживает более 100 языков.

---

### LLM-судья

Для дополнительной оценки качества использовалась модель:

```python
Qwen/Qwen2.5-0.5B-Instruct
```

---

## Архитектура

Обе модели построены по схеме:

```text
Encoder → Decoder
```

### Encoder

Преобразует входной текст в скрытое представление.

### Decoder

Пошагово генерирует итоговую суммаризацию.

Для обработки контекста используется механизм внимания (Attention).

---

## Датасет

Источник:

```text
vanya-robot/russian_summarization
```

Датасет содержит:

158 661 пар:

- исходный новостной текст
- эталонная суммаризация

Используемое разбиение:

| Выборка | Размер |
|---|---:|
| Train | 18 850 |
| Validation | 1 000 |
| Test | 150 |

---

## Конфигурация проекта

```python
SEED = 42

MAX_ROWS = 20000

TEST_SIZE = 150
VAL_SIZE = 1000

MODEL_RUT5 = "cointegrated/rut5-small"
MODEL_MT5 = "google/mt5-small"

JUDGE_MODEL = "Qwen/Qwen2.5-0.5B-Instruct"

MAX_INPUT_LEN = 384
MAX_TARGET_LEN = 128

BATCH_SIZE = 5
LOG_STEPS = 1000
NUM_TRAIN_EPOCHS = 1
```

---

## Параметры обучения

```python
Seq2SeqTrainingArguments(
    output_dir="./mt5_results",

    eval_strategy="epoch",

    learning_rate=5.6e-5,

    per_device_train_batch_size=5,

    per_device_eval_batch_size=5,

    weight_decay=0.01,

    save_total_limit=1,

    num_train_epochs=1,

    predict_with_generate=True,

    logging_steps=1000,

    report_to="none"
)
```

### Основные параметры

| Параметр | Значение |
|---|---|
| Learning rate | 5.6e−5 |
| Batch size | 5 |
| Epochs | 1 |
| Weight decay | 0.01 |
| MAX_INPUT_LEN | 384 |
| MAX_TARGET_LEN | 128 |
| Logging steps | 1000 |
| Seed | 42 |

---

## Используемые технологии

- Python
- PyTorch
- Transformers
- Hugging Face
- Jupyter Notebook
- ROUGE
- Qwen
- CUDA

---

## Обучение модели

Загрузка модели:

```python
from transformers import AutoTokenizer
from transformers import AutoModelForSeq2SeqLM

tokenizer = AutoTokenizer.from_pretrained(
    "cointegrated/rut5-small"
)

model = AutoModelForSeq2SeqLM.from_pretrained(
    "cointegrated/rut5-small"
)
```

Запуск обучения:

```python
trainer = Seq2SeqTrainer(
    model=model,
    args=args,
    train_dataset=train_tokenized,
    eval_dataset=val_tokenized,
    data_collator=data_collator
)

trainer.train()
```

---

## Генерация суммаризации

```python
generated_ids = model.generate(
    **inputs,
    max_new_tokens=128,
    num_beams=4,
    early_stopping=True
)
```

---

## Метрики оценки

Для оценки качества использовались:

### ROUGE-1

Сравнение отдельных слов.

### ROUGE-2

Сравнение пар слов.

### ROUGE-L

Оценка длиннейшей общей подпоследовательности.

### LLM-as-a-Judge

Qwen получал:

- исходный текст;
- эталонную суммаризацию;
- предсказание модели.

Оценивание происходило по:

- сохранению главной информации;
- краткости;
- связности;
- отсутствию искажения смысла.

---

## Результаты

| Модель | ROUGE-1 | ROUGE-2 | ROUGE-L | LLM |
|---|---:|---:|---:|---:|
| ruT5 baseline | 8.79 | 3.27 | 8.79 | 3.20 |
| ruT5 fine-tuned | **13.22** | **5.93** | **12.86** | 2.69 |
| mT5 baseline | 1.28 | 0.44 | 1.25 | 2.29 |
| mT5 fine-tuned | 12.15 | 4.16 | 11.89 | 2.41 |

---

## Время обучения

Обучение проводилось на:

```text
RTX 3050 8GB
```

Время обучения:

| Модель | Время |
|---|---|
| ruT5 | ~14 минут |
| mT5 | ~1 час 52 минуты |

ruT5 обучалась примерно в 8 раз быстрее.

---

## Основные выводы

- Дообучение значительно повышает качество суммаризации.
- ruT5 показывает лучшие результаты для русского языка.
- ruT5 превосходит mT5 по скорости.
- mT5 иногда генерирует повторения.
- Метрики ROUGE и LLM-судья могут давать разные оценки.
- Для русскоязычных данных специализированная модель эффективнее мультиязычной.

---

## Структура проекта

```text
Abstractive-Text-Summarization/
│
├── summarization_with_transformers.ipynb
├── mt5_results/
├── rut5_results/
├── README.md
├── .gitignore
└── requirements.txt
```

---

## Авторы

Быкова А.О.  
Донецкая Е.А.  
Рублева С.С.

Научный руководитель:

Пионтковская И.И.

---

## Лицензия

Проект создан в образовательных целях.