# LABIQ Normalization

Демонстрационный сервис B3Med для structured OCR лабораторных бланков и сопоставления
распознанных показателей с Федеральным справочником лабораторных исследований (ФСЛИ).

**Live demo:** [b3med-demo-z2bkfrg6xa-ew.a.run.app](https://b3med-demo-z2bkfrg6xa-ew.a.run.app/)

Это технический MVP, а не медицинское изделие. Сервис не ставит диагнозы, не интерпретирует
значения и не заменяет лабораторную или врачебную валидацию.

## Что демонстрирует проект

- structured OCR одного изображения через Gemma 4 26B A4B;
- поиск top-20 кандидатов по 20 586 актуальным записям ФСЛИ через Gemini Embedding 2;
- document-level выбор из top-10 через Gemini 3.5 Flash;
- явные состояния `match`, `ambiguous`, `no_match` и `unit_unverified`;
- browser-owned API key и жизненный цикл пользовательских данных без серверной БД;
- восстановление незавершённой browser-сессии после перезагрузки вкладки;
- локальный CSV без сохранения результата на серверный диск.

## Pipeline

```mermaid
flowchart LR
    A["JPEG / PNG / WebP"] --> B["Structured OCR<br/>Gemma 4 26B A4B"]
    B --> C["Обезличенные строки<br/>и контекст документа"]
    C --> D["Top-20 ФСЛИ<br/>Gemini Embedding 2"]
    D --> E["Document matcher<br/>Gemini 3.5 Flash"]
    E --> F["Статусы, ФСЛИ ID<br/>и локальный CSV"]
```

1. OCR извлекает только лабораторные строки, единицы, референсы, материал, метод и
   оборудование. Персональные поля запрещены выходной JSON Schema.
2. Для каждой строки строится асимметричный embedding-query. Векторный поиск возвращает
   20 кандидатов из включённого snapshot ФСЛИ 3.64.
3. Один document-level запрос выбирает решения для всех строк. Matcher видит обезличенный
   OCR и кандидатов, но не исходное изображение.
4. Числовая конверсия единиц не выполняется. Если обозначения нельзя безопасно сопоставить,
   результат остаётся `unit_unverified`, а `normalized_value` не заполняется.

Подробности: [docs/architecture.md](docs/architecture.md).

## Жизненный цикл данных

```mermaid
sequenceDiagram
    participant U as Browser
    participant A as API
    participant G as Gemini API
    U->>U: Blob сохраняется в IndexedDB
    U->>A: Изображение + X-Gemini-Api-Key
    A->>A: Job хранится только в RAM
    A->>G: OCR / embeddings / matcher
    G-->>A: Structured responses
    A-->>U: Terminal result
    U->>U: Blob заменяется result JSON
    U->>A: DELETE /api/v1/jobs/{id}
    A->>A: Job удаляется из RAM
```

- Gemini API key хранится в `sessionStorage` текущей вкладки и передаётся только в
  `X-Gemini-Api-Key`. В backend-конфигурации общего ключа нет.
- Изображения, OCR-строки и результаты не записываются backend-ом на диск.
- Если вкладка закрылась до получения ответа, производная копия изображения остаётся в
  IndexedDB и может быть отправлена повторно с тем же `Idempotency-Key`.
- Если `DELETE` не пришёл, terminal job остаётся в RAM. Хранилище удерживает не более 100
  неподтверждённых terminal jobs и вытесняет самые старые.
- На диске backend-а остаётся только нечувствительный reference cache эмбеддингов ФСЛИ.
- Исходное изображение всё равно передаётся внешнему Gemini API. Демо не предназначено для
  реальных медицинских данных без отдельно согласованного защищённого контура.

## Локальный запуск

Требуются Docker с Compose и Gemini API key пользователя.

```bash
git clone https://github.com/onl1yw/labiq-normalization.git
cd labiq-normalization
docker compose up --build
```

Интерфейс: <http://127.0.0.1:8765>

OpenAPI: <http://127.0.0.1:8765/api/docs>

ФСЛИ 3.64 уже включён в репозиторий как zip и распаковывается только в backend-образ.
Embedding matrix намеренно не хранится в Git: это производный бинарный артефакт размером
около 241 МиБ. При первом локальном запросе backend построит его с помощью введённого ключа
(примерно 206 batch-запросов) и сохранит в Docker volume `labiq-cache`. Следующие запросы
используют готовую матрицу. Для быстрой проверки без прогрева используйте live demo.

Порт можно изменить через `.env`:

```bash
cp .env.example .env
# LABIQ_PORT=8765
```

## HTTP API

Создать image job:

```bash
curl -X POST http://127.0.0.1:8765/api/v1/jobs/image \
  -H "Content-Type: image/jpeg" \
  -H "X-Gemini-Api-Key: $GEMINI_API_KEY" \
  -H "Idempotency-Key: demo-upload-0001" \
  --data-binary @report.jpg
```

Получить состояние и подтвердить удаление:

```bash
curl http://127.0.0.1:8765/api/v1/jobs/JOB_ID
curl -X DELETE http://127.0.0.1:8765/api/v1/jobs/JOB_ID
```

Можно пропустить OCR и отправить одну уже структурированную строку:

```bash
curl -X POST http://127.0.0.1:8765/api/v1/jobs/ocr-row \
  -H "Content-Type: application/json" \
  -H "X-Gemini-Api-Key: $GEMINI_API_KEY" \
  -d '{
    "raw_row_text": "Гемоглобин | 161 | г/л | 132-172",
    "raw_name": "Гемоглобин",
    "raw_value_text": "161",
    "raw_value": 161,
    "raw_unit": "г/л",
    "reference_low": 132,
    "reference_high": 172,
    "reference_text": "132-172",
    "sample_type": "Кровь (ЭДТА)"
  }'
```

API также сохраняет совместимость с `multipart/form-data`, alias `POST /api/v1/jobs` и
`GET /api/v1/jobs/{id}/results.csv`. Текущий UI использует raw body и формирует CSV локально.

## Ограничения MVP

- UI принимает JPEG/PNG/WebP до 40 МиБ и при необходимости уменьшает изображение до 3072 px.
  Прямой API принимает до 13 МиБ из-за base64 overhead Gemini `generateContent`.
- Один backend process выполняет задания одним worker-ом; очередь допускает не более восьми
  queued/running jobs.
- Job state находится только в памяти. Перезапуск процесса сбрасывает активные задания.
- Корректная запись должна присутствовать в retrieval top-20; matcher не может восстановить
  отсутствующего кандидата.
- `match` означает решение модели внутри candidate set, а не независимую медицинскую проверку.
- Числовые значения между единицами не пересчитываются.
- Регистрации, пользовательских аккаунтов, серверных токенов и долгосрочного хранения нет.

## Структура

```text
src/labnorm/       runtime pipeline и HTTP API
web/               статический browser UI
tests/             unit- и boundary-тесты
external/fsli/     включённый snapshot ФСЛИ 3.64
docker/nginx/      frontend reverse proxy
scripts/run_api.py локальная точка входа
docs/              архитектура и историческая оценка
```

Исследовательские датасеты, API-кеши, изображения и экспериментальные pipeline в публичный
репозиторий не входят.

## Проверка

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[dev]'
ruff check src tests
pytest -q
docker build -f Dockerfile.backend -t labiq-backend:local .
docker build -f Dockerfile.frontend -t labiq-frontend:local .
```

CI выполняет lint, unit-тесты, простой secret scan и сборку обоих non-root контейнеров.

## Evaluation

Имеющиеся результаты относятся к ранним пилотам и не являются измерением текущего
deployment. Они сохранены с явными ограничениями в [docs/evaluation.md](docs/evaluation.md).
Для production-решения необходима независимо размеченная выборка и заранее определённые
пороги candidate recall, exact-ID precision, coverage и корректных abstention-решений.
