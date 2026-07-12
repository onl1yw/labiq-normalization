# Развертывание

## Docker Compose

1. Создайте `.env` по примеру `.env.example` и укажите `GEMINI_API_KEY`.
2. Положите CSV ФСЛИ в `external/fsli/fsli.csv`.
3. Запустите `docker compose up --build`.
4. Проверьте `http://localhost:8765/healthz` и `http://localhost:8765/api/docs`.

Frontend проксирует `/api/*` в backend. Ключ существует только в окружении backend.
Оба контейнера работают без root, без capabilities и с read-only root filesystem.

## Production

Для одиночной демонстрации достаточно Compose. В production следует заменить локальные
job-файлы и кеши на объектное хранилище, а `ThreadPoolExecutor` на очередь задач. ФСЛИ
лучше доставлять как версионированный deployment artifact, а не включать в образ или Git.

Рекомендуемые настройки reverse proxy: TLS, ограничение тела 21 МБ, timeout не менее
15 минут для polling workflow и rate limit на создание заданий. `CORS_ORIGINS` должен
содержать только доверенные origins; по умолчанию CORS middleware не включен.
