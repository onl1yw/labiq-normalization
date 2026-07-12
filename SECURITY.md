# Security

Не публикуйте медицинские документы, OCR-кеши и API-ключи в issues или pull requests.

Для локального запуска храните `GEMINI_API_KEY` только в `.env`. Файл исключен из Git и
Docker build context. Frontend не читает ключ и не сохраняет его в browser storage.
При использовании заголовка `X-Gemini-Api-Key` запускайте сервис только через HTTPS.

Обнаруженную уязвимость отправляйте через private vulnerability report в разделе
Security репозитория, а не публичным issue. Укажите затронутую версию, способ
воспроизведения и возможное влияние.
