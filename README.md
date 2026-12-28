# CR Live Scout — Web Companion

Лёгкий веб-компаньон на **FastAPI + HTML/JS** для анализа колод противника в Clash Royale с iPhone (через Back Tap / Shortcuts) и просмотра результатов в реальном времени на iPad, ноутбуке или втором телефоне.

## Возможности
- **`POST /api/scan?room=<id>`** — принимает скриншот (multipart `file`, raw binary из iOS Shortcuts или JSON `image_base64`), обрезает верхние 32%, распознаёт ник/клан через Gemini Vision (авто-выбор и fallback моделей `flash-lite`/`flash`), находит игрока через параллельный «клановый мост» в Supercell API / RoyaleAPI Proxy, парсит EVO/HERO/Champion и соблюдает строгое правило 32 уникальных карт в КВ.
- **`GET /room/{room_id}`** — адаптивный интерфейс с мгновенным обновлением по **SSE** (и авто-фолбэком на polling каждые 2 сек), сеткой до 4 колод врага 4×2, чипами `% побед` ваших несыгранных колод КВ, кнопками **«Сыграна» / «Играет»** и советником для Дуэли.
- **iPhone Shortcuts (Back Tap)** — встроенная кнопка с копированием URL и пошаговой инструкцией.

## Локальный запуск
```bash
pip install -r requirements.txt
export SUPERCELL_API_TOKEN="..."
export GEMINI_API_KEY="..."
export DEFAULT_PLAYER_TAG="#..."
uvicorn app.main:app --host 0.0.0.0 --port 8000
```

## Бесплатный деплой на Render (HTTPS)
1. Залейте папку `CRLiveScoutWeb` в GitHub-репозиторий.
2. На [render.com](https://render.com) выберите **New → Blueprint** и укажите репозиторий (используется `render.yaml`).
3. Задайте переменные окружения `SUPERCELL_API_TOKEN`, `GEMINI_API_KEY`, `DEFAULT_PLAYER_TAG` (для `proxy.royaleapi.dev` в Supercell Developer Portal укажите IP `45.79.218.79`).
4. Откройте выданную HTTPS-ссылку вида `https://cr-live-scout-web.onrender.com/room/war1`.
