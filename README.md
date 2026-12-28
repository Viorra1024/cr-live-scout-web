# CR Live Scout — iOS PiP Web Companion (`web_companion/`)

Лёгкий веб-компаньон на **FastAPI + HTML/JS Canvas PiP** для iPhone (фоновый PiP поверх Clash Royale без сворачивания игры) и планшета/ноутбука по общей ссылке `/room/{room_id}`.

## Принцип работы на iPhone («запустить один раз до игры»)
1. Откройте `https://<ваш-домен>/room/ios1` в Safari на iPhone **перед запуском игры**.
2. Нажмите большую кнопку **«📺 Запустить PiP / Окно»** и смахните Safari вверх — компактное окно **«Жду скан»** закрепится поверх Clash Royale.
3. Во время загрузки боя сделайте **Back Tap** (двойное/тройное касание задней крышки): iPhone Shortcut в фоне отправит скриншот на `POST /api/scan?room=ios1` **без шага «Открыть URL»**.
4. Открытая в фоне вкладка Safari через SSE/polling (1–1.5 сек) перерисует `<canvas>`, и плавающее PiP-окно обновится прямо поверх арены.

## Ключевые эндпоинты
- `POST /api/scan?room={room_id}&my_tag={tag}` — Gemini Vision OCR (`detected_mode`, `league_medals`, `name_hidden`) + 3-ступенчатый каскад поиска (2 волны по кланам → кэш лидерборда Path of Legends ±60 медалей → SQLite-кэш игроков) + правило 32 карт КВ и иконки EVO/HERO.
- `GET /room/{room_id}` — пульт комнаты с `canvas.captureStream(2)` → PiP (`8×1` `960×180` или `4×2` `640×320`), звуковым сигналом и карточками до 4 колод врага.
- `GET /api/room/{room_id}/pip.mp4` — резервный короткий зацикленный H.264 MP4 (Pillow + FFmpeg), если `captureStream` недоступен на конкретной версии iOS.

## Локальный запуск
```bash
cd web_companion
pip install -r requirements.txt
export SUPERCELL_API_TOKEN="..."
export GEMINI_API_KEY="..."
export SUPERCELL_BASE_URL="https://proxy.royaleapi.dev/v1"
uvicorn app.main:app --host 0.0.0.0 --port 8000
```

## Деплой на Render (бесплатный HTTPS)
Подключите репозиторий на [render.com](https://render.com) через **New → Blueprint** (`render.yaml`) и задайте `SUPERCELL_API_TOKEN`, `GEMINI_API_KEY` (и опционально `DEFAULT_PLAYER_TAG`).
