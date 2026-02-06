# Walt Voice Webhook

Webhook para recibir notas de voz de Telegram y transcribir con ElevenLabs STT.

## Deploy en Render

1. **Crear repo en GitHub:**
   ```bash
   cd projects/voice-webhook
   git init
   git add .
   git commit -m "Initial commit"
   gh repo create walt-voice-webhook --public --push
   ```

2. **Crear servicio en Render:**
   - Ir a [render.com](https://render.com)
   - New → Web Service
   - Conectar el repo de GitHub
   - Render detecta automáticamente `render.yaml`

3. **Configurar variables de entorno:**
   En el dashboard de Render, agregar:
   - `ELEVENLABS_API_KEY` = sk_b1b2788ef70f6768237fe8730b93bc0bb63fb78f1425449b
   - `TELEGRAM_BOT_TOKEN` = (tu token)
   - `MOONSHOT_API_KEY` = (opcional, para fallback)
   - `ANTHROPIC_API_KEY` = (opcional, para fallback)

4. **Configurar webhook en Telegram:**
   Una vez deployado, obtener la URL (ej: `https://walt-voice-webhook.onrender.com`)
   
   Luego configurar el webhook:
   ```
   curl -X POST "https://api.telegram.org/bot<TOKEN>/setWebhook" \
     -H "Content-Type: application/json" \
     -d '{"url": "https://walt-voice-webhook.onrender.com/webhook/telegram/voice"}'
   ```

## Endpoints

- `POST /webhook/telegram/voice` - Recibe notas de voz de Telegram
- `GET /health` - Health check
- `POST /chat` - Chat API (fallback multi-modelo)

## Respuesta del webhook

```json
{
  "success": true,
  "transcription": "Texto transcrito del audio...",
  "chat_id": 123456789,
  "file_id": "AwACAg..."
}
```

## Costos

- **ElevenLabs Scribe:** ~$0.10/minuto de audio
- **Render Free Tier:** Gratis (se duerme después de 15 min)
