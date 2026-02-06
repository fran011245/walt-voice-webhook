#!/usr/bin/env python3
"""
Walt API Server
Servidor HTTP simple que expone el sistema de fallback multi-modelo.

Uso:
    python3 walt_api_server.py [--port 8080] [--host 0.0.0.0]

Endpoints:
    POST /chat                    - Enviar un prompt y recibir respuesta
    POST /webhook/telegram/voice  - Recibir notas de voz de Telegram
    GET  /health                  - Health check
    GET  /stats                   - Estadísticas de proveedores
"""

import json
import logging
import argparse
import os
import sys
import requests
from http.server import HTTPServer, BaseHTTPRequestHandler
from urllib.parse import urlparse, parse_qs
from pathlib import Path

# Agregar el directorio de scripts al path
sys.path.insert(0, str(Path(__file__).resolve().parent))

from multi_model_fallback import MultiModelFallbackManager, APIResponse

# Configurar logging
LOG_PATH = '/home/walt/.openclaw/workspace/logs/walt_api.log'
os.makedirs(os.path.dirname(LOG_PATH), exist_ok=True)

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s: %(message)s',
    handlers=[
        logging.FileHandler(LOG_PATH),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)

# Cargar configuración de ElevenLabs
ELEVENLABS_API_KEY = os.getenv('ELEVENLABS_API_KEY', '')
TELEGRAM_BOT_TOKEN = os.getenv('TELEGRAM_BOT_TOKEN', '')

# Manager global (se inicializa una vez)
fallback_manager = None


def get_manager() -> MultiModelFallbackManager:
    """Obtener o crear el manager singleton"""
    global fallback_manager
    if fallback_manager is None:
        fallback_manager = MultiModelFallbackManager()
        logger.info("MultiModelFallbackManager inicializado")
    return fallback_manager


def transcribe_with_elevenlabs(audio_path: str) -> dict:
    """
    Transcribir audio usando ElevenLabs STT (Scribe)
    
    Args:
        audio_path: Ruta al archivo de audio
        
    Returns:
        dict con {'success': bool, 'text': str, 'error': str}
    """
    if not ELEVENLABS_API_KEY:
        return {'success': False, 'text': '', 'error': 'ELEVENLABS_API_KEY no configurada'}
    
    try:
        url = "https://api.elevenlabs.io/v1/speech-to-text"
        
        with open(audio_path, 'rb') as audio_file:
            files = {'file': audio_file}
            data = {
                'model_id': 'scribe_v1',
                'language_code': 'es',  # Español
                'tag_audio_events': 'false',
                'num_speakers': '1',
                'timestamps_granularity': 'word'
            }
            headers = {
                'xi-api-key': ELEVENLABS_API_KEY
            }
            
            logger.info(f"Enviando audio a ElevenLabs STT: {audio_path}")
            response = requests.post(url, headers=headers, files=files, data=data, timeout=60)
            
            if response.status_code == 200:
                result = response.json()
                text = result.get('text', '')
                logger.info(f"Transcripción exitosa: {text[:50]}...")
                return {'success': True, 'text': text, 'error': None}
            else:
                error_msg = f"ElevenLabs error {response.status_code}: {response.text}"
                logger.error(error_msg)
                return {'success': False, 'text': '', 'error': error_msg}
                
    except Exception as e:
        error_msg = f"Error transcribiendo: {str(e)}"
        logger.error(error_msg)
        return {'success': False, 'text': '', 'error': error_msg}


def download_telegram_file(file_id: str, download_dir: str = '/tmp/walt_audio') -> str:
    """
    Descargar archivo de audio de Telegram
    
    Args:
        file_id: Telegram file_id
        download_dir: Directorio donde guardar el archivo
        
    Returns:
        Ruta al archivo descargado
    """
    if not TELEGRAM_BOT_TOKEN:
        raise ValueError("TELEGRAM_BOT_TOKEN no configurado")
    
    os.makedirs(download_dir, exist_ok=True)
    
    # 1. Obtener file_path desde Telegram
    file_info_url = f"https://api.telegram.org/bot{TELEGRAM_BOT_TOKEN}/getFile"
    response = requests.get(file_info_url, params={'file_id': file_id}, timeout=30)
    
    if response.status_code != 200:
        raise Exception(f"Error obteniendo file info: {response.text}")
    
    result = response.json()
    if not result.get('ok'):
        raise Exception(f"Telegram API error: {result}")
    
    file_path = result['result']['file_path']
    
    # 2. Descargar el archivo
    download_url = f"https://api.telegram.org/file/bot{TELEGRAM_BOT_TOKEN}/{file_path}"
    file_ext = os.path.splitext(file_path)[1] or '.ogg'
    local_path = os.path.join(download_dir, f"{file_id}{file_ext}")
    
    logger.info(f"Descargando archivo de Telegram: {file_path}")
    file_response = requests.get(download_url, timeout=60)
    
    if file_response.status_code != 200:
        raise Exception(f"Error descargando archivo: {file_response.status_code}")
    
    with open(local_path, 'wb') as f:
        f.write(file_response.content)
    
    logger.info(f"Archivo descargado: {local_path}")
    return local_path


class WaltAPIHandler(BaseHTTPRequestHandler):
    """Handler para requests HTTP"""
    
    def _send_json_response(self, status_code: int, data: dict):
        """Enviar respuesta JSON"""
        self.send_response(status_code)
        self.send_header('Content-Type', 'application/json; charset=utf-8')
        self.send_header('Access-Control-Allow-Origin', '*')
        self.send_header('Access-Control-Allow-Methods', 'GET, POST, OPTIONS')
        self.send_header('Access-Control-Allow-Headers', 'Content-Type')
        self.end_headers()
        
        response_body = json.dumps(data, ensure_ascii=False, indent=2)
        self.wfile.write(response_body.encode('utf-8'))
    
    def _send_error_response(self, status_code: int, message: str, retry_after: int = None):
        """Enviar respuesta de error"""
        data = {
            "success": False,
            "error": True,
            "message": message
        }
        if retry_after:
            data["retry_after"] = retry_after
        self._send_json_response(status_code, data)
    
    def do_OPTIONS(self):
        """Manejar preflight CORS"""
        self.send_response(200)
        self.send_header('Access-Control-Allow-Origin', '*')
        self.send_header('Access-Control-Allow-Methods', 'GET, POST, OPTIONS')
        self.send_header('Access-Control-Allow-Headers', 'Content-Type')
        self.end_headers()
    
    def do_GET(self):
        """Manejar GET requests"""
        parsed = urlparse(self.path)
        path = parsed.path
        
        if path == '/health':
            self._handle_health()
        elif path == '/stats':
            self._handle_stats()
        elif path == '/':
            self._handle_root()
        else:
            self._send_error_response(404, f"Endpoint no encontrado: {path}")
    
    def do_POST(self):
        """Manejar POST requests"""
        parsed = urlparse(self.path)
        path = parsed.path
        
        if path == '/chat':
            self._handle_chat()
        elif path == '/webhook/telegram/voice':
            self._handle_telegram_voice()
        else:
            self._send_error_response(404, f"Endpoint no encontrado: {path}")
    
    def _handle_root(self):
        """GET / - Info del servidor"""
        data = {
            "service": "Walt API Server",
            "version": "1.1.0",
            "endpoints": {
                "POST /chat": "Enviar prompt y recibir respuesta",
                "POST /webhook/telegram/voice": "Recibir notas de voz de Telegram",
                "GET /health": "Health check",
                "GET /stats": "Estadísticas de proveedores"
            },
            "example": {
                "curl": 'curl -X POST http://localhost:8080/chat -H "Content-Type: application/json" -d \'{"prompt": "Hola Walt"}\''
            }
        }
        self._send_json_response(200, data)
    
    def _handle_health(self):
        """GET /health - Health check"""
        manager = get_manager()
        
        # Verificar Ollama
        ollama_provider = next(
            (p for p in manager.providers if p.get('type') == 'ollama'),
            None
        )
        ollama_available = False
        if ollama_provider:
            ollama_available = manager._is_ollama_available(ollama_provider)
        
        # Verificar configuración de voz
        voice_enabled = bool(ELEVENLABS_API_KEY and TELEGRAM_BOT_TOKEN)
        
        data = {
            "status": "healthy",
            "ollama_available": ollama_available,
            "providers_configured": len(manager.providers),
            "voice": {
                "enabled": voice_enabled,
                "elevenlabs_configured": bool(ELEVENLABS_API_KEY),
                "telegram_configured": bool(TELEGRAM_BOT_TOKEN)
            }
        }
        self._send_json_response(200, data)
    
    def _handle_stats(self):
        """GET /stats - Estadísticas de uso"""
        manager = get_manager()
        stats = manager.get_provider_stats()
        
        data = {
            "providers": stats,
            "total_requests": sum(s['attempts'] for s in stats.values()),
            "total_failures": sum(s['failures'] for s in stats.values()),
            "total_rate_limits": sum(s['rate_limits'] for s in stats.values())
        }
        self._send_json_response(200, data)
    
    def _handle_chat(self):
        """POST /chat - Procesar un prompt"""
        # Leer body
        try:
            content_length = int(self.headers.get('Content-Length', 0))
            if content_length == 0:
                self._send_error_response(400, "Request body vacío")
                return
            
            body = self.rfile.read(content_length)
            data = json.loads(body.decode('utf-8'))
        except json.JSONDecodeError as e:
            self._send_error_response(400, f"JSON inválido: {e}")
            return
        except Exception as e:
            self._send_error_response(400, f"Error leyendo request: {e}")
            return
        
        # Validar prompt
        prompt = data.get('prompt', '').strip()
        if not prompt:
            self._send_error_response(400, "Campo 'prompt' requerido y no puede estar vacío")
            return
        
        # Log request
        client_ip = self.client_address[0]
        logger.info(f"Chat request from {client_ip}: {prompt[:50]}...")
        
        # Procesar con fallback
        manager = get_manager()
        response = manager.chat(prompt)
        
        if response.success:
            logger.info(f"Respuesta exitosa via {response.provider}")
            self._send_json_response(200, {
                "success": True,
                "response": response.content,
                "provider": response.provider
            })
        else:
            logger.warning(f"Todos los proveedores fallaron: {response.error}")
            
            # Determinar código de estado
            status_code = 503  # Service Unavailable por defecto
            retry_after = 60
            
            if response.error_code == 429:
                status_code = 429
                retry_after = response.retry_after or 60
            
            # Mensaje user-friendly
            user_message = "Estoy con mucho tráfico ahora. Probá de nuevo en un minuto."
            if "rate limit" in (response.error or '').lower():
                user_message = "Límite de uso alcanzado. Probá de nuevo en un minuto."
            
            self._send_json_response(status_code, {
                "success": False,
                "error": True,
                "message": user_message,
                "detail": response.error,
                "retry_after": retry_after
            })
    
    def _handle_telegram_voice(self):
        """POST /webhook/telegram/voice - Recibir notas de voz de Telegram"""
        try:
            content_length = int(self.headers.get('Content-Length', 0))
            if content_length == 0:
                self._send_error_response(400, "Request body vacío")
                return
            
            body = self.rfile.read(content_length)
            data = json.loads(body.decode('utf-8'))
            
            logger.info(f"Webhook de voz recibido de Telegram")
            
            # Extraer info del mensaje
            message = data.get('message', {})
            voice = message.get('voice', {})
            chat = message.get('chat', {})
            
            if not voice:
                self._send_error_response(400, "No se encontró audio en el mensaje")
                return
            
            file_id = voice.get('file_id')
            chat_id = chat.get('id')
            
            if not file_id:
                self._send_error_response(400, "No se encontró file_id")
                return
            
            logger.info(f"Procesando nota de voz - chat_id: {chat_id}, file_id: {file_id[:20]}...")
            
            # Descargar audio de Telegram
            try:
                audio_path = download_telegram_file(file_id)
            except Exception as e:
                logger.error(f"Error descargando audio: {e}")
                self._send_error_response(500, f"Error descargando audio: {e}")
                return
            
            # Transcribir con ElevenLabs
            result = transcribe_with_elevenlabs(audio_path)
            
            # Limpiar archivo temporal
            try:
                os.remove(audio_path)
            except:
                pass
            
            if result['success']:
                self._send_json_response(200, {
                    "success": True,
                    "transcription": result['text'],
                    "chat_id": chat_id,
                    "file_id": file_id
                })
            else:
                self._send_error_response(500, f"Error en transcripción: {result['error']}")
                
        except json.JSONDecodeError as e:
            self._send_error_response(400, f"JSON inválido: {e}")
        except Exception as e:
            logger.error(f"Error procesando webhook: {e}")
            self._send_error_response(500, f"Error interno: {e}")
    
    def log_message(self, format, *args):
        """Override para usar nuestro logger"""
        logger.info(f"{self.client_address[0]} - {args[0]}")


def run_server(host: str = '0.0.0.0', port: int = 8080):
    """Iniciar el servidor HTTP"""
    # Pre-inicializar el manager
    get_manager()
    
    server_address = (host, port)
    httpd = HTTPServer(server_address, WaltAPIHandler)
    
    logger.info(f"="*50)
    logger.info(f"Walt API Server iniciando en http://{host}:{port}")
    logger.info(f"="*50)
    logger.info(f"Endpoints disponibles:")
    logger.info(f"  POST /chat                 - Enviar prompt")
    logger.info(f"  POST /webhook/telegram/voice - Notas de voz Telegram")
    logger.info(f"  GET  /health               - Health check")
    logger.info(f"  GET  /stats                - Estadísticas")
    logger.info(f"="*50)
    
    print(f"\n🧠 Walt API Server corriendo en http://{host}:{port}\n")
    print(f"Ejemplo de uso:")
    print(f'  curl -X POST http://localhost:{port}/chat \\')
    print(f'    -H "Content-Type: application/json" \\')
    print(f'    -d \'{{"prompt": "Hola Walt"}}\'\n')
    
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        logger.info("Servidor detenido por usuario")
        print("\n👋 Servidor detenido")
        httpd.shutdown()


def main():
    parser = argparse.ArgumentParser(description='Walt API Server')
    parser.add_argument('--host', default='0.0.0.0', help='Host to bind (default: 0.0.0.0)')
    parser.add_argument('--port', type=int, default=8080, help='Port to listen on (default: 8080)')
    
    args = parser.parse_args()
    run_server(host=args.host, port=args.port)


if __name__ == '__main__':
    main()
