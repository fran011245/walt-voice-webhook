"""
Multi-Model Fallback Manager
Maneja fallback entre Llama (local), Claude (Anthropic), y Gemini (Google)
con detección de rate limits (429) y backoff exponencial.
"""

import json
import os
import time
import logging
import urllib.request
import urllib.error
from pathlib import Path
from typing import Dict, Any, List, Optional, Tuple
from dataclasses import dataclass

try:
    from dotenv import load_dotenv
    load_dotenv(Path(__file__).resolve().parent.parent / '.env')
except ImportError:
    pass


@dataclass
class APIResponse:
    """Respuesta estructurada de las APIs"""
    success: bool
    content: str
    error: Optional[str] = None
    error_code: Optional[int] = None
    retry_after: Optional[int] = None
    provider: Optional[str] = None


class RateLimitError(Exception):
    """Error específico para rate limits (429)"""
    def __init__(self, message: str, retry_after: int = 60):
        super().__init__(message)
        self.retry_after = retry_after


class MultiModelFallbackManager:
    def __init__(self, config_path: str = None):
        if config_path is None:
            config_path = '/home/walt/.openclaw/workspace/configs/multi_model_fallback.json'
        
        # Configurar logging
        log_path = '/home/walt/.openclaw/workspace/logs/multi_model_fallback.log'
        os.makedirs(os.path.dirname(log_path), exist_ok=True)
        
        logging.basicConfig(
            level=logging.INFO,
            format='%(asctime)s - %(levelname)s: %(message)s',
            handlers=[
                logging.FileHandler(log_path),
                logging.StreamHandler()
            ]
        )
        self.logger = logging.getLogger(__name__)

        # Cargar configuración
        with open(config_path, 'r') as f:
            self.config = json.load(f)
        
        # Inicializar estado de proveedores
        self.providers = self.config['providers']
        self.providers.sort(key=lambda x: x['priority'])
        
        # Config de rate limit handling
        self.rate_limit_config = self.config.get('rate_limit_handling', {
            'detect_429': True,
            'backoff_base': 2,
            'max_backoff': 60,
            'skip_to_next_on_429': True
        })
        
        # Inicializar métricas de uso
        self.provider_usage = {
            p['name']: {
                'attempts': 0, 
                'failures': 0, 
                'rate_limits': 0,
                'last_rate_limit': 0
            } for p in self.providers
        }
        
        # Cooldown por proveedor (timestamp hasta cuando no usar)
        self.provider_cooldown = {p['name']: 0 for p in self.providers}

    def _get_api_key(self, provider) -> Optional[str]:
        """Obtener API key de variables de entorno"""
        if 'api_key' not in provider:
            return None
        key_var = provider['api_key'].replace('${', '').replace('}', '')
        return os.environ.get(key_var)

    def _is_provider_in_cooldown(self, provider_name: str) -> bool:
        """Verificar si un proveedor está en cooldown por rate limit"""
        return time.time() < self.provider_cooldown.get(provider_name, 0)

    def _set_provider_cooldown(self, provider_name: str, seconds: int):
        """Poner un proveedor en cooldown"""
        self.provider_cooldown[provider_name] = time.time() + seconds
        self.logger.warning(f"{provider_name} en cooldown por {seconds}s")

    # =========================================================================
    # OLLAMA (Local)
    # =========================================================================
    
    def _call_ollama(self, provider: dict, prompt: str) -> APIResponse:
        """Llamar a Ollama local"""
        endpoint = provider.get('endpoint', 'http://localhost:11434')
        model = provider['model']
        
        try:
            data = json.dumps({
                "model": model,
                "prompt": prompt,
                "stream": False
            }).encode('utf-8')
            
            req = urllib.request.Request(
                f"{endpoint}/api/generate",
                data=data,
                headers={'Content-Type': 'application/json'}
            )
            
            with urllib.request.urlopen(req, timeout=120) as response:
                result = json.loads(response.read().decode('utf-8'))
                return APIResponse(
                    success=True,
                    content=result.get('response', ''),
                    provider='local_llama'
                )
        except urllib.error.URLError as e:
            return APIResponse(
                success=False,
                content='',
                error=f"Ollama no disponible: {e}",
                provider='local_llama'
            )
        except Exception as e:
            return APIResponse(
                success=False,
                content='',
                error=str(e),
                provider='local_llama'
            )

    def _is_ollama_available(self, provider: dict) -> bool:
        """Verificar si Ollama está disponible"""
        try:
            endpoint = provider.get('endpoint', 'http://localhost:11434')
            req = urllib.request.Request(f"{endpoint}/api/tags")
            with urllib.request.urlopen(req, timeout=5) as response:
                return response.status == 200
        except:
            return False

    # =========================================================================
    # ANTHROPIC (Claude)
    # =========================================================================
    
    def _call_anthropic(self, provider: dict, prompt: str) -> APIResponse:
        """Llamar a Anthropic Claude API"""
        api_key = self._get_api_key(provider)
        if not api_key:
            return APIResponse(
                success=False,
                content='',
                error='No API key for Anthropic',
                provider='anthropic_claude'
            )
        
        model = provider['model']
        
        try:
            data = json.dumps({
                "model": model,
                "max_tokens": 1024,
                "messages": [
                    {"role": "user", "content": prompt}
                ]
            }).encode('utf-8')
            
            req = urllib.request.Request(
                "https://api.anthropic.com/v1/messages",
                data=data,
                headers={
                    'Content-Type': 'application/json',
                    'x-api-key': api_key,
                    'anthropic-version': '2023-06-01'
                }
            )
            
            with urllib.request.urlopen(req, timeout=60) as response:
                result = json.loads(response.read().decode('utf-8'))
                content = result.get('content', [{}])[0].get('text', '')
                return APIResponse(
                    success=True,
                    content=content,
                    provider='anthropic_claude'
                )
                
        except urllib.error.HTTPError as e:
            error_body = e.read().decode('utf-8') if e.fp else ''
            
            # Detectar rate limit (429)
            if e.code == 429:
                retry_after = int(e.headers.get('retry-after', 60))
                self.logger.warning(f"Anthropic rate limit (429). Retry after: {retry_after}s")
                return APIResponse(
                    success=False,
                    content='',
                    error=f"Rate limit exceeded: {error_body}",
                    error_code=429,
                    retry_after=retry_after,
                    provider='anthropic_claude'
                )
            
            # Otros errores HTTP
            return APIResponse(
                success=False,
                content='',
                error=f"HTTP {e.code}: {error_body}",
                error_code=e.code,
                provider='anthropic_claude'
            )
            
        except Exception as e:
            return APIResponse(
                success=False,
                content='',
                error=str(e),
                provider='anthropic_claude'
            )

    # =========================================================================
    # GOOGLE (Gemini)
    # =========================================================================
    
    def _call_google(self, provider: dict, prompt: str) -> APIResponse:
        """Llamar a Google Gemini API"""
        api_key = self._get_api_key(provider)
        if not api_key:
            return APIResponse(
                success=False,
                content='',
                error='No API key for Google',
                provider='google_gemini'
            )
        
        model = provider['model']
        
        try:
            data = json.dumps({
                "contents": [
                    {"parts": [{"text": prompt}]}
                ]
            }).encode('utf-8')
            
            url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent?key={api_key}"
            
            req = urllib.request.Request(
                url,
                data=data,
                headers={'Content-Type': 'application/json'}
            )
            
            with urllib.request.urlopen(req, timeout=60) as response:
                result = json.loads(response.read().decode('utf-8'))
                # Extraer texto de la respuesta de Gemini
                candidates = result.get('candidates', [{}])
                if candidates:
                    content = candidates[0].get('content', {}).get('parts', [{}])[0].get('text', '')
                else:
                    content = ''
                return APIResponse(
                    success=True,
                    content=content,
                    provider='google_gemini'
                )
                
        except urllib.error.HTTPError as e:
            error_body = e.read().decode('utf-8') if e.fp else ''
            
            # Detectar rate limit (429)
            if e.code == 429:
                retry_after = int(e.headers.get('retry-after', 60))
                self.logger.warning(f"Google rate limit (429). Retry after: {retry_after}s")
                return APIResponse(
                    success=False,
                    content='',
                    error=f"Rate limit exceeded: {error_body}",
                    error_code=429,
                    retry_after=retry_after,
                    provider='google_gemini'
                )
            
            return APIResponse(
                success=False,
                content='',
                error=f"HTTP {e.code}: {error_body}",
                error_code=e.code,
                provider='google_gemini'
            )
            
        except Exception as e:
            return APIResponse(
                success=False,
                content='',
                error=str(e),
                provider='google_gemini'
            )

    # =========================================================================
    # OPENAI (GPT)
    # =========================================================================

    def _call_openai(self, provider: dict, prompt: str) -> APIResponse:
        """Llamar a OpenAI Chat Completions API"""
        api_key = self._get_api_key(provider)
        if not api_key:
            return APIResponse(
                success=False,
                content='',
                error='No API key for OpenAI',
                provider='openai_gpt4'
            )

        model = provider['model']

        try:
            data = json.dumps({
                "model": model,
                "max_tokens": 1024,
                "messages": [
                    {"role": "user", "content": prompt}
                ]
            }).encode('utf-8')

            req = urllib.request.Request(
                "https://api.openai.com/v1/chat/completions",
                data=data,
                headers={
                    'Content-Type': 'application/json',
                    'Authorization': f'Bearer {api_key}'
                }
            )

            with urllib.request.urlopen(req, timeout=60) as response:
                result = json.loads(response.read().decode('utf-8'))
                content = result.get('choices', [{}])[0].get('message', {}).get('content', '')
                return APIResponse(
                    success=True,
                    content=content,
                    provider='openai_gpt4'
                )

        except urllib.error.HTTPError as e:
            error_body = e.read().decode('utf-8') if e.fp else ''

            if e.code == 429:
                retry_after = int(e.headers.get('retry-after', 60))
                self.logger.warning(f"OpenAI rate limit (429). Retry after: {retry_after}s")
                return APIResponse(
                    success=False,
                    content='',
                    error=f"Rate limit exceeded: {error_body}",
                    error_code=429,
                    retry_after=retry_after,
                    provider='openai_gpt4'
                )

            return APIResponse(
                success=False,
                content='',
                error=f"HTTP {e.code}: {error_body}",
                error_code=e.code,
                provider='openai_gpt4'
            )

        except Exception as e:
            return APIResponse(
                success=False,
                content='',
                error=str(e),
                provider='openai_gpt4'
            )

    # =========================================================================
    # DISPATCHER - Llama al proveedor correcto
    # =========================================================================

    def _call_provider(self, provider: dict, prompt: str) -> APIResponse:
        """Dispatcher: llama al método correcto según el tipo de proveedor"""
        provider_type = provider.get('type', 'api')
        provider_name = provider['name']

        if provider_type == 'ollama':
            return self._call_ollama(provider, prompt)
        elif 'anthropic' in provider_name.lower() or 'claude' in provider_name.lower():
            return self._call_anthropic(provider, prompt)
        elif 'openai' in provider_name.lower() or 'gpt' in provider_name.lower():
            return self._call_openai(provider, prompt)
        elif 'google' in provider_name.lower() or 'gemini' in provider_name.lower():
            return self._call_google(provider, prompt)
        else:
            # Fallback genérico
            return APIResponse(
                success=False,
                content='',
                error=f"Tipo de proveedor desconocido: {provider_name}",
                provider=provider_name
            )

    # =========================================================================
    # MAIN CHAT METHOD
    # =========================================================================
    
    def chat(self, prompt: str) -> APIResponse:
        """
        Método principal: procesa un prompt usando fallback entre proveedores.
        Intenta Llama primero, luego Claude, luego Gemini.
        Maneja 429 con cooldown y salta al siguiente proveedor.
        """
        max_retries = self.config['fallback_strategy']['max_retries']
        base_delay = self.config['fallback_strategy']['retry_delay']
        
        errors_collected = []
        
        for attempt in range(max_retries):
            for provider in self.providers:
                provider_name = provider['name']
                
                # Saltar si está en cooldown
                if self._is_provider_in_cooldown(provider_name):
                    self.logger.info(f"Saltando {provider_name} (en cooldown)")
                    continue
                
                # Verificar Ollama disponible antes de intentar
                if provider.get('type') == 'ollama':
                    if not self._is_ollama_available(provider):
                        self.logger.info(f"Saltando {provider_name} (Ollama no disponible)")
                        continue
                
                self.logger.info(f"Intentando con {provider_name}...")
                self.provider_usage[provider_name]['attempts'] += 1
                
                response = self._call_provider(provider, prompt)
                
                if response.success:
                    self.logger.info(f"Éxito con {provider_name}")
                    return response
                
                # Manejar rate limit (429)
                if response.error_code == 429:
                    self.provider_usage[provider_name]['rate_limits'] += 1
                    self.provider_usage[provider_name]['last_rate_limit'] = time.time()
                    
                    cooldown = response.retry_after or 60
                    if self.rate_limit_config.get('skip_to_next_on_429', True):
                        self._set_provider_cooldown(provider_name, cooldown)
                        self.logger.warning(f"429 en {provider_name}, saltando al siguiente")
                        continue
                    else:
                        # Esperar y reintentar mismo proveedor
                        self.logger.warning(f"429 en {provider_name}, esperando {cooldown}s")
                        time.sleep(min(cooldown, self.rate_limit_config.get('max_backoff', 60)))
                
                # Registrar fallo
                self.provider_usage[provider_name]['failures'] += 1
                errors_collected.append(f"{provider_name}: {response.error}")
                self.logger.warning(f"Fallo en {provider_name}: {response.error}")
            
            # Backoff exponencial entre rondas
            if attempt < max_retries - 1:
                wait = min(base_delay * (2 ** attempt), 30)
                self.logger.info(f"Todos los proveedores fallaron, esperando {wait}s antes de reintentar")
                time.sleep(wait)
        
        # Todos fallaron
        error_summary = "; ".join(errors_collected[-3:])  # Últimos 3 errores
        self.logger.error(f"Todos los proveedores fallaron: {error_summary}")
        
        return APIResponse(
            success=False,
            content='',
            error=f"Todos los proveedores fallaron. Últimos errores: {error_summary}",
            provider=None
        )

    def get_provider_stats(self) -> Dict[str, Any]:
        """Obtener estadísticas de uso de proveedores"""
        stats = {}
        for provider in self.providers:
            name = provider['name']
            usage = self.provider_usage[name]
            attempts = usage['attempts']
            failures = usage['failures']
            rate_limits = usage['rate_limits']
            success_rate = (attempts - failures) / max(attempts, 1) * 100
            
            stats[name] = {
                'attempts': attempts,
                'failures': failures,
                'rate_limits': rate_limits,
                'success_rate': round(success_rate, 1),
                'in_cooldown': self._is_provider_in_cooldown(name)
            }
        return stats


# =========================================================================
# FUNCIONES DE CONVENIENCIA
# =========================================================================

def quick_chat(prompt: str) -> str:
    """
    Función simple para hacer una consulta rápida.
    Usa el sistema de fallback completo.
    """
    manager = MultiModelFallbackManager()
    response = manager.chat(prompt)
    
    if response.success:
        return response.content
    else:
        raise Exception(response.error)


def quick_local_query(prompt: str) -> str:
    """Consulta rápida usando solo Llama local"""
    manager = MultiModelFallbackManager()
    
    ollama_provider = next(
        (p for p in manager.providers if p.get('type') == 'ollama'), 
        None
    )
    
    if ollama_provider and manager._is_ollama_available(ollama_provider):
        response = manager._call_ollama(ollama_provider, prompt)
        if response.success:
            return response.content
        raise Exception(response.error)
    else:
        raise Exception("Ollama no disponible")


# =========================================================================
# MAIN / TEST
# =========================================================================

def main():
    """Test del sistema de fallback"""
    print("=== Test del sistema Multi-Model Fallback ===\n")
    
    manager = MultiModelFallbackManager()
    
    # Test 1: Query con fallback completo
    print("1. Probando sistema de fallback completo...")
    response = manager.chat("Responde en español muy brevemente: ¿Qué es Python?")
    
    if response.success:
        print(f"   Proveedor usado: {response.provider}")
        print(f"   Respuesta: {response.content[:200]}...\n")
    else:
        print(f"   Error: {response.error}\n")
    
    # Test 2: Estadísticas
    print("2. Estadísticas de Proveedores:")
    stats = manager.get_provider_stats()
    for name, data in stats.items():
        cooldown_status = " [COOLDOWN]" if data['in_cooldown'] else ""
        print(f"   {name}: {data['attempts']} intentos, {data['success_rate']}% éxito, {data['rate_limits']} rate limits{cooldown_status}")


if __name__ == "__main__":
    main()
