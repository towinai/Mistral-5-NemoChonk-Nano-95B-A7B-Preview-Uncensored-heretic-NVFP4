---
language:
  - en
  - es
license: apache-2.0
tags:
  - mistral
  - vllm
  - nvfp4
  - quantized
  - reasoning
  - uncensored
  - litellm
  - librechat
  - openai-compatible
pipeline_tag: text-generation
library_name: vllm
---

# Mistral-5-Nano-95B-A7B-Uncensored-NVFP4

Cuantización en formato **NVFP4** del modelo de razonamiento y generación de texto `Mistral-5-Nano-95B-A7B-Uncensored`, pensada para despliegue local u on-premise con **vLLM** y para exponerse a través de un proxy compatible con la API de OpenAI (**LiteLLM** o **LibreChat**).

> **Aviso de uso:** esta variante es *uncensored* y está orientada a entornos controlados de investigación, desarrollo y despliegue soberano u on-premise. El operador es responsable de aplicar controles de acceso, filtrado y políticas de uso adecuadas en producción.

> **Derivado no oficial:** este repositorio no está afiliado ni respaldado por Mistral AI. Atribución del modelo base: `<completar con el repositorio original>`.

---

## Características principales

* **Formato de pesos:** `safetensors` cuantizado en **NVFP4**.
* **Razonamiento (*reasoning content*):** el modelo emite un bloque de razonamiento (`reasoning_content`) separado de la respuesta final (`content`).
* **Valores de `reasoning_effort`:** en el despliegue probado solo se aceptan `low`, `high` o `max`. Otros valores, como `medium`, `none` o vacío, devuelven `HTTP 400`.
* **Compatibilidad OpenAI:** se sirve con `vLLM` (`/v1/chat/completions`) y se consume desde proxies como `LiteLLM` o interfaces como `LibreChat`.

---

## Requisitos e infraestructura recomendada

* **Motor de inferencia:** `vLLM`, con soporte para NVFP4 y un *reasoning parser* compatible.
* **Orquestación:** Docker o Docker Compose.
* **Proxy opcional (recomendado):** `LiteLLM Proxy` para gestionar claves virtuales, aplicar *timeouts* más largos y normalizar parámetros.
* **Hardware:** GPU con soporte nativo para NVFP4 y VRAM suficiente para el modelo cuantizado y la caché KV.

---

## Despliegue rápido con vLLM (Docker)

Monta el directorio local con `config.json` y los shards `safetensors` del modelo:

```bash
docker run -d --name vllm-server \
  --gpus all \
  -p 127.0.0.1:8000:8000 \
  -v /path/to/Mistral-5-Nano-95B-A7B-Uncensored-NVFP4:/models/nemochonk:ro \
  vllm/vllm-openai:latest \
  --model /models/nemochonk \
  --served-model-name nemochonk \
  --host 0.0.0.0 \
  --port 8000
```

> Este comando no incluye el *reasoning parser* de tu versión de vLLM, sin el cual no aparece `reasoning_content`. Añádelo según la documentación de vLLM. Si necesitas contexto o parámetros de speculative decoding concretos, ajústalos a tu entorno.

### Verificación directa del backend vLLM

```bash
curl -s http://<VLLM_HOST>:8000/v1/models
```

---

## Integración con LiteLLM Proxy

Si expones el modelo detrás de **LiteLLM**, define perfiles separados según el caso de uso y usa `drop_params: true`. El perfil `nemochonk` es un paso directo: el cliente controla `reasoning_effort`. El perfil `nano-fast` fija un valor bajo y un límite de salida.

### Ejemplo de `config.yaml` para LiteLLM

```yaml
model_list:
  - model_name: nemochonk
    litellm_params:
      model: openai/nemochonk
      api_base: http://<VLLM_HOST>:8000/v1
      api_key: "local-no-key"
      drop_params: true

  - model_name: nano-fast
    litellm_params:
      model: openai/nemochonk
      api_base: http://<VLLM_HOST>:8000/v1
      api_key: "local-no-key"
      reasoning_effort: low
      max_tokens: 4000
      drop_params: true

general_settings:
  master_key: os.environ/LITELLM_MASTER_KEY
  store_model_in_db: false

litellm_settings:
  request_timeout: 900
  set_verbose: false
```

> **Nota sobre indentación en LiteLLM:** `litellm_settings:` debe declararse solo en el nivel raíz del archivo YAML, nunca dentro de `litellm_params:`.

---

## Integración con LibreChat (`librechat.yaml`)

Ejemplo de endpoint personalizado apuntando al proxy LiteLLM:

```yaml
endpoints:
  custom:
    - name: "nemochonk"
      apiKey: "<LITELLM_VIRTUAL_API_KEY>"
      baseURL: "http://<LITELLM_HOST>:4000/v1"
      models:
        default: ["nano-fast", "nemochonk"]
        fetch: false
      titleConvo: true
      titleModel: "nano-fast"
      modelDisplayLabel: "NEMOCHONK (NVFP4)"
```

---

## Prueba de inferencia (`curl`)

```bash
curl -s -X POST "http://<LITELLM_HOST>:4000/v1/chat/completions" \
  -H "Authorization: Bearer <LITELLM_VIRTUAL_API_KEY>" \
  -H "Content-Type: application/json" \
  -d '{
    "model": "nemochonk",
    "messages": [
      {"role": "user", "content": "Responde solo OK"}
    ]
  }'
```

### Respuesta esperada (ejemplo)

```json
{
  "model": "nemochonk",
  "object": "chat.completion",
  "choices": [
    {
      "finish_reason": "stop",
      "index": 0,
      "message": {
        "role": "assistant",
        "content": "OK",
        "reasoning_content": "..."
      }
    }
  ]
}
```

---

## Solución de problemas frecuentes

| Error | Causa | Solución |
| --- | --- | --- |
| `400 BadRequestError: reasoning_effort should be one of ['low', 'high', 'max']` | El cliente o el proxy envió un valor no soportado para `reasoning_effort`. | Usar `low`, `high` o `max`, y `drop_params: true` en `litellm_params`. |
| `403 Forbidden` o modelo no encontrado en el proxy | El cliente solicita un alias antiguo, o la clave virtual no tiene permisos sobre el modelo. | Revisar `modelDisplayLabel`, `titleModel` y la configuración del agente en el cliente (por ejemplo, LibreChat). |
| Los cambios de `config.yaml` no se aplican tras reiniciar LiteLLM | Con `store_model_in_db: true`, LiteLLM conserva definiciones antiguas en su base de datos. | Actualizar o sincronizar el modelo desde la base de datos o el panel de administración de LiteLLM. |
| `reasoning_tokens` consume el presupuesto de salida | El razonamiento puede alargar la generación en prompts complejos. | Subir `max_tokens` (por ejemplo, 4000 en perfiles rápidos) o usar `reasoning_effort: low`. |

---

## Limitaciones y consideraciones

* La cuantización **NVFP4** reduce mucho el consumo de memoria y mejora el *throughput*, pero puede introducir pequeñas diferencias de precisión respecto a los pesos en FP16 o BF16.
* Al ser una variante *uncensored*, no incluye filtros de alineamiento de seguridad por defecto.
* Las pruebas documentadas son cualitativas y de muestra pequeña. No constituyen un benchmark formal ni una evaluación de *jailbreak* o *red-teaming*.
* Para tareas de baja latencia, usa un perfil acotado (`nano-fast`) con `reasoning_effort: low` y un límite de `max_tokens`.

---

Autor del desarrollo del modelo TOWIN-AI

---

## Licencia

Este repositorio se distribuye bajo la **Apache License 2.0**. Texto completo: https://www.apache.org/licenses/LICENSE-2.0

