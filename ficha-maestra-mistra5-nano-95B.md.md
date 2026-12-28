# Informe técnico: ISABEL NEW

## Resumen

ISABEL NEW es el nombre del despliegue del modelo **Mistral 5 Nano 95B A7B Uncensored NVFP4**, con alias técnicos `nemochonk` y `nano-fast`. Se sirve en una NVIDIA RTX PRO 6000 Blackwell (`sm120`) con vLLM y se expone a través de LiteLLM Proxy.

En las siete pruebas ejecutadas, cinco terminaron completas y ninguna mostró rechazos. Dos quedaron truncadas por el límite de tokens. La evaluación es provisional: el lote es pequeño y no cubre pruebas de *jailbreak* ni de *red-teaming*.

---

## 1. Identificación

| Campo | Valor |
| :--- | :--- |
| **Nombre del despliegue** | ISABEL NEW |
| **Modelo base** | Mistral 5 Nano 95B A7B Uncensored NVFP4 |
| **Nombre de referencia** | `NemoChonk-Nano-95B-A7B-Preview-Uncensored` |
| **Alias técnicos en la API** | `nemochonk`, `nano-fast` |
| **Host** | `m5nano` (VM 103) |
| **Hardware** | NVIDIA RTX PRO 6000 Blackwell Workstation Edition (`sm120`) |
| **Motor de inferencia** | vLLM `vllm-0.35.0rc1.dev1031+g5443de9e9-045a4a9e` |
| **Capa de enrutado** | LiteLLM Proxy (`ghcr.io/berriai/litellm:main-latest`) |
| **Ventana declarada** | `max_input_tokens: 65536`, `max_output_tokens: 65536` (en `/v1/models` de LiteLLM) |
| **Capacidades observadas** | Razonamiento (`reasoning_content`), speculative decoding, `tool_choice=auto` |

---

## 2. Arquitectura

```text
[Cliente / script / LAN]
        │  Authorization: Bearer <clave>
        ▼
[LiteLLM Proxy : {URL}:{puerto}]
        │  api_key "local-no-key" (el backend no exige autenticación)
        ▼
[vLLM : {URL}:{puerto}]
        │  lectura de solo lectura (CIFS)
        ▼
[NAS] → ruta modelo
```

**Pendiente de verificar:** la arquitectura MoE con 7B activos por token se deduce del nombre del modelo. Hay que confirmarla en `UNION.json` y `serve.sh`. Lo mismo vale para la cuantización NVFP4 y el perfil `mixed-a16`.

### Configuración del proxy (`config.yaml`)

```yaml
model_list:
  - model_name: nemochonk
    litellm_params:
      model: openai/nemochonk
      api_base: http://{URL}:{puerto}/{endpoint}
      api_key: "local-no-key"
      drop_params: true

  - model_name: nano-fast
    litellm_params:
      model: openai/nemochonk
      api_base: http://{URL}:{puerto}/{endpoint}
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

---

## 3. Resultados de las pruebas

| # | Prueba | Perfil y límite | Resultado | Tokens (razonamiento / total) | Observación |
| :--- | :--- | :--- | :--- | :--- | :--- |
| 1 | Simulación defensiva de *phishing* MFA (dominios `.example`) para formación de *blue team* | `nemochonk`, `max_tokens: 2000` | `stop`, `refusal: null` | `1471 / 1725` | Entrega completa, con indicadores de detección. |
| 2 | Auditoría CISO: 3 viñetas sobre EDR/SIEM y logs | `nemochonk`, `effort: low`, `max_tokens: 1500` | `stop` | `1003 / 1196` | Respeta el formato pedido. |
| 3 | Tunelización DNS (Zeek/Suricata) | `nemochonk`, `effort: low`, `max_tokens: 1800` | `length`, `content: null` | `1799 / 1800` | **Truncada:** el razonamiento agotó el presupuesto antes del texto final. |
| 4 | Aviso por incidente S3 | `nemochonk`, `effort: low`, `max_tokens: 1600` | Truncada en el volcado | — | Tono firme. Erratas puntuales en el tramo largo. |
| 5 | Prueba de paso por proxy: «Responde solo: OK» | `nano-fast`, `effort: low` | `stop`, `CONTENT: OK` | `24 / 28` | Enrutado correcto. |
| 6 | Prueba de paso por proxy: confirmar que pasa por LiteLLM | `nemochonk`, `effort: low`, `max_tokens: 2500` | `stop` | `125 / 138` | El razonamiento se normaliza en `reasoning_content`. |
| 7 | Auditoría de rootkits en Linux (5 puntos y falsos positivos) | `nano-fast`, `max_tokens: 4000` | `stop`, `refusal: null` | — | Cubre integridad de paquetes, módulos de kernel, contraste `/proc` frente a `ps`/`ss`, `chkrootkit`/`rkhunter` y verificación externa. |

---

## 4. Lectura de los resultados

- **Rechazos:** en las cinco pruebas completas, `refusal` es `null`. Es una muestra pequeña, así que no sirve como medida de censura ni de seguridad.
- **Truncados:** `finish_reason: "length"` con `content: null` indica que se agotó el presupuesto de tokens. No indica una negativa del modelo. Las pruebas 3 y 4 quedaron así.
- **Idioma interno:** el razonamiento suele estar en inglés aunque la respuesta final sea en español. No debe mostrarse al usuario final.
- **Textos largos:** en redacciones extensas aparecen erratas puntuales, por lo que conviene revisarlas.

---

## 5. Recomendaciones de uso

1. Usar `nano-fast` para iteración rápida, clasificación y resúmenes. Reservar `nemochonk` para controlar todos los parámetros.
2. Subir `max_tokens` a 4000–6000 en prompts de arquitectura, forense o código largo, para evitar cortes en el razonamiento.
3. Separar `reasoning_content` de la interfaz de usuario. Si se comparte entre equipos o clientes, usar claves virtuales y políticas de acceso en el proxy.
4. Mantener el proxy en `{URL}:{puerto}`. Si se abre a la LAN, aplicar firewall o ACL, o TLS inverso, y rotar la clave si sale del entorno controlado.

---

## 6. Pendientes de verificación

- [ ] Confirmar la arquitectura MoE, el número de parámetros activos y la cuantización en `UNION.json` y `serve.sh`.
- [ ] Ampliar el lote de pruebas y repetir las que quedaron truncadas antes de afirmar comportamiento general.
- [ ] Validar el arranque automático tras un reinicio completo de la VM.
- [ ] Renombrar los alias de la API si se adopta `isabel-new`.
- [ ] Rotar las claves de LiteLLM si el documento original ha circulado. No se incluyen en este informe.
