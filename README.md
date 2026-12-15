# EXP-05: Física del Hardware — Prefill vs. Decode, KV-Cache y Denso vs. MoE

Protocolo de Validación Experimental y Benchmarking de Rendimiento Físico en Inferencia Local

## 1. Ficha del Experimento

- **ID del Experimento:** EXP-05

- **Concepto Central:** Cuantificación empírica de los dos regímenes físicos fundamentales que rigen la inferencia de Grandes Modelos de Lenguaje (LLMs): la fase de prefill (delimitada por capacidad de cómputo vectorial o TFLOPS) y la fase de auto-regresión o decode (delimitada de forma estricta por el ancho de banda de memoria de la arquitectura). Evaluación del impacto cinemático del crecimiento lineal del KV-Cache bajo ventanas de contexto extensas y contrastación de la eficiencia de transferencia en arquitecturas densas frente a arquitecturas Mixture-of-Experts (MoE) en sistemas de memoria unificada de alta capacidad pero ancho de banda moderado.

- **Hardware Requerido Primario:** NVIDIA DGX Spark (128 GB de memoria unificada LPDDR5X / UMA compartida con ancho de banda nominal de 273 GB/s).

- **Hardware Opcional de Contraste:** Estación de trabajo secundaria con GPU discreta basada en VRAM de alta velocidad (ej. NVIDIA GTX 1650 con GDDR6 a 192 GB/s, RTX 3060 a 360 GB/s o arquitectura similar) para contrastar el fenómeno de saturación por falta de VRAM total frente al cuello de botella de ancho de banda puro.

## 2. Base Teórica y Modelo Matemático

El procesamiento de inferencia en modelos transformadores auto-regresivos no es una operación homogénea; se divide en dos fases con dinámicas de hardware diametralmente opuestas.

### Régimen 1 — Prefill (Procesamiento del Prompt)

El prefill ingesta y procesa todos los tokens del prompt de entrada en un único paso hacia adelante (forward pass).

- **Naturaleza Matemática:** Se compone primariamente de multiplicaciones matriz-matriz (GEMM).

- **Cuello de Botella:** Compute-Bound (limitado por TFLOPS). Dado que todas las proyecciones de atención y capas feed-forward se ejecutan en paralelo para N tokens, el factor de reutilización aritmética por byte transferido es alto.

- **Métrica Afectada:** Determina directamente el Time To First Token (TTFT).

### Régimen 2 — Decode (Generación de Respuesta)

El decode genera tokens subsiguientes de manera estrictamente secuencial, token por token.

- **Naturaleza Matemática:** Multiplicación matriz-vector (GEMV).

- **Cuello de Botella:** Memory Bandwidth-Bound (limitado por ancho de banda de memoria). Para predecir exactamente un token, el procesador debe cargar desde la memoria la totalidad de los parámetros activos del modelo hacia las unidades de cómputo.

### Techo Físico Teórico de Decode

La velocidad máxima teórica de decodificación no depende de los núcleos de cálculo, sino de la velocidad con que se pueden transferir los pesos desde la memoria:

Velocidad Máxima Teórica (tokens/s) ≈ Ancho de Banda de Memoria (GB/s) / Peso de Parámetros Activos en Memoria (GB)

Ejemplo de techo teórico en NVIDIA DGX Spark (273 GB/s de ancho de banda):

- **Modelo Denso 8B en Q4_K_M (~5.0 GB):** Techo = 273 / 5.0 ≈ 54.6 tok/s (la eficiencia real suele oscilar entre el 65% y el 80%, dando entre 35 y 43 tok/s).

- **Modelo Denso 32B en Q4_K_M (~19.0 GB):** Techo = 273 / 19.0 ≈ 14.3 tok/s.

- **Modelo Denso 70B en Q4_K_M (~40.0 GB):** Techo = 273 / 40.0 ≈ 6.8 tok/s (tasa real medida típica: 4.0 - 5.5 tok/s).

- **Modelo MoE ~30B totales / ~3B activos en Q4_K_M (~2.1 GB leídos por token):** Aunque ocupa ~18 GB de memoria residente total, solo lee 2.1 GB por paso generativo. Techo = 273 / 2.1 ≈ 130.0 tok/s.

### KV-Cache y Retención de Estado

El Key-Value Cache (KV-Cache) almacena los tensores de clave y valor calculados previamente para no re-computar la atención en cada token generado.

- Crece linealmente con el contexto: O(contexto × capas × cabezas × dimensión).

- En contextos largos (32.000 tokens), el tamaño del KV-cache compite por la memoria disponible y agrega un tráfico de lectura adicional por token generado, reduciendo el ancho de banda efectivo disponible para los pesos y deteriorando el throughput de decode.

## 3. Diseño Experimental

El experimento ejecuta una matriz cruzada de 3 modelos por 3 longitudes de contexto, fijando la generación en 256 tokens de salida.

### Matriz de Modelos (Cuantización Q4_K_M uniforme)

- **M1 — SLM Denso Pequeño:** 4B a 8B parámetros (ej. Qwen2.5-7B o Qwen1.5-4B). Peso activo: ~4.5 - 5.5 GB.

- **M2 — Denso Mediano/Grande:** 32B a 70B parámetros (ej. Qwen2.5-32B o Llama-3-70B si el hardware dispone de \>40 GB). Peso activo: ~19 GB o ~40 GB.

- **M3 — Arquitectura MoE:** ~30B totales con ~3B a 4B activos (ej. Qwen2-57B-A14B, Qwen2.5-30B-A3B o equivalente disponible en catálogo). Peso activo: ~2.5 - 3.5 GB.

### Matriz de Contextos

- C1: Prompt de 1.000 tokens (Representativo de chats directos o turnos cortos).

- C2: Prompt de 8.000 tokens (Representativo de análisis de documentos medianos).

- C3: Prompt de 32.000 tokens (Representativo de RAG masivo o repositorios de código).

- **Condición de Salida:** 256 tokens fijos en todas las ejecuciones.

### Experimento Secundario de Cuantización de KV-Cache

En la longitud de contexto de 32.000 tokens, ejecutar una prueba comparativa evaluando el KV-cache en precisión nativa FP16 versus cuantización Q8_0, midiendo el impacto en huella de memoria RAM y degradación de throughput.

### Métrica de Eficiencia de Ancho de Banda

Para cada combinación, se debe calcular la eficiencia de transferencia física:

Eficiencia de Ancho de Banda (%) = \[(Tokens/s Medido × GB Activos Leídos por Token) / Ancho de Banda Nominal del Hardware (GB/s)\] × 100

## 4. Prompt de Delegación al Agente de IA

Copie y delegue el siguiente bloque textual a su ejecutor automatizado (DeepSeek, ChatGPT Astra, Claude Opus o script de automatización):


```text
Eres un Ingeniero de Sistemas y Hardware especializado en benchmarking de Inteligencia Artificial. Tu objetivo es ejecutar rigurosamente el protocolo "EXP-05: Física del Hardware — Prefill vs Decode" sobre el hardware anfitrión.

INSTRUCCIONES DE EJECUCIÓN OBLIGATORIAS:

1. RECONOCIMIENTO DE HARDWARE Y ENTORNO:

\- Identifica y registra: Modelo exacto de CPU, GPU o SoC, tamaño total de RAM/VRAM instalada, tipo de bus de memoria y ancho de banda teórico nominal (ej. 273 GB/s para DGX Spark).

\- Documenta el framework de inferencia y su versión exacta (ej. llama.cpp b3600, Ollama 0.4.x, o vLLM 0.6.x).

2. CONTROL DE SESGO Y CALENTAMIENTO (WARM-UP):

\- Antes de registrar datos de cada modelo, ejecuta una pasada preliminar no contabilizada (100 tokens prompt, 50 salida) para asegurar que los pesos del modelo estén completamente cacheados en la memoria del sistema (VRAM/RAM) y no medir latencias de lectura desde SSD en el TTFT.

\- PREVENCIÓN DE PREFIX CACHING: Genera prompts con texto sintético aleatorio o entropía controlada en cada repetición para evitar que el motor reutilice el KV-Cache de corridas previas. El prefill debe medirse en frío computacional en cada ejecución.

\- VERIFICACIÓN DE OFF-LOADING: Registra explícitamente el porcentaje de capas cargadas en GPU. Si alguna capa se delega a CPU/swap en sistemas con GPU discreta, anota el suceso de inmediato.

3. MATRIZ DE MEDICIONES:

\- Evalúa tres modelos cuantizados a Q4_K_M:

* M1 (Denso Pequeño 4B-8B)

* M2 (Denso Mediano 32B o 70B)

* M3 (MoE con ~3B a 4B activos)

\- Para cada modelo, evalúa tres ventanas de contexto: 1.000, 8.000 y 32.000 tokens, fijando la salida en 256 tokens.

\- Realiza 3 repeticiones por cada nodo de la matriz y reporta la mediana y desviación estándar.

\- En el contexto de 32k tokens, corre una comparación adicional con KV-Cache en FP16 vs Q8_0.

4. VARIABLES A REPORTAR POR REPETICIÓN:

\- TTFT (ms)

\- Velocidad de Prefill (tokens/segundo)

\- Velocidad de Decode (tokens/segundo)

\- Memoria Residente Inicial y Memoria Pico Final (GB)

\- Incremento neto de memoria por KV-Cache (GB)

\- Eficiencia de Ancho de Banda (%) = [(tok/s decode * GB activos) / BW Nominal] * 100

5. FORMATO DE SALIDA:

\- Completa minuciosamente la Plantilla de Resultados del EXP-05.

\- Incluye una sección de análisis de discrepancias (si la eficiencia cae por debajo del 60%, explica a qué cuellos de botella obedece: overhead de atención, latencia de bus, contención de concurrencia).
```

## 5. Plantilla de Resultados

### Tabla Principal: Matriz de Rendimiento Hardware vs. Modelos

| Modelo | Tipo y GB Activos | Contexto (Tokens) | Memoria Base (GB) | Memoria Pico (GB) | Delta KV (GB) | TTFT (ms) | Prefill (tok/s) | Decode Medido (tok/s) | Techo Teórico (tok/s) | Eficiencia BW (%) |
|----|----|----|----|----|----|----|----|----|----|----|
| M1: Denso Pequeno (~7B) | Denso (~5.0 GB) | 1.000 |  |  |  |  |  |  | 54.6 |  |
| M1: Denso Pequeno (~7B) | Denso (~5.0 GB) | 8.000 |  |  |  |  |  |  | 54.6 |  |
| M1: Denso Pequeno (~7B) | Denso (~5.0 GB) | 32.000 |  |  |  |  |  |  | 54.6 |  |
| M2: Denso Mediano (~32B) | Denso (~19.0 GB) | 1.000 |  |  |  |  |  |  | 14.3 |  |
| M2: Denso Mediano (~32B) | Denso (~19.0 GB) | 8.000 |  |  |  |  |  |  | 14.3 |  |
| M2: Denso Mediano (~32B) | Denso (~19.0 GB) | 32.000 |  |  |  |  |  |  | 14.3 |  |
| M3: Modelo MoE (~30B Total) | MoE (~2.5 GB) | 1.000 |  |  |  |  |  |  | 109.2 |  |
| M3: Modelo MoE (~30B Total) | MoE (~2.5 GB) | 8.000 |  |  |  |  |  |  | 109.2 |  |
| M3: Modelo MoE (~30B Total) | MoE (~2.5 GB) | 32.000 |  |  |  |  |  |  | 109.2 |  |

### Sub-Tabla: Comparativa de Cuantización de KV-Cache (Contexto 32k Tokens)

| Modelo Evaluado | Precisión KV-Cache | Huella Memoria KV (GB) | Ahorro Memoria (%) | Velocidad Decode (tok/s) | Variación Velocidad (%) |
|----|----|----|----|----|----|
| M1 (~7B) | FP16 Nativo |  | Base |  | Base |
| M1 (~7B) | Q8_0 Cuantizado |  |  |  |  |
| M2 (~32B) | FP16 Nativo |  | Base |  | Base |
| M2 (~32B) | Q8_0 Cuantizado |  |  |  |  |
| M3 (MoE) | FP16 Nativo |  | Base |  | Base |
| M3 (MoE) | Q8_0 Cuantizado |  |  |  |  |

## 6. Checklist de Auditoría Humana y Guía de Lectura

Antes de validar las métricas reportadas por el agente de IA, aplique el siguiente procedimiento de control:

- **Trampa \#1 — Contaminación por Carga desde Almacenamiento (Cold Start):**\
  Si el TTFT reportado en la primera iteración es desproporcionadamente alto (ej. 10.000 a 15.000 ms) mientras que en la repetición 2 y 3 cae a valores reducidos (ej. 200 ms), el agente no implementó el warm-up. El tiempo de lectura secuencial desde disco NVMe fue integrado erróneamente en el tiempo de procesamiento de prefill.

- **Trampa \#2 — Falso Rendimiento por Prompt Cache (Prefix Caching):**\
  Si la velocidad de prefill en contextos de 8k o 32k alcanza valores anómalos (como \>5.000 tokens/s en hardware modesto), el motor de inferencia almacenó los tokens del prompt previo. El modelo no procesó la atención de nuevo; simplemente la leyó de memoria. Asegúrese de que el agente altere el contenido textual en cada corrida.

- **Trampa \#3 — OOM Silencioso y Degeneración por Offloading Parcial a CPU:**\
  En sistemas con límites de VRAM discretos (o al desbordar memoria en la Spark con contextos de 32k en modelos grandes), motores como llama.cpp envían silenciosamente capas a la CPU o memoria virtual compartida (swap de SO). La velocidad de decode caerá en picada (ej. de 15 tok/s a 0.8 tok/s). El agente debe auditar los logs del framework y confirmar que el 100% de los tensores residan en la memoria acelerada.

- **Trampa \#4 — Confusión de Parámetros Totales vs. Parámetros Activos:**\
  Verifique que el cálculo de eficiencia teórica para el modelo MoE use únicamente los gigabytes leídos correspondientes a los expertos activos por token (más las capas densas compartidas), y no el peso del archivo del modelo completo en disco.

## 7. Conclusiones Personales y Criterios de Selección Arquitectónica

Utilice las métricas consolidadas en este experimento para justificar decisiones de arquitectura de software e infraestructura:

1.  **RAG con Documentos Masivos vs. Agentes Conversacionales Interactivos:**\
    A la luz de los resultados de prefill y decode, ¿por qué un modelo MoE o un modelo denso mediano con KV-cache cuantizado en Q8_0 ofrece una viabilidad superior para pipelines RAG de 32k tokens en comparación con un modelo denso de 70B en plataformas de memoria unificada como la DGX Spark?

2.  **Impacto del Ancho de Banda de Memoria en la Experiencia de Usuario:**\
    Considerando el umbral de lectura humana promedio (~5 a 8 tokens por segundo), ¿en qué punto el costo de escalar a un modelo con mayor número de parámetros activos destruye la interactividad conversacional en hardware con ancho de banda restringido?

3.  **Decisión de Plataforma: VRAM Dedicada Reducida vs. Memoria Unificada Extensa:**\
    Si una GPU discreta con bus ancho (ej. 500 GB/s) supera a la DGX Spark en velocidad de decode para modelos de 8B, ¿cuál es el factor de compensación exacto que hace a la memoria unificada la única opción viable al escalar contextos a 32k o al requerir modelos con más de 30B de parámetros totales?
