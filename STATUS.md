# STATUS — EXP-05 (`workshop-05-fisica-del-hardware`)

Fecha: 2026-12-15. Estado: **pausado en Cold Staging parcial; NO ejecutado en DGX Spark; sin dry-run final.**

## Objetivo
Física del hardware: prefill vs decode, escalado de KV-cache 1k/8k/32k, cuantización KV FP16 vs Q8_0, y Dense vs MoE usando la matriz de GGUFs cacheados (cero descargas).

## Contenido preservado en este repo
- `README.md`, `spark-implementation-plan.md`, `config/matrix.json`
- `requirements.in`, `requirements.lock`
- `src/exp05_common.py`? (revisar módulos presentes): `src/exp05_prompts.py`, `src/exp05_telemetry.py`, `src/exp05_gguf.py`, `src/exp05_server.py`, `src/exp05_metrics.py`, `src/exp05_runner.py`
- Pendientes: tests/dry-run con mocks, `results/dry_run_report.json`, y arranque real en Spark.

## Decisiones pre-aprobadas
- Matriz de 4 GGUFs ya cacheados, cero descargas; correr en solitario, telemetría GPU a 1 Hz y `contended=true` si uso externo ≥ 10%.
- Puerto asignado: `127.0.0.1:8105` (`-np 1`, `-ngl 99`, `-fa 1`).

## Hallazgos críticos del entorno (Spark)
- **No existe `llama-bench`** en `~/llama.cpp/build/bin/` (solo `llama-server` y `llama-quantize`, y no se puede escribir fuera de `~/lab-ia-local/`). Plan adaptado a medir con `llama-server` (`/completion` `timings`) como vía primaria; soporte opcional de parser `llama-bench` si apareciera.
- **`~/models/gemma-4-26B-A4B-it-GGUF/gemma-4-26B-A4B-it-Q8_0.gguf` está truncado (394 MB)** → preflight debe marcar `model_unavailable` y el runner continuar con los modelos válidos (`qwen3-4b`, `gemma-3-4b Q8`, `Qwen3.5-9B Q4`).
- Spark sin Internet; wheelhouse offline listo en `~/lab-ia-local/wheelhouse`.
- No se levantó servidor; ningún puerto 8105 abierto.

## Próximos pasos
1. Correr tests mock del parser de timings/métricas, generador de prompts únicos y selección de `anomalies_top10` (exactamente 10).
2. Generar `results/dry_run_report.json` con evidencia de checks.
3. Sincronizar a Spark y ejecutar en solitario con telemetría 1 Hz.

## Actualización (cierre Cold Staging)

Cold Staging completado: scripts, datasets auditados, `requirements.lock` y `results/dry_run_report.json` presentes. Dry-run CPU/mock ejecutado; NO hubo ejecución real en Spark. Próximo paso: Hot Burst en `dgx-spark` cuando se retome.
