# Roadmap de Ejecución — EXP-05 — Física del Hardware (Prefill vs Decode, KV-Cache y Dense vs MoE)

> **Prioridad sugerida en la serie:** Muy alta (recomendado cerrar primero — benchmarks rápidos y muy visuales)  
> **Estado actual:** Cold Staging completado (`results/dry_run_report.json` presente). Pendiente de ejecución real en GPU (DGX Spark) y cierre de portafolio.  
> **Referencias:** [`STATUS.md`](STATUS.md) · [`spark-implementation-plan.md`](spark-implementation-plan.md)

## Checklist para salir de Cold Staging

- [ ] Sincronizar el repositorio al nodo DGX Spark usando la matriz de GGUFs cacheados (cero descargas).
- [ ] Ejecutar el benchmark en solitario con telemetría a 1 Hz: prefill vs decode, escalado de KV-cache (1k/8k/32k), FP16 vs Q8_0 y Dense vs MoE.
- [ ] Generar reporte y gráficas finales + `anomalies_top10` en `results/`.
- [ ] Actualizar `STATUS.md` y `README.md` con números y gráficas reales para portafolio.
- [ ] Añadir archivo `LICENSE` en la raíz.
