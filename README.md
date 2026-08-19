# Detector de barrenos

Aplicación web Flask que usa un modelo YOLO personalizado para detectar barrenos en imágenes
aéreas, corregir detecciones manualmente, exportar coordenadas y reentrenar el modelo con los
datos confirmados.

## Modelo incluido

El repositorio incluye `best.pt`, un modelo de detección con una sola clase: `barreno`.
El contenedor copia el modelo al volumen persistente únicamente cuando el volumen está vacío.
Los reinicios y reconstrucciones posteriores conservan el modelo y los datos aprendidos.

## Ejecución local con Docker

Requisitos: Docker Engine o Docker Desktop con Docker Compose.

```text
docker compose config
docker compose build
docker compose up -d
docker compose ps
```

Abre `http://127.0.0.1:5000`. El estado del servicio está disponible en
`http://127.0.0.1:5000/status`.

Para usar otro puerto local, copia `.env.example` como `.env` y cambia `ORIKA_HOST_PORT`.

## Resultados de referencia

Con confianza `0.15`, el modelo versionado produjo los siguientes resultados durante la
validación en CPU:

- `static/demo1.jpg`: 84 barrenos aceptados y 0 rechazados.
- `static/demo2.jpg`: 448 barrenos aceptados y 0 rechazados.

## Datos persistentes

El volumen `orika-data` conserva:

- `best.pt` y sus actualizaciones de entrenamiento;
- imágenes y etiquetas confirmadas en `nuevos_datos/`;
- artefactos de entrenamiento y configuración de Ultralytics.

No elimines el volumen si necesitas conservar esos datos. Para reemplazar deliberadamente el
modelo persistente por el `best.pt` del repositorio, haz primero una copia de seguridad.

## Producción

`docker-compose.prod.yml` ejecuta la aplicación sin publicar su puerto interno y añade un proxy
Nginx HTTPS aislado. La configuración actualmente validada usa
`https://178.238.226.71:8001` y monta el certificado IP de Let's Encrypt en modo solo lectura.

Consulta [DEPLOYMENT.md](DEPLOYMENT.md) para la arquitectura, requisitos y precauciones de
despliegue.
