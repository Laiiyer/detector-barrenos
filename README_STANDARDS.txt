Documento de Estándares y Seguimiento del Proyecto1. 

1.UI Responsive y NavbarComputadoras y Tablets: La interfaz se diseñó utilizando un sistema de grillas flexibles (grid-container) y contenedores adaptativos que garantizan una correcta visualización tanto en pantallas de escritorio como en dispositivos táctiles de tablets.  

Navbar: Se estructuró como una barra superior centralizada que organiza de forma clara las herramientas existentes (carga de archivos, control deslizante de IA, vistas, referencias, topografía y guardado) sin añadir módulos no solicitados.  

2. Estándares VisualesPaleta de colores: Se utiliza una base oscura (#0d0d0d y #1a1a1a) orientada a entornos de trabajo técnico/minero, combinada con acentos funcionales bien definidos (verde #27ae60 para guardados/barrenos, azul #3498db para referencias y elementos activos, y alertas en rojo/naranja).

Tipografía y Componentes: Se emplea tipografía limpia del sistema (Segoe UI, Roboto) con jerarquías claras, botones interactivos con transiciones de brillo al pasar el cursor y campos de entrada estandarizados con bordes y estados consistentes.  

3. Formularios e ImágenesFormularios: Todos los campos de entrada numérica y selectores de configuración cuentan con validación de tipos de datos en tiempo real y valores por defecto para prevenir errores de ejecución.

Sistema de Imágenes: Se estandarizó la carga mediante validación de extensiones permitidas (accept="image/*"), un indicador visual de carga animado (#loading) para evitar movimientos inesperados en la interfaz, y el manejo de imágenes de demostración integradas.  

4. Zoom y Movimiento (Mouse y Touch)Computadoras: Implementación de zoom mediante la rueda del ratón (wheel) enfocada al cursor y paneo/arrastre libre mediante clic sostenido sobre el visor de la imagen.  

Tablets y Celulares: Soporte completo de gestos táctiles (touchstart, touchmove, touchend) incluyendo zoom por pellizco (pinch-zoom) y desplazamiento táctil confinado exclusivamente al visor, permitiendo que el resto de la página mantenga su comportamiento normal.  

Escalabilidad Visual: Los elementos gráficos (marcos de barrenos y líneas de medición) ajustan su grosor y tamaño de fuente de forma inversa al nivel de zoom para garantizar legibilidad constante sin perderse fuera del visor.  

5. Rendimiento, Seguridad y Plan de SeguimientoRendimiento y Seguridad: Se validó la correcta carga de recursos estáticos, la ausencia de errores críticos en la consola del navegador y la correcta gestión de solicitudes asíncronas entre el frontend y el backend en Flask.

Plan de Seguimiento:Pendiente: Validación de despliegue final en entorno de producción.

En progreso: Integración completa de la UI con el flujo de re-entrenamiento del modelo de IA.Terminado: Interfaz responsive, zoom multiplataforma (mouse/touch), herramientas de medición P2P y estandarización visual.