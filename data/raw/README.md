# Datos reales

Coloca aquí la exportación de la Superintendencia Financiera (CSV o Excel). Esta carpeta está en `.gitignore`, así que los archivos pesados no se suben a GitHub.

**Cómo descargarla:** superfinanciera.gov.co → Estadísticas e informes → Estadísticas dinámicas (Power BI) → Tasas de interés → *Tasas y desembolsos por modalidad de crédito* → filtra crédito productivo y popular productivo → descarga en CSV o Excel.

Luego ejecuta `python src/run_pipeline.py`: el proyecto detecta el archivo automáticamente. Si tus columnas tienen otros nombres, ajusta `COLUMN_MAP` en `src/config.py`. El proyecto necesita estas columnas: fecha, entidad, región, tipo de persona, producto, rango de monto (SMLMV), monto, número de créditos y tasa.
