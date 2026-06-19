# Proyecto_IA
Este repositorio servirá para la evulación de la materia de IA. En él se encuentran los archivos necesarios para poder ejecutar la aplicación usando streamlit y un breve instructivo de como ejecutar la app.

#Estructura 

```bash
proyecto_seguro_actuarial/
|-- app.py
|-- requirements.txt
|-- README.md
|-- data/
| `-- seguro_auto_actuarial.csv
|-- notebooks/
| `-- 01_eda_modelado.ipynb
|-- assets/
   `-- imagenes_ejemplo_vehiculos/
```
# Instructivo para la ejecución de la applicación 
1. Descargar todo el repositorio de Github y descomprirlo donde se quiera correr
2. Abrimos la terminal "Anaconda PowerShell".
3. Nos situamos dentro de la carpeta donde se encuentre el proyecto con el comando cd:
```bash
cd ruta\del\proyecto
```
4. Abrimos el directorio para ver el nombre completo del archivo
```bash
dir  
``` 
5. Activamos el ambiente:
```bash
conda activate streamlit  
```
6. Instalamos los requirements
```bash
pip install -r requirements.txt
```
Nota: la imagen "aseguradora" debe de estar en la misma carpeta que la app
7.  Ejecutamos la aplicación
```bash
streamlit run app.py
```
# otros entregables
Este pryecto se entrea a la vez con un reporte en PDF y un breve video explicando las decisiones tomadas y los resultados obtenidos, así como una pequeña demostración del funcionamiento de la app
