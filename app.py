# ==============================================================================
# MOTOR DEL DETECTOR DE BARRENOS CON INTELIGENCIA ARTIFICIAL
# Este script levanta un servidor web local/nube y procesa las imágenes
# usando un modelo YOLOv8 personalizado, con capacidad de re-entrenamiento.
# ==============================================================================

# --- IMPORTACIÓN DE LIBRERÍAS ---
from flask import Flask, render_template, request, jsonify, Response # Framework para crear el servidor web y la API
from ultralytics import YOLO # Librería principal de Inteligencia Artificial (Redes Neuronales)
from PIL import Image # Para abrir y manipular las imágenes cargadas
import os # Para leer rutas de archivos en el sistema operativo
import time # Para medir tiempos y nombrar archivos por fecha
import glob # Para buscar archivos con patrones (ej. todos los .jpg)
import math # Para cálculos matemáticos (distancias, áreas)
import gc # Garbage Collector: para liberar memoria RAM y evitar cuelgues
import csv # Para generar el reporte final exportable
import io # Para manejar archivos de texto en la memoria RAM
import threading # Para ejecutar tareas en segundo plano sin congelar la app
import subprocess # Para ejecutar comandos en la terminal (ej. el entrenamiento)
import shutil # Para copiar, mover y borrar carpetas de forma segura
import sys

# --- ⚙️ CONFIGURACIÓN DEL SERVIDOR Y RUTAS ---
# Usamos rutas absolutas. Esto es vital para que no haya errores de "Archivo no encontrado" 
# cuando el proyecto se despliegue en un servidor de producción (como AWS EC2 o Linux).
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.abspath(os.getenv('ORIKA_DATA_DIR', BASE_DIR))
MODEL_PATH = os.path.abspath(os.getenv('ORIKA_MODEL_PATH', os.path.join(DATA_DIR, 'best.pt')))
FALLBACK_MODEL = os.getenv('ORIKA_FALLBACK_MODEL', 'yolov8n.pt')
SAVE_FOLDER = os.path.join(DATA_DIR, 'nuevos_datos') # Carpeta donde se guardan las correcciones
TEMP_PATH = os.path.join(DATA_DIR, 'temp.jpg')

# Inicialización de la aplicación web Flask
app = Flask(__name__, template_folder=BASE_DIR)
app.config['MAX_CONTENT_LENGTH'] = int(os.getenv('ORIKA_MAX_UPLOAD_MB', '50')) * 1024 * 1024
os.makedirs(DATA_DIR, exist_ok=True)
os.makedirs(SAVE_FOLDER, exist_ok=True) # Crea la carpeta de datos si no existe

# Variables globales para controlar el estado del sistema en la interfaz
ESTADO_IA = "Listo" 
IS_TRAINING = False  

# Variables para gestionar la carga del modelo en la Memoria RAM
modelo_cargado = None
ultimo_tiempo_modificacion = 0

# --- 📐 FILTROS INTELIGENTES DE VISIÓN COMPUTACIONAL ---
# Estos filtros ayudan a descartar detecciones basura que la IA pueda confundir con barrenos.
USAR_FILTROS = True       
MAX_RATIO = 3.0             # Evita detectar cosas alargadas (un barreno suele ser cuadrado/redondo)
MIN_AREA_PERC = 0.00001     # Tamaño mínimo permitido respecto al tamaño total de la imagen
MAX_AREA_PERC = 0.05        # Tamaño máximo permitido
USAR_FILTRO_SOCIAL = True   # Si está activo, asume que los barrenos están en grupos (mallas)
DISTANCIA_REL_VECINO = 0.15 # Distancia máxima para considerar que un barreno está "aislado" de la malla

def obtener_modelo():
    """
    Función crucial: Carga el "cerebro" de la IA en la memoria RAM.
    Además, revisa constantemente si el archivo 'best.pt' ha sido actualizado 
    por un re-entrenamiento. Si es así, lo recarga automáticamente.
    """
    global modelo_cargado, ultimo_tiempo_modificacion
    try: 
        if os.path.exists(MODEL_PATH):
            tiempo_actual = os.path.getmtime(MODEL_PATH)
        else:
            tiempo_actual = 0
    except OSError: tiempo_actual = 0
        
    # Si no hay modelo cargado, o si el archivo fue modificado recientemente (nuevo entrenamiento)
    if modelo_cargado is None or tiempo_actual > ultimo_tiempo_modificacion:
        if modelo_cargado is not None:
            del modelo_cargado # Borra el modelo viejo
            gc.collect()       # Libera la RAM forzosamente
        try:
            print(f"🔄 Cargando modelo personalizado: {MODEL_PATH}")
            modelo_cargado = YOLO(MODEL_PATH, task='detect')
            ultimo_tiempo_modificacion = tiempo_actual
            print("✅ IA Actualizada en RAM correctamente.")
        except Exception as e:
            # --- ALERTA VISIBLE EN EL SERVIDOR ---
            # Fallback de seguridad: Si falla el modelo minero, carga uno genérico temporal
            print(f"\n{'='*40}")
            print(f"⚠️  PELIGRO: FALLÓ LA CARGA DE BEST.PT")
            print(f"❌ Error: {e}")
            print(f"⚠️  USANDO YOLOV8N (NO DETECTARÁ BARRENOS)")
            print(f"{'='*40}\n")
            modelo_cargado = YOLO(FALLBACK_MODEL)
    return modelo_cargado

def calcular_hash_visual(image):
    """
    Crea una "huella digital" (hash) única de la imagen subida.
    Sirve para la 'Memoria Fotográfica': si el usuario sube una imagen que ya corrigió antes,
    el sistema la reconoce matemáticamente sin importar el nombre del archivo.
    """
    try:
        # Convierte a blanco y negro y la encoge muchísimo para comparar píxeles
        img = image.convert("L").resize((9, 8), Image.Resampling.LANCZOS)
        pixels = list(img.getdata())
        diff = [pixels[i] > pixels[i+1] for i in range(len(pixels)-1)]
        return hex(sum([2**i for i, v in enumerate(diff) if v]))
    except: return "error"

def calcular_distancia(p1, p2):
    """Fórmula matemática estándar (Pitágoras) para medir distancia entre dos barrenos"""
    return math.sqrt((p1['cx'] - p2['cx'])**2 + (p1['cy'] - p2['cy'])**2)

# --- 🚀 ENTRENAMIENTO RELÁMPAGO (ADAMW + OVERSAMPLING) ---
def entrenamiento_turbo():
    """
    Se ejecuta en segundo plano cuando el usuario guarda correcciones.
    Toma la imagen corregida, la multiplica (Oversampling) para forzar a la IA 
    a aprender el error, y entrena un modelo nuevo rápidamente.
    """
    global IS_TRAINING, ESTADO_IA
    
    if IS_TRAINING: return  # Evita que se lancen dos entrenamientos al mismo tiempo
    IS_TRAINING = True
    ESTADO_IA = "⚡ Entrenando rápido..."
    
    try:
        # Prepara una carpeta temporal exclusiva para este entrenamiento rápido
        dataset_dir = os.path.join(DATA_DIR, "dataset_fast")
        if os.path.exists(dataset_dir): shutil.rmtree(dataset_dir)
        os.makedirs(f"{dataset_dir}/train/images", exist_ok=True)
        os.makedirs(f"{dataset_dir}/train/labels", exist_ok=True)

        jpgs = glob.glob(f"{SAVE_FOLDER}/*.jpg")
        if len(jpgs) == 0: IS_TRAINING = False; return

        # Buscar la foto más reciente (la que el usuario acaba de corregir)
        jpgs.sort(key=os.path.getmtime, reverse=True)
        foto_mas_reciente = jpgs[0] if jpgs else None

        # Copia las fotos guardadas al dataset de entrenamiento
        for foto in jpgs:
            base = os.path.splitext(os.path.basename(foto))[0]
            txt = f"{SAVE_FOLDER}/{base}.txt"
            
            if os.path.exists(txt): 
                shutil.copy(foto, f"{dataset_dir}/train/images/")
                shutil.copy(txt, f"{dataset_dir}/train/labels/")
                
                # Oversampling x5: Clona 5 veces la imagen difícil para darle más peso al aprender
                if foto == foto_mas_reciente:
                    print(f"🧬 Oversampling a imagen rebelde: {base}")
                    for i in range(1, 6):
                        shutil.copy(foto, f"{dataset_dir}/train/images/{base}_clon{i}.jpg")
                        shutil.copy(txt, f"{dataset_dir}/train/labels/{base}_clon{i}.txt")
        
        # Crea el archivo de configuración YAML requerido por YOLO
        yaml_file = os.path.join(DATA_DIR, "fast_config.yaml")
        with open(yaml_file, "w") as f: 
            f.write(f"path: {os.path.abspath(dataset_dir)}\ntrain: train/images\nval: train/images\nnc: 1\nnames: ['barreno']")

        modelo_a_usar = MODEL_PATH if os.path.exists(MODEL_PATH) else FALLBACK_MODEL
        
        # Comando de entrenamiento optimizado (AdamW, bajo número de épocas para velocidad)
        comando = f'yolo task=detect mode=train data="{yaml_file}" model="{modelo_a_usar}" epochs=20 batch=4 imgsz=640 rect=True optimizer=AdamW lr0=0.001 cos_lr=True workers=0 project="{os.path.join(DATA_DIR, "runs/fast")}" name=modelo_turbo exist_ok=True'
        
        # Ejecuta el entrenamiento de manera silenciosa en la terminal
        subprocess.run(comando, shell=True, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL) 

        # Si el entrenamiento tuvo éxito, busca el nuevo "cerebro" y reemplaza al viejo
        nuevos_weights = glob.glob(f"{DATA_DIR}/runs/fast/modelo_turbo*/weights/best.pt")
        if nuevos_weights:
            nuevo_cerebro = max(nuevos_weights, key=os.path.getctime)
            time.sleep(0.5)
            # Crea un respaldo del modelo anterior por seguridad
            if os.path.exists(MODEL_PATH): shutil.copy(MODEL_PATH, os.path.join(BASE_DIR, "best_backup.pt"))
            shutil.copy(nuevo_cerebro, MODEL_PATH)
            ESTADO_IA = "✅ Listo"
            print("✨ Entrenamiento relámpago con AdamW finalizado.")
        
    except Exception as e:
        ESTADO_IA = "Error"
        print(f"❌ Error al entrenar: {e}")
    finally:
        # Limpieza obligatoria post-entrenamiento para no saturar el disco duro
        if os.path.exists(dataset_dir): shutil.rmtree(dataset_dir)
        gc.collect()
        IS_TRAINING = False

# ==============================================================================
# RUTAS DE LA API WEB (ENDPOINTS)
# ==============================================================================

@app.route('/')
def index(): 
    """Carga la interfaz gráfica (HTML) al entrar al servidor"""
    return render_template('index.html')

@app.route('/status') 
def status(): 
    """Permite que el front-end consulte en tiempo real si la IA está entrenando"""
    return jsonify({'estado': ESTADO_IA, 'entrenando': IS_TRAINING})

@app.route('/detect', methods=['POST'])
def detect():
    """
    Núcleo de la aplicación: Recibe la imagen desde el navegador web, 
    la pasa por la Inteligencia Artificial y devuelve las coordenadas de los barrenos.
    """
    gc.collect() # Limpiar RAM antes de procesar imagen pesada
    if 'image' not in request.files: return jsonify({'error': 'Falta imagen'}), 400
    file = request.files['image']
    conf = float(request.form.get('conf', 0.15)) # Nivel de confianza mínimo exigido
    
    try:
        img = Image.open(file).convert("RGB")
        w, h = img.size
        # Guardar temporal en ruta absoluta para que la IA la procese
        img.save(TEMP_PATH)
        
        # --- 🧠 1. MEMORIA FOTOGRÁFICA ---
        # Si la imagen ya fue procesada y corregida antes, carga la respuesta guardada
        # en lugar de gastar recursos de la IA intentando adivinar de nuevo.
        hash_actual = calcular_hash_visual(img)
        imagen_conocida = None
        
        for f in glob.glob(f"{SAVE_FOLDER}/*.jpg"):
            try:
                if hash_actual == calcular_hash_visual(Image.open(f)):
                    imagen_conocida = f; break
            except: continue

        aceptados, rechazados = [], []

        # Si encontró la memoria, procesa el archivo de texto con las coordenadas guardadas
        if imagen_conocida and os.path.exists(imagen_conocida.replace('.jpg', '.txt')):
            print("📸 IMAGEN CONOCIDA: Cargando memoria fotográfica.")
            with open(imagen_conocida.replace('.jpg', '.txt'), 'r') as f_txt:
                for linea in f_txt:
                    partes = linea.strip().split()
                    if len(partes) == 5:
                        _, cx_norm, cy_norm, w_norm, h_norm = map(float, partes)
                        # Revertir coordenadas normalizadas a píxeles reales
                        cw, ch = w_norm * w, h_norm * h
                        cx, cy = cx_norm * w, cy_norm * h
                        x1, y1 = cx - cw/2, cy - ch/2
                        aceptados.append({
                            'x': x1, 'y': y1, 'w': cw, 'h': ch, 'cx': cx, 'cy': cy, 
                            'conf': 1.0, 'motivo': 'Memoria', 'ok': True
                        })
            return jsonify({'boxes': aceptados, 'rejected': [], 'width': w, 'height': h})

        # --- 👁️ 2. SI ES NUEVA -> IA ---
        # Si la imagen es totalmente nueva, procede a la detección estándar con la Red Neuronal
        print("👁️ IMAGEN NUEVA: Usando IA para detectar.")
        area_t = w * h
        diag = math.sqrt(w**2 + h**2)
        u_min, u_max = area_t * MIN_AREA_PERC, area_t * MAX_AREA_PERC
        u_dist = diag * DISTANCIA_REL_VECINO

        modelo_actual = obtener_modelo()
        # imgsz=1024 le dice a la IA que use alta resolución para ver detalles pequeños en la mina
        results = modelo_actual(img, conf=conf, iou=0.45, imgsz=1024, max_det=3000)
        candidatos = []

        # Analizar cada barreno detectado por la IA
        for r in results:
            if not r.boxes: continue
            for box in r.boxes:
                b = box.xyxy[0].tolist() # Extrae coordenadas (x1, y1, x2, y2)
                x1, y1, x2, y2 = b[0], b[1], b[2], b[3]
                cw, ch = x2-x1, y2-y1
                area, ratio = cw*ch, max(cw,ch)/min(cw,ch) if min(cw,ch)>0 else 0
                motivo, valido = "", True

                # Aplicar los filtros físicos
                if USAR_FILTROS:
                    if area < u_min: motivo="Muy Pequeño"; valido=False
                    elif area > u_max: motivo="Muy Grande"; valido=False
                    elif ratio > MAX_RATIO: motivo="Alargado"; valido=False
                
                candidatos.append({'x':x1,'y':y1,'w':cw,'h':ch,'cx':x1+cw/2,'cy':y1+ch/2, 'conf':float(box.conf[0]), 'motivo':motivo, 'ok':valido})

        # Aplicar el "Filtro Social": Si un barreno está demasiado lejos de los demás, probablemente es un error
        validos = [c for c in candidatos if c['ok']]
        for c in candidatos:
            if not c['ok']: rechazados.append(c); continue
            if not USAR_FILTRO_SOCIAL or len(validos)<2: aceptados.append(c); continue
            
            # Mide distancia al barreno más cercano
            min_d = min([calcular_distancia(c, v) for v in validos if c!=v], default=float('inf'))
            if min_d > u_dist: 
                c['motivo']="AISLADO"
                rechazados.append(c)
            else: 
                aceptados.append(c)

        del img, results; gc.collect()
        return jsonify({'boxes': aceptados, 'rejected': rechazados, 'width': w, 'height': h})

    except Exception as e: 
        print(f"Error en detect: {e}")
        return jsonify({'error': str(e)}), 500

@app.route('/save', methods=['POST'])
def save_data():
    """
    Recibe las correcciones hechas a mano por el usuario (Human-in-the-Loop)
    y las guarda. Luego, dispara el entrenamiento relámpago de manera asíncrona.
    """
    try:
        data = request.json
        boxes = data.get('boxes', [])
        if not os.path.exists(TEMP_PATH): return jsonify({'error': 'No image'}), 400

        img = Image.open(TEMP_PATH)
        h_act = calcular_hash_visual(img)
        
        # Generar nombre único basado en la fecha para el dataset
        target_path = f"{SAVE_FOLDER}/train_{int(time.time())}.jpg"
        
        # Evitar duplicados si es una imagen que ya estaba en la memoria
        for f in glob.glob(f"{SAVE_FOLDER}/*.jpg"):
            try:
                if h_act == calcular_hash_visual(Image.open(f)): 
                    target_path = f; break
            except: continue
        
        img.save(target_path)
        w, h = img.size
        del img

        # Genera el archivo .txt en el formato normalizado que exige YOLO para entrenar
        with open(target_path.replace(".jpg", ".txt"), "w") as f:
            for b in boxes: f.write(f"0 {(b['x']+b['w']/2)/w} {(b['y']+b['h']/2)/h} {b['w']/w} {b['h']/h}\n")

        # Inicia el entrenamiento en un 'Hilo' (Thread) separado para no congelar la pantalla web del usuario
        hilo = threading.Thread(target=entrenamiento_turbo)
        hilo.daemon = True 
        hilo.start()

        return jsonify({'status': 'success', 'msg': 'Guardado. Re-entrenando IA súper rápido...'})
    except Exception as e: return jsonify({'error': str(e)}), 500

@app.route('/export', methods=['POST'])
def export_csv():
    """
    Traduce las coordenadas de los píxeles a coordenadas topográficas reales (escaladas)
    y genera el archivo CSV que descargarán los ingenieros.
    """
    try:
        data = request.json
        boxes = data.get('boxes', [])
        scale = float(data.get('scale', 1.0)) # Metros por píxel
        origin_mode = data.get('origin_mode', 'auto')
        custom_ox = data.get('custom_ox')
        custom_oy = data.get('custom_oy')
        
        si = io.StringIO(); cw = csv.writer(si)
        cw.writerow(['id','x','y','z','conf']) # Cabeceras del CSV topográfico
        
        ox, oy = 0, 0
        # Establecer el punto de origen (0,0) según la selección del usuario
        if boxes:
            if origin_mode == 'manual' and custom_ox is not None: ox, oy = custom_ox, custom_oy
            elif origin_mode == 'auto':
                # Busca el barreno más cercano a la esquina superior izquierda
                p = min(boxes, key=lambda b: math.sqrt(b['cx']**2 + b['cy']**2))
                ox, oy = p['cx'], p['cy']
            elif origin_mode == 'first': ox, oy = boxes[0]['cx'], boxes[0]['cy']

        # Aplica la escala métrica y escribe las filas
        for i, b in enumerate(boxes): cw.writerow([i+1, f"{(b['cx']-ox)*scale:.3f}", f"{(b['cy']-oy)*scale:.3f}", 0, f"{b.get('conf',0):.2f}"])
        
        # Envia el archivo en texto plano para su descarga en el navegador
        return Response(si.getvalue(), mimetype="text/csv", headers={"Content-disposition": "attachment; filename=barrenos.csv"})
    except: return jsonify({'error': 'Export failed'}), 500

if __name__ == '__main__':
    # --- CAMBIO CRÍTICO PARA SERVIDOR ---
    # host='0.0.0.0' permite que la aplicación acepte conexiones externas a través 
    # de internet o red local (fundamental para AWS EC2).
    # debug=False se desactiva para mayor estabilidad en producción.
    app.run(host='0.0.0.0', port=int(os.getenv('ORIKA_PORT', '5000')), debug=False, threaded=True)
