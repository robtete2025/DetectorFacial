import cv2
import os
from camera import getcamera

# --- CONFIGURACIÓN DE RUTAS DINÁMICAS ---
# Esto asegura que encuentre la carpeta 'data' aunque lo ejecutes desde carpetas diferentes
dir_path = os.path.dirname(os.path.realpath(__file__))
dataPath = os.path.join(dir_path, 'data')

if not os.path.exists(dataPath):
    print(f"Error: No se encuentra la carpeta 'data' en: {dataPath}")
    exit()

# Leer las carpetas de las personas (Percy, Robert, etc.)
imagePath = os.listdir(dataPath)
print('Lista de personas detectadas: ', imagePath)

# --- INICIALIZAR RECONOCEDOR Y CLASIFICADOR ---
face_recognizer = cv2.face.LBPHFaceRecognizer_create()

try:
    # Cargamos el modelo que entrenaste
    face_recognizer.read(os.path.join(dir_path, "modelo.xml"))
    
    # IMPORTANTE: Aquí corregimos a "rostro.xml" (sin la 's') como vimos en tus fotos
    faceClassif = cv2.CascadeClassifier(os.path.join(dir_path, "rostro.xml"))
    
    if faceClassif.empty():
        print("Error: No se pudo cargar rostro.xml. Verifica el nombre del archivo.")
        exit()
except Exception as e:
    print(f"Error al cargar los archivos: {e}")
    exit()

# --- CONFIGURACIÓN DE CÁMARA ---
camera = getcamera()
cap = cv2.VideoCapture(camera, cv2.CAP_DSHOW)

print("Iniciando detector... Presiona 'q' para salir.")

while True:
    ret, frame = cap.read()
    if not ret:
        break
        
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    auxFrame = gray.copy()
    
    # Detectar rostros
    faces = faceClassif.detectMultiScale(gray, 1.3, 5)
    
    for (x, y, w, h) in faces:
        rostro = auxFrame[y:y + h, x:x + w]
        rostro = cv2.resize(rostro, (150, 150), interpolation=cv2.INTER_CUBIC)
        
        # Predicción (La IA compara el rostro con el modelo)
        resul = face_recognizer.predict(rostro)
        print(f"ID: {resul[0]} | Confianza: {int(resul[1])} | Persona: {imagePath[resul[0]]}")
        
        # --- AJUSTE DE CONFIANZA ---
        # Si el valor de resul[1] es menor a 85, te reconocerá. 
        # Si sigue saliendo Desconocido, puedes subir este 85 a 90 o 95.
        if resul[1] < 120:
            nombre = imagePath[resul[0]]
            color = (0, 255, 0) # Verde para conocido
        else:
            nombre = 'Desconocido'
            color = (0, 0, 255) # Rojo para desconocido
            
        # Dibujar resultados en pantalla
        cv2.putText(frame, f'{nombre}', (x, y - 25), 2, 1, color, 2)
        cv2.rectangle(frame, (x, y), (x + w, y + h), color, 2)
            
    cv2.imshow('Reconociendo Rostros - SENATI', frame)
    
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()