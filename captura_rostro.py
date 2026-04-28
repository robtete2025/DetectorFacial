import cv2
import os
import imutils

# --- CONFIGURACIÓN DINÁMICA ---
# Ahora el programa te preguntará el nombre al iniciar
nombrePersona = input("Escribe el nombre de la persona que vas a capturar: ").strip()

# Configurar rutas dinámicas
dir_path = os.path.dirname(os.path.realpath(__file__))
dataPath = os.path.join(dir_path, 'data')
personPath = os.path.join(dataPath, nombrePersona)

# Crear la carpeta principal 'data' si no existe
if not os.path.exists(dataPath):
    os.makedirs(dataPath)

# Crear la carpeta específica de la persona si no existe
if not os.path.exists(personPath):
    print(f'Carpeta creada para: {nombrePersona}')
    os.makedirs(personPath)
else:
    print(f'La carpeta de {nombrePersona} ya existe. Se añadirán más fotos.')

# --- INICIAR CÁMARA Y CLASIFICADOR ---
cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)

# Verificamos que el archivo rostro.xml exista en la carpeta
xml_path = os.path.join(dir_path, "rostro.xml")
if not os.path.exists(xml_path):
    print(f"Error: No se encuentra el archivo {xml_path}")
    exit()

faceClassif = cv2.CascadeClassifier(xml_path)
count = 0

print(f"\n>>> Iniciando captura para: {nombrePersona}")
print(">>> Mira a la cámara y mueve ligeramente la cabeza. Se tomarán 300 fotos.")

while True:
    ret, frame = cap.read()
    if not ret: 
        break
    
    # Redimensionar para que el proceso sea más fluido
    frame = imutils.resize(frame, width=640)
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    auxFrame = frame.copy()

    # Detectar el rostro
    faces = faceClassif.detectMultiScale(gray, 1.3, 5)

    for (x, y, w, h) in faces:
        cv2.rectangle(frame, (x, y), (x+w, y+h), (0, 255, 0), 2)
        
        # Recortar y redimensionar el rostro
        rostro = auxFrame[y:y+h, x:x+w]
        rostro = cv2.resize(rostro, (150, 150), interpolation=cv2.INTER_CUBIC)
        # Convertir el recorte a gris para que el entrenamiento sea óptimo
        rostro_gris = cv2.cvtColor(rostro, cv2.COLOR_BGR2GRAY)
        
        # Guardar la foto
        cv2.imwrite(os.path.join(personPath, f'rostro_{count}.jpg'), rostro_gris)
        count += 1

    # Mostrar progreso en pantalla
    cv2.putText(frame, f"Fotos: {count}/300", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
    cv2.imshow('Capturando Rostros - SENATI', frame)

    # El proceso se detiene al llegar a 300 fotos o presionar 'q'
    if cv2.waitKey(1) & 0xFF == ord('q') or count >= 300:
        break

cap.release()
cv2.destroyAllWindows()

print(f"\n✅ PROCESO TERMINADO")
print(f"Se guardaron {count} fotos en: {personPath}")
print("RECUERDA: Ahora debes ejecutar 'entrenamiento.py' para actualizar el modelo.")