from ultralytics import YOLO
import cv2

# Carrega modelo YOLO "nano" (bem leve)
model = YOLO("yolov8n.pt")

# Abre webcam (0 = webcam principal)
cap = cv2.VideoCapture(0)

while True:
    ret, frame = cap.read()
    if not ret:
        break

    # Faz a predição
    results = model(frame)

    # Desenha as caixas no frame
    annotated_frame = results[0].plot()

    # Mostra a janela
    cv2.imshow("Detecção de Pessoas", annotated_frame)

    # Pressione 'q' para sair
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
