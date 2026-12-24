import time
import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks import python
from mediapipe.tasks.python import vision

MODEL_PATH = "pose_landmarker_lite.task"


def calcular_angulo(a, b, c):
    a = np.array(a)
    b = np.array(b)
    c = np.array(c)

    radianos = np.arctan2(c[1] - b[1], c[0] - b[0]) - np.arctan2(a[1] - b[1], a[0] - b[0])
    angulo = np.abs(radianos * 180.0 / np.pi)

    if angulo > 180.0:
        angulo = 360.0 - angulo

    return angulo


def desenhar_esqueleto(imagem_bgr, landmarks, conexoes):
    altura, largura, _ = imagem_bgr.shape

    # Desenha conexões (linhas)
    for conn in conexoes:
        p1 = landmarks[conn.start]
        p2 = landmarks[conn.end]
        x1, y1 = int(p1.x * largura), int(p1.y * altura)
        x2, y2 = int(p2.x * largura), int(p2.y * altura)
        cv2.line(imagem_bgr, (x1, y1), (x2, y2), (255, 255, 255), 2)

    # Desenha pontos e índices (0 a 32)
    for idx, lm in enumerate(landmarks):
        cx, cy = int(lm.x * largura), int(lm.y * altura)
        cv2.circle(imagem_bgr, (cx, cy), 4, (255, 0, 0), -1)
        cv2.putText(
            imagem_bgr,
            str(idx),
            (cx + 5, cy - 5),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.4,
            (0, 0, 0),
            1,
            cv2.LINE_AA,
        )


def main():
    base_options = python.BaseOptions(model_asset_path=MODEL_PATH)
    options = vision.PoseLandmarkerOptions(
        base_options=base_options,
        running_mode=vision.RunningMode.VIDEO,
        num_poses=1,
        min_pose_detection_confidence=0.5,
        min_pose_presence_confidence=0.5,
        min_tracking_confidence=0.5,
    )

    conexoes = vision.PoseLandmarksConnections.POSE_LANDMARKS

    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("Não foi possível acessar a câmera.")
        return

    tempo_inicial = time.monotonic()
    ultimo_timestamp_ms = -1

    with vision.PoseLandmarker.create_from_options(options) as landmarker:
        while True:
            ret, frame = cap.read()
            if not ret:
                print("Falha ao ler frame da câmera.")
                break

            frame = cv2.flip(frame, 1)
            altura, largura, _ = frame.shape

            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)

            timestamp_ms = int((time.monotonic() - tempo_inicial) * 1000)
            if timestamp_ms <= ultimo_timestamp_ms:
                timestamp_ms = ultimo_timestamp_ms + 1
            ultimo_timestamp_ms = timestamp_ms

            resultado = landmarker.detect_for_video(mp_image, timestamp_ms)

            if resultado.pose_landmarks:
                landmarks = resultado.pose_landmarks[0]
                desenhar_esqueleto(frame, landmarks, conexoes)

                # Ângulos dos cotovelos (12-14-16 direito, 11-13-15 esquerdo)
                try:
                    ombro_d = [landmarks[12].x * largura, landmarks[12].y * altura]
                    cotovelo_d = [landmarks[14].x * largura, landmarks[14].y * altura]
                    pulso_d = [landmarks[16].x * largura, landmarks[16].y * altura]
                    ang_d = calcular_angulo(ombro_d, cotovelo_d, pulso_d)
                    cv2.putText(
                        frame,
                        f"{int(ang_d)}°",
                        (int(cotovelo_d[0]) - 20, int(cotovelo_d[1]) - 20),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.7,
                        (0, 100, 255),
                        2,
                        cv2.LINE_AA,
                    )

                    ombro_e = [landmarks[11].x * largura, landmarks[11].y * altura]
                    cotovelo_e = [landmarks[13].x * largura, landmarks[13].y * altura]
                    pulso_e = [landmarks[15].x * largura, landmarks[15].y * altura]
                    ang_e = calcular_angulo(ombro_e, cotovelo_e, pulso_e)
                    cv2.putText(
                        frame,
                        f"{int(ang_e)}°",
                        (int(cotovelo_e[0]) - 20, int(cotovelo_e[1]) - 20),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.7,
                        (0, 100, 255),
                        2,
                        cv2.LINE_AA,
                    )
                except (IndexError, ZeroDivisionError):
                    pass

            cv2.imshow("MediaPipe Tasks - PoseLandmarker", frame)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()