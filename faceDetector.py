import cv2
import mediapipe as mp


def complete_face_mesh():
    mp_face_mesh = mp.solutions.face_mesh
    mp_drawing = mp.solutions.drawing_utils

    cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)

    with mp_face_mesh.FaceMesh(
        static_image_mode=False,
        max_num_faces=1,
        min_detection_confidence=0.5) as face_mesh:

        while True:
            ret, frame = cap.read()
            if not ret:
                break

            frame = cv2.flip(frame, 1)
            frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            results = face_mesh.process(frame_rgb)

            if results.multi_face_landmarks:
                for face_landmarks in results.multi_face_landmarks:
                    mp_drawing.draw_landmarks(
                        image=frame,
                        landmark_list=face_landmarks,
                        connections=mp_face_mesh.FACEMESH_TESSELATION,  # 👈 aquí el cambio
                        landmark_drawing_spec=mp_drawing.DrawingSpec(color=(0, 255, 255), thickness=1, circle_radius=1),
                        connection_drawing_spec=mp_drawing.DrawingSpec(color=(255, 0, 255), thickness=1)
                    )

            cv2.imshow("Frame", frame)
            if cv2.waitKey(1) & 0xFF == 27:
                break

    cap.release()
    cv2.destroyAllWindows()

def puntosEstrategicos():
 

    mp_face_mesh = mp.solutions.face_mesh

    # --- Grupos base (rasgos principales) ---
    FACE_OVAL = [10, 338, 297, 332, 284, 251, 389, 356, 454, 323, 361, 288,
                397, 365, 379, 378, 400, 377, 152, 148, 176, 149, 150, 136,
                172, 58, 132, 93, 234, 127, 162, 21, 54, 103, 67, 109]
    LEFT_EYE = [33, 133, 159, 145]
    RIGHT_EYE = [362, 263, 386, 374]
    LEFT_EYEBROW = [70, 63, 105, 66, 107]
    RIGHT_EYEBROW = [336, 296, 334, 293, 300]
    LIPS = [61, 291, 0, 17, 405, 321, 314, 308]
    NOSE = [1, 2, 98, 327, 168, 197, 5, 195, 4]

    # --- Puntos estratégicos adicionales ---
    # Puntos tomados de regiones útiles para analizar expresión o movimiento:
    STRATEGIC_POINTS = [
        9,   # centro de la frente
        94,  # pómulo izquierdo
        322, # pómulo derecho
        152, # mentón
        199, # debajo de la nariz
        10,  # parte superior del rostro
        234, # lado izquierdo del rostro
        454, # lado derecho del rostro
    ]

    # Unimos todos los puntos
    SELECTED_LANDMARKS = list(set(
        FACE_OVAL + LEFT_EYE + RIGHT_EYE +
        LEFT_EYEBROW + RIGHT_EYEBROW + LIPS +
        NOSE + STRATEGIC_POINTS
    ))

    # Inicializa la cámara y el modelo
    cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)

    with mp_face_mesh.FaceMesh(
        static_image_mode=False,
        max_num_faces=1,
        min_detection_confidence=0.5,
        min_tracking_confidence=0.5
    ) as face_mesh:
        while True:
            ret, frame = cap.read()
            if not ret:
                break

            frame = cv2.flip(frame, 1)
            frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            results = face_mesh.process(frame_rgb)

            if results.multi_face_landmarks:
                for face_landmarks in results.multi_face_landmarks:
                    h, w, _ = frame.shape
                    for i, landmark in enumerate(face_landmarks.landmark):
                        if i in SELECTED_LANDMARKS:
                            x, y = int(landmark.x * w), int(landmark.y * h)
                            # Colores diferentes para distinguir los puntos
                            color = (0, 255, 0)
                            if i in STRATEGIC_POINTS:
                                color = (0, 0, 255)  # rojo para los puntos clave estratégicos
                            cv2.circle(frame, (x, y), 2, color, -1)

            cv2.imshow("Puntos faciales estratégicos", frame)
            if cv2.waitKey(1) & 0xFF == 27:
                break

    cap.release()
    cv2.destroyAllWindows()

def face_and_body_detection():

    mp_drawing = mp.solutions.drawing_utils
    mp_face_mesh = mp.solutions.face_mesh
    mp_pose = mp.solutions.pose

    # Configuración de estilos
    face_drawing_spec = mp_drawing.DrawingSpec(thickness=1, circle_radius=1, color=(0,255,255))
    pose_drawing_spec = mp_drawing.DrawingSpec(thickness=2, circle_radius=3, color=(0,255,0))

    cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)

    with mp_face_mesh.FaceMesh(
        static_image_mode=False,
        max_num_faces=1,
        min_detection_confidence=0.5,
        min_tracking_confidence=0.5
    ) as face_mesh, mp_pose.Pose(
        static_image_mode=False,
        model_complexity=1,
        enable_segmentation=False,
        min_detection_confidence=0.5,
        min_tracking_confidence=0.5
    ) as pose:

        while True:
            ret, frame = cap.read()
            if not ret:
                break

            frame = cv2.flip(frame, 1)
            frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

            # Procesar rostro y cuerpo
            face_results = face_mesh.process(frame_rgb)
            pose_results = pose.process(frame_rgb)

            # --- Detección facial ---
            if face_results.multi_face_landmarks:
                for face_landmarks in face_results.multi_face_landmarks:
                        mp_drawing.draw_landmarks(
                            image=frame,
                            landmark_list=face_landmarks,
                            connections=mp_face_mesh.FACEMESH_CONTOURS,  # solo contornos
                            landmark_drawing_spec=face_drawing_spec,
                            connection_drawing_spec=face_drawing_spec
                        )

                # --- Detección corporal ---
                if pose_results.pose_landmarks:
                    mp_drawing.draw_landmarks(
                        image=frame,
                        landmark_list=pose_results.pose_landmarks,
                        connections=mp_pose.POSE_CONNECTIONS,
                        landmark_drawing_spec=pose_drawing_spec,
                        connection_drawing_spec=pose_drawing_spec
                    )

                cv2.imshow("Cara + Cuerpo (MediaPipe)", frame)
                if cv2.waitKey(1) & 0xFF == 27:
                    break

        cap.release()
        cv2.destroyAllWindows()



if __name__ == "__main__":
    print("faceDetector.py")


    #complete_face_mesh()
    #puntosEstrategicos()
    face_and_body_detection()
