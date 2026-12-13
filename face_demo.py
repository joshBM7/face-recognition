"""
Démo Face Recognition : détection -> extraction de caractéristiques -> matching
Basée sur la démonstration officielle OpenCV (modèles YuNet + SFace, opencv_zoo).

Installation :  pip install opencv-python numpy pillow
Usage        :  python face_demo.py image1.jpg image2.jpg
Interface    :  python interface.py
"""
import sys
import urllib.request
from pathlib import Path

import cv2
import numpy as np

BASE = "https://github.com/opencv/opencv_zoo/raw/main/models/"
MODELS = {
    "face_detection_yunet_2023mar.onnx": BASE + "face_detection_yunet/face_detection_yunet_2023mar.onnx",
    "face_recognition_sface_2021dec.onnx": BASE + "face_recognition_sface/face_recognition_sface_2021dec.onnx",
}
MODEL_SIZES = {
    "face_detection_yunet_2023mar.onnx": 232_589,
    "face_recognition_sface_2021dec.onnx": 38_696_353,
}

# Seuils recommandés par OpenCV pour SFace
COSINE_THRESHOLD = 0.363   # similarité cosinus : >= seuil -> même personne
L2_THRESHOLD = 1.128       # distance L2 normalisée : <= seuil -> même personne


def download_models(directory=Path(".")):
    for name, url in MODELS.items():
        path = Path(directory) / name
        if path.exists() and path.stat().st_size == MODEL_SIZES[name]:
            continue

        temporary_path = path.with_name(f"{path.name}.part")
        print(f"Téléchargement de {name} ...")
        try:
            urllib.request.urlretrieve(url, temporary_path)
            actual_size = temporary_path.stat().st_size
            expected_size = MODEL_SIZES[name]
            if actual_size != expected_size:
                raise RuntimeError(
                    f"Téléchargement incomplet pour {name} : "
                    f"{actual_size} octets reçus, {expected_size} attendus."
                )
            temporary_path.replace(path)
        finally:
            if temporary_path.exists():
                temporary_path.unlink()


def detect_face(detector, img):
    """ÉTAPE 1 - Détection : renvoie la meilleure boîte + 5 points clés (yeux, nez, bouche)."""
    h, w = img.shape[:2]
    detector.setInputSize((w, h))
    _, faces = detector.detect(img)
    if faces is None:
        return None
    return faces[0]  # chaque ligne : x, y, w, h, 10 coord. landmarks, score


def extract_features(recognizer, img, face):
    """ÉTAPE 2 - Extraction : alignement du visage puis embedding de 128 dimensions."""
    aligned = recognizer.alignCrop(img, face)
    return recognizer.feature(aligned)


def match(recognizer, f1, f2):
    """ÉTAPE 3 - Matching : comparaison des deux vecteurs de caractéristiques."""
    cos = recognizer.match(f1, f2, cv2.FaceRecognizerSF_FR_COSINE)
    l2 = recognizer.match(f1, f2, cv2.FaceRecognizerSF_FR_NORM_L2)
    return cos, l2


def draw(img, face, label):
    x, y, w, h = face[:4].astype(int)
    cv2.rectangle(img, (x, y), (x + w, y + h), (0, 255, 0), 2)
    for i in range(5):  # landmarks
        px, py = face[4 + 2 * i: 6 + 2 * i].astype(int)
        cv2.circle(img, (px, py), 3, (0, 0, 255), -1)
    cv2.putText(img, label, (x, max(y - 8, 15)), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)


def main():
    if len(sys.argv) != 3:
        sys.exit("Usage : python face_demo.py image1.jpg image2.jpg")
    download_models()

    detector = cv2.FaceDetectorYN.create("face_detection_yunet_2023mar.onnx", "", (320, 320), 0.9, 0.3, 5000)
    recognizer = cv2.FaceRecognizerSF.create("face_recognition_sface_2021dec.onnx", "")

    img1, img2 = cv2.imread(sys.argv[1]), cv2.imread(sys.argv[2])
    face1, face2 = detect_face(detector, img1), detect_face(detector, img2)
    if face1 is None or face2 is None:
        sys.exit("Aucun visage détecté dans l'une des images.")

    f1 = extract_features(recognizer, img1, face1)
    f2 = extract_features(recognizer, img2, face2)
    print(f"Taille de l'embedding : {f1.shape}")

    cos, l2 = match(recognizer, f1, f2)
    same = cos >= COSINE_THRESHOLD
    print(f"Similarité cosinus : {cos:.3f} (seuil {COSINE_THRESHOLD})")
    print(f"Distance L2        : {l2:.3f} (seuil {L2_THRESHOLD})")
    print("Résultat :", "MÊME personne" if same else "Personnes DIFFÉRENTES")

    draw(img1, face1, f"score {face1[-1]:.2f}")
    draw(img2, face2, f"score {face2[-1]:.2f}")
    h = min(img1.shape[0], img2.shape[0])
    resize = lambda im: cv2.resize(im, (int(im.shape[1] * h / im.shape[0]), h))
    cv2.imwrite("resultat.jpg", np.hstack([resize(img1), resize(img2)]))
    print("Image annotée enregistrée : resultat.jpg")


if __name__ == "__main__":
    main()
