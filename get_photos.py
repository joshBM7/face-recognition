"""
Télécharge 10 photos de visages (5 personnes x 2 photos) depuis le jeu de données
public LFW (Labeled Faces in the Wild), via scikit-learn.

Installation :  pip install scikit-learn pillow
Usage        :  python get_photos.py
Résultat     :  dossier photos/ avec personne1_a.jpg, personne1_b.jpg, ...
"""
from pathlib import Path

import numpy as np
from PIL import Image
from sklearn.datasets import fetch_lfw_people

data = fetch_lfw_people(min_faces_per_person=20, color=True, resize=1.5)
out = Path("photos")
out.mkdir(exist_ok=True)

for n, label in enumerate(np.unique(data.target)[:5], start=1):
    idx = np.where(data.target == label)[0][:2]
    for suffix, i in zip("ab", idx):
        img = data.images[i]
        if img.max() <= 1.0:  # selon la version, les valeurs sont en 0-1 ou 0-255
            img = img * 255
        Image.fromarray(img.astype("uint8")).save(out / f"personne{n}_{suffix}.jpg")
    print(f"personne{n} : {data.target_names[label]}")

print("10 photos enregistrées dans photos/")
print("Exemple : python face_demo.py photos/personne1_a.jpg photos/personne1_b.jpg")
print("Interface graphique : python interface.py")
