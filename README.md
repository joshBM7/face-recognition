# Face Recognition : détection, extraction et matching

Projet de reconnaissance faciale en Python utilisant OpenCV YuNet et SFace. Il compare deux visages dans des images locales, puis fournit une interface graphique permettant de comparer plusieurs photos toutes ensemble.

Le système réalise trois opérations distinctes :

1. **Détection** du visage avec YuNet.
2. **Extraction** d'un vecteur de caractéristiques avec SFace.
3. **Comparaison** des deux vecteurs avec des mesures de similarité.

## Contenu du projet

| Fichier | Rôle |
|---|---|
| `face_demo.py` | Programme principal en ligne de commande pour comparer deux images. |
| `interface.py` | Interface graphique Tkinter pour parcourir un dossier, sélectionner plusieurs images et afficher toutes les paires comparées. |
| `get_photos.py` | Téléchargement de dix images LFW utilisées comme jeu de démonstration. |
| `face_detection_yunet_2023mar.onnx` | Modèle YuNet chargé pour détecter les visages. |
| `face_recognition_sface_2021dec.onnx` | Modèle SFace chargé pour transformer un visage aligné en représentation numérique. |
| `photos/` | Photos de démonstration. Chaque personne possède deux images nommées `personneN_a.jpg` et `personneN_b.jpg`. |
| `resultat_interface/` | Images produites par l'interface après comparaison. |
| `resultat.jpg` | Image annotée produite par `face_demo.py`. |
| `Face Recognition détection, extraction, matching.html` | Support de présentation au format HTML. |

## Installation

Créer et activer un environnement Python, puis installer les dépendances :

```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install opencv-python numpy pillow scikit-learn
```

Les dépendances se répartissent ainsi :

- `opencv-python` fournit le chargement des images, YuNet, SFace, le dessin et l'enregistrement.
- `numpy` permet de manipuler les tableaux de pixels et les vecteurs.
- `Pillow` affiche les miniatures et les aperçus dans l'interface Tkinter.
- `scikit-learn` sert uniquement au script `get_photos.py` pour récupérer le jeu de données LFW.
- `tkinter` fournit l'interface graphique sur Windows lorsqu'il est inclus avec Python.

Les modèles sont déjà présents dans le dossier du projet. `download_models()` peut néanmoins les retélécharger depuis le dépôt officiel `opencv/opencv_zoo` s'ils sont absents ou incomplets.

## Préparer les photos de démonstration

```powershell
python get_photos.py
```

Ce script utilise `fetch_lfw_people(min_faces_per_person=20, color=True, resize=1.5)`.

Il récupère les cinq premières identités du jeu LFW ayant au moins vingt photos disponibles, puis conserve les deux premières images de chacune. Les fichiers produits sont de la forme :

```text
photos/personne1_a.jpg
photos/personne1_b.jpg
...
photos/personne5_a.jpg
photos/personne5_b.jpg
```

Le nom `personne1` est uniquement un numéro de démonstration. Le jeu de données LFW fournit aussi le vrai nom de chaque personne, affiché dans la console.

## Comparer deux images en ligne de commande

```powershell
python face_demo.py photos/personne1_a.jpg photos/personne1_b.jpg
```

Sortie possible :

```text
Taille de l'embedding : (1, 128)
Similarité cosinus : 0.750 (seuil 0.363)
Distance L2        : 0.580 (seuil 1.128)
Résultat : MÊME personne
Image annotée enregistrée : resultat.jpg
```

Les valeurs exactes dépendent des images comparées.

## Utiliser l'interface graphique

```powershell
python interface.py
```

Depuis l'interface, l'utilisateur peut :

- choisir un dossier contenant les images ;
- sélectionner ou désélectionner toutes les photos ;
- lancer la comparaison des images cochées ;
- consulter les scores cosinus et L2 dans un tableau ;
- sélectionner une ligne pour afficher l'image annotée correspondante ;
- lire le journal détaillé des comparaisons.

Dossier utilisé au démarrage : `photos/`.

Le dossier `resultat_interface/` est créé automatiquement. Pour `N` photos sélectionnées, le programme génère toutes les combinaisons possibles sans répétition :

$$
C(N,2)=\frac{N(N-1)}{2}
$$

Par exemple, cinq photos produisent dix comparaisons. Les noms de fichiers ressemblent à `personne1_a__vs__personne2_b.jpg`.

## Pipeline technique

### 1. Chargement des modèles

`face_demo.py` importe les classes OpenCV suivantes :

- `cv2.FaceDetectorYN` pour YuNet ;
- `cv2.FaceRecognizerSF` pour SFace.

YuNet est créé avec les paramètres suivants :

```python
cv2.FaceDetectorYN.create(
    "face_detection_yunet_2023mar.onnx",
    "",
    (320, 320),
    0.9,
    0.3,
    5000,
)
```

- `(320, 320)` est la taille d'entrée interne initiale.
- `0.9` est le seuil de confiance des détections.
- `0.3` est le seuil de supression des détections qui se chevauchent.
- `5000` limite le nombre maximal de propositions conservées.

Juste avant chaque détection, `detector.setInputSize((largeur, hauteur))` adapte YuNet aux dimensions réelles de l'image courante.

### 2. Détection du visage

La fonction `detect_face()` appelle `detector.detect(img)`.

Pour chaque visage, YuNet renvoie une ligne contenant :

- les coordonnées `x`, `y`, `w`, `h` de la boîte englobante ;
- cinq points caractéristiques : les deux yeux, le nez, les deux coins de la bouche ;
- un score de confiance.

La fonction sélectionne le premier visage renvoyé : `faces[0]`. Cela suffit pour les photos de démonstration, qui contiennent principalement un seul visage au premier plan.

Les points caractéristiques sont ensuite utilisés pour aligner le visage : l'image est transformée afin que les yeux, le nez et la bouche prennent une position cohérente entre les différentes photos.

### 3. Extraction des caractéristiques

La fonction `extract_features()` utilise :

```python
aligned = recognizer.alignCrop(img, face)
features = recognizer.feature(aligned)
```

`alignCrop()` transforme l'image avec les cinq points YuNet pour obtenir un recadrage normalisé.

`feature()` passe ce recadrage dans le réseau SFace. Le résultat est un **embedding** : un vecteur numérique de 128 valeurs décrivant les caractéristiques du visage.

Un embedding n'est pas une photographie. Il représente des motifs appris pendant l'entraînement du modèle, indépendamment de l'échelle ou du positionnement approximatif du visage.

Dans le code, les deux embeddings sont comparés directement : il n'y a pas de base de données ou d'enregistrement préalable des personnes.

### 4. Matching par similarité cosinus

La similarité cosinus mesure l'orientation des deux vecteurs :

$$
\cos(\theta)=\frac{A \cdot B}{\lVert A\rVert \lVert B\rVert}
$$

Dans ce projet :

- `COSINE_THRESHOLD = 0.363` ;
- le score doit être supérieur ou égal à `0.363` pour décider **MÊME personne**.

Plus le score est proche de `1`, plus les représentations sont similaires.

Le modèle retourne une mesure dont les détails d'échelle peuvent varier selon l'implémentation. Le seuil recommandé par OpenCV est donc utilisé directement dans `cv2.FaceRecognizerSF_FR_COSINE`.

### 5. Distance L2 normalisée

Le projet calcule aussi :

$$
d(A,B)=\lVert A-B\rVert_2
$$

avec `cv2.FaceRecognizerSF_FR_NORM_L2`.

Pour cette mesure :

- `L2_THRESHOLD = 1.128` ;
- une distance inférieure ou égale à `1.128` correspond normalement à la même personne.

Contrairement à la similarité cosinus, une petite distance indique une forte similarité.

La décision finale du code utilise uniquement le cosinus :

```python
same_person = cosine >= COSINE_THRESHOLD
```

La distance L2 est affichée et enregistrée comme information complémentaire.

### 6. Affichage et sauvegarde

Après la détection, `draw()` ajoute :

- un rectangle autour du visage ;
- cinq points rouges sur les yeux, le nez et la bouche ;
- le score de détection sous forme de texte.

Pour `face_demo.py`, les deux images sont redimensionnées à une hauteur commune, juxtaposées avec `numpy.hstack()` et enregistrées dans `resultat.jpg`.

Pour l'interface, chaque paire génère une image dans `resultat_interface/` avec le même format. Le chemin de l'image est associé à la ligne correspondante dans le tableau Tkinter, ce qui permet ensuite son affichage dans le panneau de prévisualisation.

## Mécanisme interne de l'interface

### Galerie

Au démarrage, `FaceComparisonApp.load_gallery()` :

1. parcourt le dossier `photos/` ;
2. conserve les extensions `.jpg`, `.jpeg`, `.png` et `.bmp` ;
3. charge chaque image avec Pillow ;
4. crée une miniature de `150 x 120` pixels maximum ;
5. associe une case à cocher à chaque chemin de fichier.

Chaque chemin est mémorisé dans `selection_vars`. Les objets Pillow convertis en `PhotoImage` sont conservés dans `thumbnail_refs` pour éviter leur libération par Python avant l'affichage.

### Analyse

`compare_selected()` :

1. récupère les chemins sélectionnés ;
2. vérifie qu'au moins deux images sont présentes ;
3. construit toutes les paires avec `itertools.combinations` ;
4. charge les modèles ;
5. lit chaque image une seule fois ;
6. détecte son visage et calcule son embedding ;
7. compare uniquement les embeddings des différentes paires ;
8. sauvegarde les images annotées ;
9. remplit le tableau et le journal.

La phase d'analyse est séparée des comparaisons afin d'éviter de recalculer plusieurs fois chaque visage.

### Gestion des erreurs

Le code signale les situations suivantes :

- moins de deux images sélectionnées ;
- image illisible ;
- aucun visage détecté ;
- téléchargement incomplet d'un modèle ;
- modèle ou fichier inaccessible ;
- erreur OpenCV ou erreur d'écriture.

Pour une paire où un visage manque, aucun score n'est calculé. La ligne du tableau affiche `Erreur` au lieu de présenter une fausse correspondance.

## Formats des données

### Image OpenCV

OpenCV charge les images avec le format NumPy `BGR` : `hauteur x largeur x 3`.

Exemple d'une image de `640 x 480` pixels :

```text
shape = (480, 640, 3)
```

Pillow peut afficher ces mêmes images après conversion implicite lors de son chargement, mais le pipeline de détection reste exécuté par OpenCV.

### Visage détecté

Une détection contient quatre coordonnées géométriques, dix coordonnées de landmarks, puis un score :

```text
[x, y, largeur, hauteur, x_oeil_gauche, y_oeil_gauche,
 x_oeil_droit, y_oeil_droit, x_nez, y_nez,
 x_bouche_gauche, y_bouche_gauche, x_bouche_droite,
 y_bouche_droite, score]
```

### Embedding SFace

SFace produit un tableau NumPy à une dimension :

```text
(1, 128)
```

En pratique, ce tableau contient une ligne de 128 valeurs flottantes normalisées. Deux faces proches ont des vecteurs proches selon les mesures cosinus ou L2.

## Particularités du support de présentation

`Face Recognition détection, extraction, matching.html` contient une présentation interactive de six diapositives :

1. reconnaissance
2. une histoire simple
3. détection
4. extraction
5. matching
6. lancement

Le fichier est autonome visuellement dans la mesure où ses styles sont intégrés au document. Les ressources Google Fonts sont référencées dans le fichier HTML mais peuvent nécessiter une connexion Internet pour être chargées avec les polices originales.

## Limites

- La détection considère uniquement `faces[0]` : plusieurs personnes dans une image ne sont pas toutes analysées.
- Le code ne réalise pas d'identification dans une liste de noms, seulement une comparaison de deux visages.
- Il ne conserve pas d'enregistrements persistants d'utilisateurs.
- Les résultats sont sensibles à la luminosité, à l'occlusion, au flou, à la pose et à la qualité de l'image.
- Les seuils fixes peuvent produire des erreurs sur des visages peu représentatifs ou mal éclairés.
- Un score élevé indique une forte ressemblance selon le modèle, mais ne constitue pas une preuve absolue d'identité.
- Le système n'effectue pas de suivi biométrique en temps réel dans cette version.

## Erreurs fréquentes

### Aucun visage détecté

Vérifier que :

- le visage est visible ;
- l'image n'est pas trop sombre ou floue ;
- la personne regarde suffisamment dans la direction de l'appareil ;
- le seuil de détection de `0.9` n'est pas trop élevé pour le cas testé.

### Erreur d'import OpenCV

Réinstaller le package :

```powershell
python -m pip install --upgrade opencv-python
```

Puis vérifier que les modèles `.onnx` sont bien présents à la racine du projet.

### Interface vide

Vérifier que le dossier contient au moins une image aux extensions prises en charge : `.jpg`, `.jpeg`, `.png` ou `.bmp`.

## Résumé de présentation

Le projet permet de comparer deux visages en quatre grands temps :

1. **Détection** : YuNet localise le visage et ses cinq points caractéristiques.
2. **Alignement** : SFace recadre et normalise l'orientation du visage.
3. **Extraction** : SFace génère un embedding de 128 valeurs.
4. **Matching** : les embeddings sont comparés avec le cosinus et la distance L2, puis une décision est affichée.

C'est un système de **vérification de paire** : il répond à la question « ces deux images représentent-elles la même personne ? ». Ce n'est pas, dans l'état actuel, un système d'identification capable de rechercher directement un nom dans une base d'identités.
