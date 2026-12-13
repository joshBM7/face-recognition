"""Interface graphique pour parcourir les photos et comparer les visages.

Lancement : python interface.py
Les comparaisons annotées sont enregistrées dans resultat_interface/.
"""
from itertools import combinations
from pathlib import Path
import tkinter as tk
from tkinter import filedialog, messagebox, ttk
from tkinter.scrolledtext import ScrolledText

import cv2
import numpy as np
from PIL import Image, ImageTk

from face_demo import (
    COSINE_THRESHOLD,
    L2_THRESHOLD,
    detect_face,
    download_models,
    draw,
    extract_features,
    match,
)


ROOT_DIR = Path(__file__).resolve().parent
THUMBNAIL_SIZE = (150, 120)
PREVIEW_SIZE = (760, 360)


class FaceComparisonApp:
    def __init__(self, root):
        self.root = root
        self.root.title("Comparaison de visages")
        self.root.geometry("1250x820")
        self.root.minsize(950, 650)

        self.photos_dir = ROOT_DIR / "photos"
        self.selection_vars = {}
        self.thumbnail_refs = []
        self.result_images = {}
        self.preview_ref = None

        self._build_ui()
        self.load_gallery()

    def _build_ui(self):
        main = ttk.PanedWindow(self.root, orient=tk.HORIZONTAL)
        main.pack(fill=tk.BOTH, expand=True, padx=10, pady=10)

        gallery = ttk.Frame(main, padding=8)
        results = ttk.Frame(main, padding=8)
        main.add(gallery, weight=1)
        main.add(results, weight=3)

        ttk.Label(gallery, text="Photos à comparer", font=("", 14, "bold")).pack(anchor=tk.W)
        self.folder_label = ttk.Label(gallery, text="", wraplength=320)
        self.folder_label.pack(anchor=tk.W, pady=(4, 8))

        folder_buttons = ttk.Frame(gallery)
        folder_buttons.pack(fill=tk.X, pady=(0, 6))
        ttk.Button(folder_buttons, text="Choisir un dossier", command=self.choose_folder).pack(
            side=tk.LEFT, padx=(0, 4)
        )
        ttk.Button(folder_buttons, text="Tout sélectionner", command=self.select_all).pack(
            side=tk.LEFT, padx=4
        )
        ttk.Button(folder_buttons, text="Tout désélectionner", command=self.clear_selection).pack(
            side=tk.LEFT, padx=4
        )

        gallery_canvas_frame = ttk.Frame(gallery)
        gallery_canvas_frame.pack(fill=tk.BOTH, expand=True)
        self.gallery_canvas = tk.Canvas(gallery_canvas_frame, highlightthickness=0)
        gallery_scrollbar = ttk.Scrollbar(
            gallery_canvas_frame, orient=tk.VERTICAL, command=self.gallery_canvas.yview
        )
        self.gallery_canvas.configure(yscrollcommand=gallery_scrollbar.set)
        gallery_scrollbar.pack(side=tk.RIGHT, fill=tk.Y)
        self.gallery_canvas.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        self.gallery_frame = ttk.Frame(self.gallery_canvas)
        self.gallery_window = self.gallery_canvas.create_window(
            (0, 0), window=self.gallery_frame, anchor=tk.NW
        )
        self.gallery_frame.bind("<Configure>", self._update_gallery_scrollregion)
        self.gallery_canvas.bind("<Configure>", self._resize_gallery)

        self.compare_button = ttk.Button(
            gallery, text="Comparer la sélection", command=self.compare_selected
        )
        self.compare_button.pack(fill=tk.X, pady=(8, 0))

        ttk.Label(results, text="Résultats", font=("", 14, "bold")).pack(anchor=tk.W)
        self.status_label = ttk.Label(results, text="Sélectionnez au moins deux photos.")
        self.status_label.pack(anchor=tk.W, pady=(4, 8))

        columns = ("photo1", "photo2", "cosine", "l2", "result")
        self.result_table = ttk.Treeview(results, columns=columns, show="headings", height=8)
        self.result_table.heading("photo1", text="Photo 1")
        self.result_table.heading("photo2", text="Photo 2")
        self.result_table.heading("cosine", text="Similarité cosinus")
        self.result_table.heading("l2", text="Distance L2")
        self.result_table.heading("result", text="Décision")
        self.result_table.column("photo1", width=125)
        self.result_table.column("photo2", width=125)
        self.result_table.column("cosine", width=130, anchor=tk.CENTER)
        self.result_table.column("l2", width=110, anchor=tk.CENTER)
        self.result_table.column("result", width=175, anchor=tk.CENTER)
        self.result_table.pack(fill=tk.X)
        self.result_table.bind("<<TreeviewSelect>>", self.show_selected_result)

        self.preview_label = ttk.Label(
            results, text="L’image annotée de la comparaison apparaîtra ici."
        )
        self.preview_label.pack(fill=tk.BOTH, expand=True, pady=8)

        ttk.Label(results, text="Journal des résultats").pack(anchor=tk.W)
        self.log = ScrolledText(results, height=12, state=tk.DISABLED, wrap=tk.WORD)
        self.log.pack(fill=tk.BOTH, expand=True, pady=(4, 0))

    def _update_gallery_scrollregion(self, _event=None):
        self.gallery_canvas.configure(scrollregion=self.gallery_canvas.bbox("all"))

    def _resize_gallery(self, event):
        self.gallery_canvas.itemconfigure(self.gallery_window, width=event.width)

    def _write_log(self, text):
        self.log.configure(state=tk.NORMAL)
        self.log.insert(tk.END, text + "\n")
        self.log.see(tk.END)
        self.log.configure(state=tk.DISABLED)

    def load_gallery(self):
        for widget in self.gallery_frame.winfo_children():
            widget.destroy()
        self.selection_vars.clear()
        self.thumbnail_refs.clear()
        self.folder_label.configure(text=str(self.photos_dir))

        image_paths = sorted(
            path
            for path in self.photos_dir.iterdir()
            if self.photos_dir.is_dir() and path.is_file()
            and path.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp"}
        ) if self.photos_dir.is_dir() else []

        if not image_paths:
            ttk.Label(
                self.gallery_frame,
                text="Aucune image trouvée dans ce dossier.",
                wraplength=280,
            ).pack(anchor=tk.W, padx=8, pady=8)
            return

        for path in image_paths:
            try:
                with Image.open(path) as image:
                    image.thumbnail(THUMBNAIL_SIZE)
                    thumbnail = ImageTk.PhotoImage(image.copy())
            except OSError as error:
                self._write_log(f"Impossible d’afficher {path.name} : {error}")
                continue

            var = tk.BooleanVar(value=False)
            self.selection_vars[path] = var
            self.thumbnail_refs.append(thumbnail)
            card = ttk.Frame(self.gallery_frame, padding=5, relief=tk.GROOVE)
            card.pack(fill=tk.X, padx=4, pady=4)
            ttk.Label(card, image=thumbnail).pack(side=tk.LEFT, padx=(0, 8))
            ttk.Checkbutton(card, text=path.name, variable=var).pack(side=tk.LEFT, anchor=tk.W)

    def choose_folder(self):
        folder = filedialog.askdirectory(
            title="Choisir le dossier contenant les images",
            initialdir=self.photos_dir if self.photos_dir.is_dir() else ROOT_DIR,
        )
        if folder:
            self.photos_dir = Path(folder)
            self.load_gallery()

    def select_all(self):
        for var in self.selection_vars.values():
            var.set(True)

    def clear_selection(self):
        for var in self.selection_vars.values():
            var.set(False)

    def compare_selected(self):
        selected = [path for path, var in self.selection_vars.items() if var.get()]
        if len(selected) < 2:
            messagebox.showinfo("Sélection incomplète", "Sélectionnez au moins deux images.")
            return

        pairs = list(combinations(selected, 2))
        self.compare_button.configure(state=tk.DISABLED)
        self.result_table.delete(*self.result_table.get_children())
        self.result_images.clear()
        self._write_log(
            f"\n{'=' * 60}\n"
            f"Comparaison de {len(selected)} images : {len(pairs)} paires\n"
            f"{'=' * 60}"
        )
        self.status_label.configure(text="Chargement des modèles...")
        self.root.update_idletasks()

        try:
            download_models(ROOT_DIR)
            detector = cv2.FaceDetectorYN.create(
                str(ROOT_DIR / "face_detection_yunet_2023mar.onnx"),
                "",
                (320, 320),
                0.9,
                0.3,
                5000,
            )
            recognizer = cv2.FaceRecognizerSF.create(
                str(ROOT_DIR / "face_recognition_sface_2021dec.onnx"), ""
            )
            analysis = {}
            for index, path in enumerate(selected, start=1):
                self.status_label.configure(
                    text=f"Analyse des images : {index}/{len(selected)} — {path.name}"
                )
                self.root.update_idletasks()
                image = cv2.imread(str(path))
                if image is None:
                    analysis[path] = (None, None, f"Impossible de lire l’image : {path}")
                    continue
                face = detect_face(detector, image)
                features = extract_features(recognizer, image, face) if face is not None else None
                analysis[path] = (image, (face, features) if face is not None else None, None)

            output_dir = ROOT_DIR / "resultat_interface"
            output_dir.mkdir(exist_ok=True)
            for index, (path1, path2) in enumerate(pairs, start=1):
                self.status_label.configure(
                    text=f"Comparaison : {index}/{len(pairs)} — {path1.name} / {path2.name}"
                )
                self.root.update_idletasks()
                image1, face_data1, error1 = analysis[path1]
                image2, face_data2, error2 = analysis[path2]

                if error1 or error2 or face_data1 is None or face_data2 is None:
                    error = error1 or error2
                    if error is None:
                        missing = path1.name if face_data1 is None else path2.name
                        error = f"Aucun visage détecté dans {missing}."
                    self._write_log(f"\n=== {path1.name} / {path2.name} ===\n{error}")
                    self.result_table.insert(
                        "",
                        tk.END,
                        values=(path1.name, path2.name, "—", "—", "Erreur"),
                    )
                    continue

                face1, features1 = face_data1
                face2, features2 = face_data2
                cosine, l2 = match(recognizer, features1, features2)
                same_person = cosine >= COSINE_THRESHOLD
                decision = "MÊME personne" if same_person else "Personnes DIFFÉRENTES"
                output_path = output_dir / f"{path1.stem}__vs__{path2.stem}.jpg"

                annotated1 = image1.copy()
                annotated2 = image2.copy()
                draw(annotated1, face1, f"score {face1[-1]:.2f}")
                draw(annotated2, face2, f"score {face2[-1]:.2f}")
                height = min(annotated1.shape[0], annotated2.shape[0])
                resized1 = cv2.resize(
                    annotated1,
                    (int(annotated1.shape[1] * height / annotated1.shape[0]), height),
                )
                resized2 = cv2.resize(
                    annotated2,
                    (int(annotated2.shape[1] * height / annotated2.shape[0]), height),
                )
                combined = np.hstack([resized1, resized2])
                if not cv2.imwrite(str(output_path), combined):
                    raise OSError(f"Impossible d’enregistrer l’image : {output_path}")

                self._write_log(
                    f"\n=== Comparaison avec {path1.name} et {path2.name} ===\n"
                    f"Taille de l’embedding : {features1.shape}\n"
                    f"Similarité cosinus : {cosine:.3f} (seuil {COSINE_THRESHOLD})\n"
                    f"Distance L2        : {l2:.3f} (seuil {L2_THRESHOLD})\n"
                    f"Résultat : {decision}\n"
                    f"Image annotée enregistrée : {output_path}"
                )
                row = self.result_table.insert(
                    "",
                    tk.END,
                    values=(path1.name, path2.name, f"{cosine:.3f}", f"{l2:.3f}", decision),
                )
                self.result_images[row] = output_path

            self.status_label.configure(
                text=f"Terminé : {len(pairs)} comparaisons. Images annotées dans {output_dir.name}/"
            )
            children = self.result_table.get_children()
            if children:
                self.result_table.selection_set(children[0])
                self.show_selected_result()
        except (cv2.error, OSError, RuntimeError) as error:
            self.status_label.configure(text="La comparaison a échoué.")
            messagebox.showerror("Erreur de comparaison", str(error))
            self._write_log(f"Erreur : {error}")
        finally:
            self.compare_button.configure(state=tk.NORMAL)

    def show_selected_result(self, _event=None):
        selection = self.result_table.selection()
        if not selection:
            return
        image_path = self.result_images.get(selection[0])
        if image_path is None:
            self.preview_label.configure(
                image="", text="Aucune image annotée pour cette comparaison."
            )
            self.preview_ref = None
            return
        with Image.open(image_path) as image:
            image.thumbnail(PREVIEW_SIZE)
            self.preview_ref = ImageTk.PhotoImage(image.copy())
        self.preview_label.configure(image=self.preview_ref, text="")


def main():
    root = tk.Tk()
    FaceComparisonApp(root)
    root.mainloop()


if __name__ == "__main__":
    main()
