from __future__ import annotations

import cv2
import numpy as np
from lime import lime_image
from skimage.segmentation import mark_boundaries


class YOLOExplainer:
    """
    Modulo XAI per la spiegabilità visiva (LIME/SHAP) delle rilevazioni YOLO.
    """

    def __init__(self, yolo_model):
        self.model = yolo_model
        self.explainer = lime_image.LimeImageExplainer()

    def _predict_pipeline(self, images: list[np.ndarray]) -> np.ndarray:
        """
        Wrapper per LIME che restituisce le probabilità della classe target per ogni permutazione d'immagine.
        """
        preds = []
        for img in images:
            # Assicura formato BGR per OpenCV/YOLO
            img_bgr = cv2.cvtColor(img.astype(np.uint8), cv2.COLOR_RGB2BGR)
            results = self.model(img_bgr, verbose=False)[0]

            # Inizializza vettore probabilità per le 80 classi COCO
            prob_vector = np.zeros(80, dtype=np.float32)
            if results.boxes is not None and len(results.boxes) > 0:
                for box in results.boxes:
                    cls_id = int(box.cls[0])
                    conf = float(box.conf[0])
                    if conf > prob_vector[cls_id]:
                        prob_vector[cls_id] = conf
            preds.append(prob_vector)
        return np.array(preds)

    def explain_detection(
        self,
        frame: np.ndarray,
        target_class_id: int,
        num_samples: int = 100,
        output_path: str | None = None,
    ) -> np.ndarray:
        """
        Genera e salva la spiegazione LIME evidenziando i superpixel
        che hanno determinato la rilevazione della classe target da parte di YOLO.
        """
        img_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

        explanation = self.explainer.explain_instance(
            img_rgb,
            classifier_fn=self._predict_pipeline,
            top_labels=1,
            hide_color=0,
            num_samples=num_samples,
        )

        temp, mask = explanation.get_image_and_mask(
            target_class_id,
            positive_only=True,
            num_features=5,
            hide_rest=False,
        )

        explained_img = mark_boundaries(temp / 255.0, mask)
        explained_bgr = cv2.cvtColor((explained_img * 255).astype(np.uint8), cv2.COLOR_RGB2BGR)

        if output_path:
            cv2.imwrite(output_path, explained_bgr)

        return explained_bgr