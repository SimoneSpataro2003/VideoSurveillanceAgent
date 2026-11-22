from __future__ import annotations

import cv2
import numpy as np


class YOLOExplainer:
    """
    Modulo XAI per la spiegabilità visiva (LIME) delle rilevazioni YOLO.
    """

    def __init__(self, yolo_model):
        self.model = yolo_model
        self._explainer = None  # Inizializzazione lazy per accelerare l'avvio dell'agente

    @property
    def explainer(self):
        if self._explainer is None:
            # Importa LIME solo alla prima richiesta di spiegazione
            from lime import lime_image
            self._explainer = lime_image.LimeImageExplainer()
        return self._explainer

    def _predict_pipeline(self, images: list[np.ndarray]) -> np.ndarray:
        """
        Wrapper per LIME che restituisce le probabilità della classe target per ogni permutazione d'immagine.
        """
        # Determina dinamicamente il numero di classi gestite dal modello
        num_classes = len(getattr(self.model, "names", [])) or 80

        preds = []
        for img in images:
            img_bgr = cv2.cvtColor(img.astype(np.uint8), cv2.COLOR_RGB2BGR)
            results = self.model(img_bgr, verbose=False)[0]

            prob_vector = np.zeros(max(num_classes, 100), dtype=np.float32)
            if results.boxes is not None and len(results.boxes) > 0:
                for box in results.boxes:
                    cls_id = int(box.cls[0])
                    conf = float(box.conf[0])
                    if cls_id < len(prob_vector) and conf > prob_vector[cls_id]:
                        prob_vector[cls_id] = conf
            preds.append(prob_vector)
        return np.array(preds)

    def explain_detection(
        self,
        frame: np.ndarray,
        target_class_id: int,
        num_samples: int = 50,
        output_path: str | None = None,
    ) -> np.ndarray:
        """
        Genera e salva la spiegazione LIME evidenziando i superpixel
        che hanno determinato la rilevazione della classe target.
        """
        if num_samples < 1:
            raise ValueError("num_samples must be at least 1")

        from skimage.segmentation import mark_boundaries

        img_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

        explanation = self.explainer.explain_instance(
            img_rgb,
            classifier_fn=self._predict_pipeline,
            labels=(target_class_id,),
            top_labels=None,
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
            if not cv2.imwrite(output_path, explained_bgr):
                raise OSError(f"Could not write LIME explanation to {output_path}")

        return explained_bgr