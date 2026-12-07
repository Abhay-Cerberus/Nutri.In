"""Top-k dish inference wrapper with low-confidence fallback for user disambiguation."""

from typing import Any, Dict, List, Optional, Sequence

from src.models.dataset import build_khana_transforms, load_rgb_image
from src.models.train_classifier import create_classifier_model


def format_topk_predictions(
    probabilities: Sequence[float],
    classes: Sequence[Dict[str, Any]],
    top_k: int = 3,
    confidence_threshold: float = 0.70,
) -> Dict[str, Any]:
    """Convert softmax probabilities into Top-K predictions and low-confidence flag."""
    if len(probabilities) != len(classes):
        raise ValueError(f"Probability length {len(probabilities)} != classes length {len(classes)}")
    if not classes:
        raise ValueError("classes must be non-empty")

    ranked = sorted(
        zip(probabilities, classes),
        key=lambda item: float(item[0]),
        reverse=True,
    )[:top_k]

    top_predictions = [
        {
            "dish_id": cls_meta["dish_id"],
            "khana_class": cls_meta.get("khana_class", cls_meta["dish_id"]),
            "portion_category": cls_meta.get("portion_category", ""),
            "probability": round(float(prob), 4),
        }
        for prob, cls_meta in ranked
    ]

    top1 = top_predictions[0]
    return {
        "top1_dish_id": top1["dish_id"],
        "confidence": top1["probability"],
        "confidence_threshold": confidence_threshold,
        "needs_user_confirmation": top1["probability"] < confidence_threshold,
        "top_k": top_predictions,
    }


class DishPredictor:
    """Loads a trained Stage 3 checkpoint and serves Top-3 predictions + confirmation flag."""

    def __init__(self, checkpoint_path: str, confidence_threshold: float = 0.70, device: Optional[str] = None) -> None:
        import torch

        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        ckpt = torch.load(checkpoint_path, map_location=self.device, weights_only=True)
        self.classes = ckpt["classes"]
        self.image_size = int(ckpt.get("image_size", 224))
        self.confidence_threshold = confidence_threshold
        self.transform = build_khana_transforms(self.image_size, is_train=False)

        self.model = create_classifier_model(ckpt["model_name"], num_classes=ckpt["num_classes"], pretrained=False)
        self.model.load_state_dict(ckpt["state_dict"])
        self.model.to(self.device).eval()

    def predict(self, image_path: str, top_k: int = 3) -> Dict[str, Any]:
        """Predict dish from an image path, returning Top-3 candidates and low-confidence flag."""
        import torch

        image = load_rgb_image(image_path)
        tensor = self.transform(image).unsqueeze(0).to(self.device)
        with torch.no_grad():
            logits = self.model(tensor)
            probs = torch.softmax(logits, dim=1).squeeze(0).cpu().tolist()
        return format_topk_predictions(probs, self.classes, top_k=top_k, confidence_threshold=self.confidence_threshold)

