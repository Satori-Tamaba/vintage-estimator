from vintage_estimator.classifier import classify
from vintage_estimator.encoder import encode
from vintage_estimator.preprocessing import preprocess
from vintage_estimator.price_prediction import PRICE_K, PriceMethod, predict_price
from vintage_estimator.retriever import retrieve
from vintage_estimator.schemas import EstimationResult, Image


def estimate(image: Image, top_k: int = 5, *, price_method: PriceMethod = "median") -> EstimationResult:
    """Прогоняет картинку через весь пайплайн и собирает финальный результат."""
    processed = preprocess(image)
    embedding = encode(processed)

    classification = classify(embedding)
    # Цена считается по более широкому окружению, чем список в ответе:
    # медиана по PRICE_K соседям устойчивее. Если пользователь запросил
    # больше аналогов, уважаем его top_k.
    retrieved = retrieve(embedding, top_k=max(top_k, PRICE_K))
    similar_items = retrieved[:top_k]

    prediction = predict_price(classification, retrieved, method=price_method)

    return EstimationResult(
        item=classification.category,
        style=classification.style,
        price=prediction.price,
        price_range=prediction.price_range,
        similar_items=similar_items,
        style_group=classification.style_group,
        style_confidence=classification.style_confidence,
        style_candidates=classification.style_candidates,
    )
