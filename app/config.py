from pydantic_settings import BaseSettings
from functools import lru_cache
import os


class Settings(BaseSettings):
    # API Security
    api_key: str = os.getenv("API_KEY", "change-me-in-production")
    api_key_header: str = "X-API-Key"

    # Model config
    model_name: str = "tf_efficientnetv2_s.in21k_ft_in1k"
    input_size: int = 200

    # Preprocessing stats (computed from BreaKHis training set)
    normalize_mean: list[float] = [0.80366808, 0.65288374, 0.77394469]
    normalize_std: list[float] = [0.0919319, 0.11947089, 0.09098431]

    # HuggingFace model repo
    hf_repo_id: str = "parfaitbotchi1/breast-cancer-efficientnetv2s"
    binary_model_filename: str = "best_model_2.pth"
    multiclass_model_filename: str = "best_model_1.pth"

    # Classes
    binary_classes: list[str] = ["Benign", "Malignant"]
    multiclass_classes: list[str] = [
        "Adenosis",
        "Fibroadenoma",
        "FEA",
        "LN",
        "MC",
        "PC",
        "PT",
        "TA",
    ]

    # Rate limiting
    rate_limit: str = "60/minute"

    class Config:
        env_file = ".env"
        env_file_encoding = "utf-8"


@lru_cache()
def get_settings() -> Settings:
    return Settings()
