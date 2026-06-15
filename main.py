from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn.functional as F
from facenet_pytorch import InceptionResnetV1, MTCNN
from PIL import Image, UnidentifiedImageError


SUPPORTED_IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
EmbeddingDatabase = Dict[str, List[torch.Tensor]]
RecognitionResult = Tuple[str, float, Dict[str, float]]


def load_model() -> Tuple[MTCNN, InceptionResnetV1, torch.device]:
    """Load MTCNN and pretrained FaceNet model in evaluation mode."""
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

    # MTCNN handles face detection, crop, and alignment before embedding.
    mtcnn = MTCNN(
        image_size=160,
        margin=0,
        keep_all=False,
        select_largest=False,
        selection_method="probability",
        post_process=True,
        device=device,
    )

    # Improved FaceNet: InceptionResnetV1 pretrained on VGGFace2.
    model = InceptionResnetV1(pretrained="vggface2").to(device)
    model.eval()

    # This project only extracts embeddings. It does not fine-tune the model.
    for parameter in model.parameters():
        parameter.requires_grad_(False)

    return mtcnn, model, device


def get_image_files(directory: Path) -> List[Path]:
    """Return supported image files in a directory, sorted by name."""
    if not directory.exists() or not directory.is_dir():
        return []

    return sorted(
        path
        for path in directory.iterdir()
        if path.is_file() and path.suffix.lower() in SUPPORTED_IMAGE_EXTENSIONS
    )


def get_face_embedding(
    image_path: Path,
    mtcnn: MTCNN,
    model: InceptionResnetV1,
    device: torch.device,
) -> Optional[torch.Tensor]:
    """Detect one face in an image and return its FaceNet embedding."""
    try:
        with Image.open(image_path) as image:
            image = image.convert("RGB")
            face_tensor = mtcnn(image)
    except FileNotFoundError:
        print(f"[Cảnh báo] Không tìm thấy ảnh: {image_path}")
        return None
    except UnidentifiedImageError:
        print(f"[Cảnh báo] Không đọc được file ảnh: {image_path}")
        return None
    except Exception as exc:
        print(f"[Cảnh báo] Lỗi khi xử lý ảnh {image_path}: {exc}")
        return None

    if face_tensor is None:
        print(f"[Cảnh báo] Không phát hiện khuôn mặt trong ảnh: {image_path}")
        return None

    face_tensor = face_tensor.unsqueeze(0).to(device)

    # no_grad ensures this is inference only: no loss, no backward, no optimizer.
    with torch.no_grad():
        embedding = model(face_tensor)
        embedding = F.normalize(embedding, p=2, dim=1)

    return embedding.squeeze(0).cpu()


def build_embedding_database(
    enroll_dir: Path,
    mtcnn: MTCNN,
    model: InceptionResnetV1,
    device: torch.device,
) -> EmbeddingDatabase:
    """Build an embedding database from dataset/enroll/<person_name> images."""
    if not enroll_dir.exists():
        raise ValueError(f"Folder enrollment không tồn tại: {enroll_dir}")
    if not enroll_dir.is_dir():
        raise ValueError(f"Đường dẫn enrollment không phải folder: {enroll_dir}")

    person_dirs = sorted(path for path in enroll_dir.iterdir() if path.is_dir())
    if not person_dirs:
        raise ValueError(
            f"Folder enrollment không có thư mục người nào: {enroll_dir}"
        )

    database: EmbeddingDatabase = {}

    for person_dir in person_dirs:
        label = person_dir.name
        image_paths = get_image_files(person_dir)

        if not image_paths:
            print(f"[Cảnh báo] Không có ảnh hợp lệ trong folder: {person_dir}")
            continue

        embeddings: List[torch.Tensor] = []
        print(f"Đang tạo embedding cho {label} ({len(image_paths)} ảnh)...")

        for image_path in image_paths:
            embedding = get_face_embedding(image_path, mtcnn, model, device)
            if embedding is not None:
                embeddings.append(embedding)

        if embeddings:
            database[label] = embeddings
            print(f"  -> Lưu {len(embeddings)} embedding cho {label}")
        else:
            print(f"[Cảnh báo] Không tạo được embedding hợp lệ cho: {label}")

    if not database:
        raise ValueError(
            "Không tạo được embedding database. "
            "Hãy kiểm tra dataset/enroll/ và ảnh khuôn mặt."
        )

    return database


def calculate_similarity(embedding1: torch.Tensor, embedding2: torch.Tensor) -> float:
    """Calculate cosine similarity between two face embeddings."""
    embedding1 = embedding1.float().view(1, -1)
    embedding2 = embedding2.float().view(1, -1)
    return F.cosine_similarity(embedding1, embedding2, dim=1).item()


def recognize_face(
    test_image_path: Path,
    database: EmbeddingDatabase,
    mtcnn: MTCNN,
    model: InceptionResnetV1,
    device: torch.device,
    threshold: float,
) -> Optional[RecognitionResult]:
    """Recognize the closest person for one test image."""
    test_embedding = get_face_embedding(test_image_path, mtcnn, model, device)
    if test_embedding is None:
        return None

    person_scores: Dict[str, float] = {}

    # For each person, compare with all sample images and keep the best score.
    for label, embeddings in database.items():
        sample_scores = [
            calculate_similarity(test_embedding, enroll_embedding)
            for enroll_embedding in embeddings
        ]
        person_scores[label] = max(sample_scores)

    best_label, best_score = max(person_scores.items(), key=lambda item: item[1])
    prediction = best_label if best_score >= threshold else "Unknown"

    return prediction, best_score, person_scores


def print_recognition_result(
    test_image_path: Path,
    result: RecognitionResult,
    threshold: float,
) -> None:
    """Print a readable result block for one test image."""
    prediction, best_score, person_scores = result

    print(f"Ảnh test: {test_image_path.name}")
    print()
    print("Similarity theo từng người:")
    for label, score in sorted(person_scores.items()):
        print(f"- {label}: {score:.2f}")

    print()
    print(f"Kết quả: {prediction}")
    print(f"Similarity cao nhất: {best_score:.2f}")
    print(f"Threshold: {threshold:.2f}")
    print("-" * 40)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Face recognition bằng MTCNN + InceptionResnetV1 pretrained "
            "trên VGGFace2. Chỉ tạo embedding database, không fine-tune."
        )
    )
    parser.add_argument(
        "--enroll-dir",
        type=Path,
        default=Path("dataset/enroll"),
        help="Folder chứa ảnh mẫu theo từng người. Mặc định: dataset/enroll",
    )
    parser.add_argument(
        "--test-dir",
        type=Path,
        default=Path("dataset/test"),
        help="Folder chứa ảnh cần nhận diện. Mặc định: dataset/test",
    )
    parser.add_argument(
        "--threshold",
        type=float,
        default=0.65,
        help="Ngưỡng cosine similarity để nhận diện. Mặc định: 0.65",
    )
    return parser.parse_args()


def validate_test_images(test_dir: Path) -> List[Path]:
    if not test_dir.exists():
        raise ValueError(f"Folder test không tồn tại: {test_dir}")
    if not test_dir.is_dir():
        raise ValueError(f"Đường dẫn test không phải folder: {test_dir}")

    test_images = get_image_files(test_dir)
    if not test_images:
        raise ValueError(f"Folder test không có ảnh hợp lệ: {test_dir}")

    return test_images


def main() -> None:
    args = parse_args()

    if not -1.0 <= args.threshold <= 1.0:
        raise ValueError("Threshold phải nằm trong khoảng [-1.0, 1.0].")

    test_images = validate_test_images(args.test_dir)

    print("Đang load MTCNN và InceptionResnetV1 pretrained='vggface2'...")
    mtcnn, model, device = load_model()
    print(f"Thiết bị đang dùng: {device}")
    print()

    database = build_embedding_database(args.enroll_dir, mtcnn, model, device)
    print()
    print(f"Đã tạo embedding database cho {len(database)} người.")
    print("=" * 40)

    for test_image_path in test_images:
        result = recognize_face(
            test_image_path=test_image_path,
            database=database,
            mtcnn=mtcnn,
            model=model,
            device=device,
            threshold=args.threshold,
        )

        if result is None:
            print(f"Ảnh test: {test_image_path.name}")
            print("Kết quả: Không nhận diện được vì ảnh không có khuôn mặt.")
            print("-" * 40)
            continue

        print_recognition_result(test_image_path, result, args.threshold)


if __name__ == "__main__":
    try:
        main()
    except ValueError as exc:
        print(f"[Lỗi] {exc}", file=sys.stderr)
        sys.exit(1)
