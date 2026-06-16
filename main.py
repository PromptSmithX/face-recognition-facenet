from __future__ import annotations

import argparse
import math
import pickle
import sys
import unicodedata
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import torch
import torch.nn.functional as F
from facenet_pytorch import InceptionResnetV1, MTCNN
from PIL import Image


DEFAULT_DATABASE_PATH = Path("face_database.pkl")
EmbeddingDatabase = Dict[str, Any]
RecognitionResult = Tuple[str, float, Dict[str, float]]
FrameEmbeddingResult = Tuple[torch.Tensor, Optional[Tuple[int, int, int, int]], Optional[float]]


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


def create_empty_database() -> EmbeddingDatabase:
    return {"people": {}}


def load_embedding_database(database_path: Path) -> EmbeddingDatabase:
    """Load face embeddings from a pickle file, or return an empty database."""
    if not database_path.exists():
        return create_empty_database()

    try:
        with database_path.open("rb") as file:
            database = pickle.load(file)
    except Exception as exc:
        raise ValueError(f"Không đọc được database {database_path}: {exc}") from exc

    if not isinstance(database, dict) or not isinstance(database.get("people"), dict):
        raise ValueError(
            f"Database {database_path} không đúng format. "
            "Hãy xóa file này và enroll lại."
        )

    people: Dict[str, List[torch.Tensor]] = {}
    for name, embeddings in database["people"].items():
        if not isinstance(embeddings, list):
            continue

        cleaned_embeddings: List[torch.Tensor] = []
        for embedding in embeddings:
            tensor = torch.as_tensor(embedding).detach().cpu().float().view(-1)
            if tensor.numel() > 0:
                cleaned_embeddings.append(F.normalize(tensor.view(1, -1), p=2, dim=1).squeeze(0))

        if cleaned_embeddings:
            people[str(name)] = cleaned_embeddings

    return {"people": people}


def save_embedding_database(database: EmbeddingDatabase, database_path: Path) -> None:
    """Save face embeddings to a pickle file."""
    database_path.parent.mkdir(parents=True, exist_ok=True)
    with database_path.open("wb") as file:
        pickle.dump(database, file)


def calculate_similarity(embedding1: torch.Tensor, embedding2: torch.Tensor) -> float:
    """Calculate cosine similarity between two face embeddings."""
    embedding1 = embedding1.float().view(1, -1)
    embedding2 = embedding2.float().view(1, -1)
    return F.cosine_similarity(embedding1, embedding2, dim=1).item()


def normalize_for_opencv(text: str) -> str:
    """Convert Vietnamese labels to ASCII so cv2.putText can display them."""
    normalized = unicodedata.normalize("NFKD", text)
    ascii_text = normalized.encode("ascii", "ignore").decode("ascii").strip()
    return ascii_text or text


def get_best_face_box(
    image: Image.Image,
    mtcnn: MTCNN,
) -> Tuple[Optional[Tuple[int, int, int, int]], Optional[float]]:
    """Detect faces and return the box with the highest probability."""
    boxes, probabilities = mtcnn.detect(image)
    if boxes is None or probabilities is None or len(boxes) == 0:
        return None, None

    valid_indices = []
    for index, probability in enumerate(probabilities):
        if probability is None:
            continue
        probability_value = float(probability)
        if math.isfinite(probability_value):
            valid_indices.append(index)
    if not valid_indices:
        return None, None

    best_index = max(valid_indices, key=lambda index: float(probabilities[index]))
    left, top, right, bottom = boxes[best_index]
    width, height = image.size

    box = (
        max(0, int(left)),
        max(0, int(top)),
        min(width - 1, int(right)),
        min(height - 1, int(bottom)),
    )
    probability = float(probabilities[best_index])
    return box, probability


def get_face_embedding_from_frame(
    frame: Any,
    mtcnn: MTCNN,
    model: InceptionResnetV1,
    device: torch.device,
) -> Optional[FrameEmbeddingResult]:
    """Detect one face from a webcam frame and return its embedding."""
    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    image = Image.fromarray(rgb_frame)

    box, probability = get_best_face_box(image, mtcnn)
    if box is None:
        return None

    # MTCNN returns an aligned 160x160 face tensor ready for FaceNet.
    face_tensor = mtcnn(image)
    if face_tensor is None:
        return None

    face_tensor = face_tensor.unsqueeze(0).to(device)

    # no_grad ensures this is inference only: no loss, no backward, no optimizer.
    with torch.no_grad():
        embedding = model(face_tensor)
        embedding = F.normalize(embedding, p=2, dim=1)

    return embedding.squeeze(0).cpu(), box, probability


def match_embedding(
    test_embedding: torch.Tensor,
    database: EmbeddingDatabase,
    threshold: float,
) -> RecognitionResult:
    """Compare one embedding with every saved sample and return the best person."""
    people: Dict[str, List[torch.Tensor]] = database.get("people", {})
    person_scores: Dict[str, float] = {}

    for name, embeddings in people.items():
        if not embeddings:
            continue
        sample_scores = [
            calculate_similarity(test_embedding, saved_embedding)
            for saved_embedding in embeddings
        ]
        person_scores[name] = max(sample_scores)

    if not person_scores:
        return "Unknown", 0.0, {}

    best_name, best_score = max(person_scores.items(), key=lambda item: item[1])
    prediction = best_name if best_score >= threshold else "Unknown"
    return prediction, best_score, person_scores


def open_camera(camera_index: int) -> cv2.VideoCapture:
    camera = cv2.VideoCapture(camera_index)
    if not camera.isOpened():
        raise ValueError(
            f"Không mở được webcam index {camera_index}. "
            "Hãy kiểm tra camera hoặc thử --camera-index khác."
        )

    camera.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
    camera.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
    return camera


def draw_overlay(
    frame: Any,
    box: Optional[Tuple[int, int, int, int]],
    label: str,
    color: Tuple[int, int, int],
    status_line: str,
    control_line: str = "SPACE: capture | q: quit",
) -> None:
    """Draw face box, label, and instruction text on the webcam frame."""
    if box is not None:
        left, top, right, bottom = box
        cv2.rectangle(frame, (left, top), (right, bottom), color, 2)
        cv2.putText(
            frame,
            normalize_for_opencv(label),
            (left, max(25, top - 10)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            color,
            2,
            cv2.LINE_AA,
        )

    cv2.putText(
        frame,
        status_line,
        (20, 35),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.75,
        (255, 255, 255),
        2,
        cv2.LINE_AA,
    )
    if control_line:
        cv2.putText(
            frame,
            control_line,
            (20, 70),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.65,
            (255, 255, 255),
            2,
            cv2.LINE_AA,
        )


def enroll_from_webcam(
    name: str,
    samples: int,
    database_path: Path,
    mtcnn: MTCNN,
    model: InceptionResnetV1,
    device: torch.device,
    camera_index: int,
    replace: bool,
) -> None:
    """Capture face embeddings for one person from webcam."""
    name = name.strip()
    if not name:
        raise ValueError("Tên người enroll không được để trống.")
    if samples <= 0:
        raise ValueError("--samples phải lớn hơn 0.")

    database = load_embedding_database(database_path)
    people: Dict[str, List[torch.Tensor]] = database["people"]

    if replace:
        people[name] = []
    else:
        people.setdefault(name, [])

    captured_embeddings: List[torch.Tensor] = []
    camera = open_camera(camera_index)
    window_name = f"Enroll - {normalize_for_opencv(name)}"

    print(f"Đang enroll: {name}")
    print("Nhấn SPACE để chụp mẫu hợp lệ, nhấn q để thoát.")

    try:
        while len(captured_embeddings) < samples:
            ok, frame = camera.read()
            if not ok:
                raise ValueError("Không đọc được frame từ webcam.")

            result = get_face_embedding_from_frame(frame, mtcnn, model, device)
            if result is None:
                status = f"Captured {len(captured_embeddings)}/{samples} - no face"
                draw_overlay(frame, None, "", (0, 0, 255), status)
            else:
                _, box, probability = result
                status = (
                    f"Captured {len(captured_embeddings)}/{samples} - "
                    f"face {probability:.2f}"
                )
                draw_overlay(frame, box, "Face detected", (0, 255, 0), status)

            cv2.imshow(window_name, frame)
            key = cv2.waitKey(1) & 0xFF

            if key == ord("q"):
                break
            if key == 32:
                if result is None:
                    print("Không lưu mẫu: chưa phát hiện khuôn mặt.")
                    continue

                embedding, _, probability = result
                captured_embeddings.append(embedding)
                print(
                    f"Đã lưu mẫu {len(captured_embeddings)}/{samples} "
                    f"(face confidence: {probability:.2f})"
                )
    finally:
        camera.release()
        cv2.destroyAllWindows()

    if not captured_embeddings:
        raise ValueError("Chưa lưu mẫu nào. Database không thay đổi.")

    people[name].extend(captured_embeddings)
    save_embedding_database(database, database_path)

    print(f"Đã lưu {len(captured_embeddings)} embedding mới cho {name}.")
    print(f"Tổng số embedding của {name}: {len(people[name])}")
    print(f"Database: {database_path}")


def recognize_from_webcam(
    database: EmbeddingDatabase,
    threshold: float,
    mtcnn: MTCNN,
    model: InceptionResnetV1,
    device: torch.device,
    camera_index: int,
) -> None:
    """Recognize faces from webcam in realtime."""
    people: Dict[str, List[torch.Tensor]] = database.get("people", {})
    if not people:
        raise ValueError("Database đang rỗng. Hãy chạy lệnh enroll trước.")
    if not -1.0 <= threshold <= 1.0:
        raise ValueError("--threshold phải nằm trong khoảng [-1.0, 1.0].")

    camera = open_camera(camera_index)
    window_name = "Realtime Face Recognition"

    print("Đang nhận diện realtime. Nhấn q để thoát.")

    try:
        while True:
            ok, frame = camera.read()
            if not ok:
                raise ValueError("Không đọc được frame từ webcam.")

            result = get_face_embedding_from_frame(frame, mtcnn, model, device)
            if result is None:
                draw_overlay(
                    frame,
                    None,
                    "",
                    (0, 0, 255),
                    f"No face | threshold {threshold:.2f}",
                    "q: quit",
                )
            else:
                embedding, box, _ = result
                prediction, best_score, _ = match_embedding(
                    embedding,
                    database,
                    threshold,
                )

                color = (0, 255, 0) if prediction != "Unknown" else (0, 0, 255)
                label = f"{prediction} {best_score:.2f}"
                draw_overlay(
                    frame,
                    box,
                    label,
                    color,
                    f"Best: {normalize_for_opencv(prediction)} {best_score:.2f}",
                    "q: quit",
                )

            cv2.imshow(window_name, frame)
            key = cv2.waitKey(1) & 0xFF
            if key == ord("q"):
                break
    finally:
        camera.release()
        cv2.destroyAllWindows()


def list_database(database_path: Path) -> None:
    """Print all enrolled people and sample counts."""
    database = load_embedding_database(database_path)
    people: Dict[str, List[torch.Tensor]] = database.get("people", {})

    if not people:
        print(f"Database đang rỗng hoặc chưa tồn tại: {database_path}")
        print("Hãy enroll trước, ví dụ:")
        print('python main.py enroll --name "Huy Phan"')
        return

    print(f"Database: {database_path}")
    print("Danh sách người đã enroll:")
    for name, embeddings in sorted(people.items()):
        print(f"- {name}: {len(embeddings)} embedding")


def parse_args() -> argparse.Namespace:
    common_parser = argparse.ArgumentParser(add_help=False)
    common_parser.add_argument(
        "--database",
        type=Path,
        default=DEFAULT_DATABASE_PATH,
        help="File lưu embedding database. Mặc định: face_database.pkl",
    )

    parser = argparse.ArgumentParser(
        description=(
            "Realtime face recognition bằng MTCNN + InceptionResnetV1 "
            "pretrained trên VGGFace2. Chỉ tạo embedding database, không fine-tune."
        )
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    enroll_parser = subparsers.add_parser(
        "enroll",
        parents=[common_parser],
        help="Enroll một người bằng webcam.",
    )
    enroll_parser.add_argument(
        "--name",
        required=True,
        help='Tên người cần enroll, ví dụ: "Huy Phan".',
    )
    enroll_parser.add_argument(
        "--samples",
        type=int,
        default=5,
        help="Số mẫu khuôn mặt cần chụp. Mặc định: 5",
    )
    enroll_parser.add_argument(
        "--camera-index",
        type=int,
        default=0,
        help="Index webcam. Mặc định: 0",
    )
    enroll_parser.add_argument(
        "--replace",
        action="store_true",
        help="Xóa embedding cũ của tên này trước khi enroll lại.",
    )

    recognize_parser = subparsers.add_parser(
        "recognize",
        parents=[common_parser],
        help="Nhận diện realtime bằng webcam.",
    )
    recognize_parser.add_argument(
        "--threshold",
        type=float,
        default=0.65,
        help="Ngưỡng cosine similarity để nhận diện. Mặc định: 0.65",
    )
    recognize_parser.add_argument(
        "--camera-index",
        type=int,
        default=0,
        help="Index webcam. Mặc định: 0",
    )

    subparsers.add_parser(
        "list",
        parents=[common_parser],
        help="Liệt kê người đã enroll trong database.",
    )

    return parser.parse_args()


def main() -> None:
    args = parse_args()

    if args.command == "list":
        list_database(args.database)
        return

    print("Đang load MTCNN và InceptionResnetV1 pretrained='vggface2'...")
    mtcnn, model, device = load_model()
    print(f"Thiết bị đang dùng: {device}")

    if args.command == "enroll":
        enroll_from_webcam(
            name=args.name,
            samples=args.samples,
            database_path=args.database,
            mtcnn=mtcnn,
            model=model,
            device=device,
            camera_index=args.camera_index,
            replace=args.replace,
        )
        return

    if args.command == "recognize":
        database = load_embedding_database(args.database)
        recognize_from_webcam(
            database=database,
            threshold=args.threshold,
            mtcnn=mtcnn,
            model=model,
            device=device,
            camera_index=args.camera_index,
        )
        return

    raise ValueError(f"Lệnh không hỗ trợ: {args.command}")


if __name__ == "__main__":
    try:
        main()
    except ValueError as exc:
        print(f"[Lỗi] {exc}", file=sys.stderr)
        sys.exit(1)
