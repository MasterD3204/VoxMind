# #!/usr/bin/env python3

# import json
# import os
# from typing import Any, Dict

# import onnx


# def add_meta_data(filename: str, meta_data: Dict[str, Any]):
#     """Add meta data to an ONNX model. It is changed in-place.

#     Args:
#       filename:
#         Filename of the ONNX model to be changed.
#       meta_data:
#         Key-value pairs.
#     """
#     model = onnx.load(filename)
#     for key, value in meta_data.items():
#         meta = model.metadata_props.add()
#         meta.key = key
#         meta.value = str(value)

#     onnx.save(model, filename)


# def load_config(model):
#     with open(f"{model}.json", "r", encoding="utf-8") as file:
#         config = json.load(file)
#     return config


# def generate_tokens(config):
#     id_map = config["phoneme_id_map"]
#     with open("tokens.txt", "w", encoding="utf-8") as f:
#         for s, i in id_map.items():
#             f.write(f"{s} {i[0]}\n")
#     print("Generated tokens.txt")


# def main():
#     filename = "ngochuyen.onnx"
#     config = load_config(filename)

#     print("generate tokens")
#     generate_tokens(config)

#     print("add model metadata")
#     meta_data = {
#         "model_type": "vits",
#         "comment": "piper",
#         "language": "Vietnamese",                          # Hardcode vì config không có key "language"
#         "voice": config["espeak"]["voice"],                # "vi" ✅
#         "has_espeak": 1,
#         "n_speakers": config["num_speakers"],              # 1 ✅
#         "sample_rate": config["audio"]["sample_rate"],     # 22050 ✅
#     }
#     print(meta_data)
#     add_meta_data(filename, meta_data)


# main()
import sherpa_onnx
import soundfile as sf

def main():
    # ====== Cấu hình model ======
    tts_config = sherpa_onnx.OfflineTtsConfig(
        model=sherpa_onnx.OfflineTtsModelConfig(
            vits=sherpa_onnx.OfflineTtsVitsModelConfig(
                model="./ngochuyen.onnx",       # Đường dẫn tới model ONNX
                tokens="./tokens.txt",           # File tokens đã generate
                data_dir="./espeak-ng-data",     # Thư mục espeak-ng-data
            ),
            provider="cpu",                      # Dùng "cuda" nếu có GPU
            num_threads=4,
        ),
    )

    # ====== Khởi tạo TTS engine ======
    tts = sherpa_onnx.OfflineTts(tts_config)

    # ====== Tạo audio ======
    text = "công ty cổ phần mi sa được thành lập vào ngày hai mươi ba tháng hai năm một nghìn chín trăm chín mươi tư bởi ông Lữ Thành Long và ông Nguyễn Xuân Hoàng."
    audio = tts.generate(
        text,
        sid=0,           # Speaker ID (0 vì model chỉ có 1 speaker)
        speed=0.7,       # Tốc độ nói (1.0 = bình thường)
    )

    # ====== Lưu file WAV ======
    output_file = "./output.wav"
    sf.write(output_file, audio.samples, samplerate=audio.sample_rate)
    print(f"✅ Đã lưu file: {output_file}")
    print(f"📊 Sample rate: {audio.sample_rate}")
    print(f"⏱️ Thời lượng: {len(audio.samples) / audio.sample_rate:.2f}s")


if __name__ == "__main__":
    main()