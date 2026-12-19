"""Step 6 (Part A) of DepthLens: convert Depth Anything V2 Small to Core ML.

Run it in the SEPARATE conversion environment (see README):
    .venv-coreml/bin/python src/convert_coreml.py           # float16 model
    .venv-coreml/bin/python src/convert_coreml.py --int8    # + 8-bit weights

Why a separate environment? coremltools 9.0 is tested with torch 2.7.0, while the
main .venv uses torch 2.16. The converter translates torch's traced operations one
by one, so a much newer torch can produce ops it does not know (or knows wrongly).
It also uses an older numpy (2.3.5): numpy 2.5 turned int(one_element_array), which
the converter does, from a warning into an error. See requirements-coreml.txt.

Output:
    models/DepthAnythingV2Small.mlpackage        (float16 weights)
    models/DepthAnythingV2Small_int8.mlpackage   (with --int8: 8-bit weights)

What the Core ML model looks like from Swift:
    input  "image": a 518x518 RGB image (CVPixelBuffer / CGImage), pixels 0..255
    output "depth": Float16 MLMultiArray, shape (1, 518, 518), relative depth (bigger = nearer)
"""

import argparse
import shutil
from pathlib import Path

import coremltools as ct
import coremltools.optimize.coreml as cto
import numpy as np
import torch
from transformers import AutoModelForDepthEstimation

MODEL_ID = "depth-anything/Depth-Anything-V2-Small-hf"
PROJECT_ROOT = Path(__file__).resolve().parent.parent
MODELS_DIR = PROJECT_ROOT / "models"
FP16_PATH = MODELS_DIR / "DepthAnythingV2Small.mlpackage"
INT8_PATH = MODELS_DIR / "DepthAnythingV2Small_int8.mlpackage"

# The backbone (DINOv2 ViT) splits the image into 14x14-pixel patches, so each side
# must be a multiple of 14. 518 = 37 * 14 is the size the model was trained at and
# the size the Hugging Face preprocessor resizes to.
INPUT_SIZE = 518

# ImageNet statistics, the same values as the model's preprocessor_config.json.
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)

# Core ML has one "feature level" per yearly OS release, shared by all Apple OSes:
# iOS26 == macOS26 == visionOS26. coremltools 9.0 has no "visionOS" names, so we use
# iOS26. The model then runs on visionOS 26+ (the app targets visionOS 27.3) and on
# macOS 26+ (needed to validate and benchmark it here on the Mac).
DEPLOYMENT_TARGET = ct.target.iOS26


class DepthWithNormalization(torch.nn.Module):
    """Takes plain RGB pixels (0..255) and does the model's preprocessing itself.

    Doing this inside the model means the app only has to hand over an image: no
    normalisation code in Swift that could silently use the wrong constants.
    (Core ML's own ImageType scale/bias cannot do it: it allows one scale for all
    channels, but ImageNet normalisation divides each channel by a different std.)
    """

    def __init__(self, model: torch.nn.Module):
        super().__init__()
        self.model = model
        # Buffers are constants saved with the model, shaped (1, 3, 1, 1) so they
        # broadcast over every pixel of each colour channel.
        self.register_buffer("mean", torch.tensor(IMAGENET_MEAN).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor(IMAGENET_STD).view(1, 3, 1, 1))

    def forward(self, image: torch.Tensor) -> torch.Tensor:
        pixels = image / 255.0                    # 0..255  ->  0..1
        pixels = (pixels - self.mean) / self.std  # ImageNet normalisation
        return self.model(pixel_values=pixels).predicted_depth  # (1, 518, 518)


def use_stored_position_embeddings(hf_model: torch.nn.Module) -> None:
    """Skip DINOv2's position-embedding resize, which is a no-op at 518x518.

    A ViT adds a learned "position embedding" to each patch so it knows where the
    patch sits in the image. This checkpoint stores 1 + 37*37 of them: exactly what a
    518x518 input needs. While tracing, transformers ALWAYS resizes them (bicubic) so
    the exported graph could accept other sizes, but coremltools 9.0 has no converter
    for bicubic upsampling ("upsample_bicubic2d not implemented"). Our input size is
    fixed, so we use the stored ones directly; the check below makes sure that is
    really equivalent (a 37x37 -> 37x37 "resize" changes nothing).
    """
    embeddings = hf_model.backbone.embeddings
    patches_per_side = INPUT_SIZE // embeddings.patch_embeddings.patch_size[0]
    stored = embeddings.position_embeddings.shape[1] - 1  # minus the class token
    if stored != patches_per_side**2:
        raise SystemExit(f"Position embeddings ({stored}) don't match a {INPUT_SIZE}px input.")
    embeddings.interpolate_pos_encoding = lambda emb, h, w: embeddings.position_embeddings


def convert_fp16() -> ct.models.MLModel:
    """Load the PyTorch model, trace it and convert it to a float16 ML Program."""
    print(f"Loading {MODEL_ID} ...")
    hf_model = AutoModelForDepthEstimation.from_pretrained(MODEL_ID).eval()
    use_stored_position_embeddings(hf_model)
    wrapped = DepthWithNormalization(hf_model).eval()

    # Tracing runs one example through the model and records every operation into
    # a fixed graph. Any image-sized tensor works; only the shape matters.
    example = torch.rand(1, 3, INPUT_SIZE, INPUT_SIZE) * 255.0
    print("Tracing ...")
    with torch.no_grad():
        traced = torch.jit.trace(wrapped, example)

    print("Converting to Core ML (ML Program, float16) ...")
    mlmodel = ct.convert(
        traced,
        convert_to="mlprogram",              # modern format, saved as .mlpackage
        inputs=[
            ct.ImageType(
                name="image",
                shape=(1, 3, INPUT_SIZE, INPUT_SIZE),  # fixed: lets Core ML plan memory
                color_layout=ct.colorlayout.RGB,       # and use the Neural Engine
                # scale=1, bias=0: the model receives raw 0..255 pixel values
            )
        ],
        outputs=[ct.TensorType(name="depth")],
        compute_precision=ct.precision.FLOAT16,  # 16-bit weights and maths
        minimum_deployment_target=DEPLOYMENT_TARGET,
    )
    add_metadata(mlmodel, weights="float16")
    return mlmodel


def compress_int8(mlmodel: ct.models.MLModel) -> ct.models.MLModel:
    """Store weights as 8-bit integers (one scale per output channel).

    Only the stored weights shrink; at run time they are expanded back to float16,
    so the maths is the same kind as before, just with slightly rounded weights.
    """
    print("Compressing weights to 8 bits ...")
    config = cto.OptimizationConfig(
        global_config=cto.OpLinearQuantizerConfig(
            mode="linear_symmetric", dtype="int8", granularity="per_channel"
        )
    )
    compressed = cto.linear_quantize_weights(mlmodel, config=config)
    add_metadata(compressed, weights="int8 (linear, per-channel)")
    return compressed


def add_metadata(mlmodel: ct.models.MLModel, weights: str) -> None:
    """Descriptions show up in Xcode's model viewer and in the generated Swift class."""
    mlmodel.short_description = (
        "Depth Anything V2 Small: relative depth from one RGB photo (bigger = nearer)."
    )
    mlmodel.license = "Apache-2.0 (Depth-Anything-V2-Small)"
    mlmodel.input_description["image"] = (
        f"RGB image, {INPUT_SIZE}x{INPUT_SIZE}. Normalisation happens inside the model."
    )
    mlmodel.output_description["depth"] = (
        f"Relative depth, shape (1, {INPUT_SIZE}, {INPUT_SIZE}). Not in metres."
    )
    mlmodel.user_defined_metadata.update(
        {
            "source_model": MODEL_ID,
            "input_size": str(INPUT_SIZE),
            "normalization_mean": ",".join(map(str, IMAGENET_MEAN)),
            "normalization_std": ",".join(map(str, IMAGENET_STD)),
            "weights": weights,
            "converted_with": f"coremltools {ct.__version__}, torch {torch.__version__}",
        }
    )


def folder_size_mb(path: Path) -> float:
    """An .mlpackage is a folder; add up the sizes of all files inside it."""
    return sum(f.stat().st_size for f in path.rglob("*") if f.is_file()) / 1e6


def save(mlmodel: ct.models.MLModel, path: Path) -> None:
    if path.exists():
        shutil.rmtree(path)  # .mlpackage is a folder; replace the old one cleanly
    mlmodel.save(str(path))
    print(f"Saved {path.relative_to(PROJECT_ROOT)} ({folder_size_mb(path):.1f} MB)")


def main() -> None:
    parser = argparse.ArgumentParser(description="Convert Depth Anything V2 Small to Core ML.")
    parser.add_argument("--int8", action="store_true", help="also save an 8-bit-weight version")
    args = parser.parse_args()

    MODELS_DIR.mkdir(exist_ok=True)
    np.random.seed(0)
    torch.manual_seed(0)

    mlmodel = convert_fp16()
    save(mlmodel, FP16_PATH)

    if args.int8:
        save(compress_int8(mlmodel), INT8_PATH)


if __name__ == "__main__":
    main()
