"""The image each model returns names no weights repository of its own: mflux 0.25 keeps the last redirected one in a
class attribute, which every later image in the process would otherwise inherit. `@pytest.mark.mflux`.
"""

import importlib
import json

import pytest

pytestmark = pytest.mark.mflux

STOCK_REPO = (
    "mflux-community/z-image-turbo-mflux-q8"  # what a stock model loaded earlier leaves behind
)


def _flux1_model(tmp_path, monkeypatch):
    """A ``DFloatFlux1`` whose stock ``generate_image`` returns a real mflux image without running the loop."""
    import mlx.core as mx
    import PIL.Image
    from mflux.models.flux.variants.txt2img.flux import Flux1
    from mflux.utils.generated_image import GeneratedImage
    from tests.test_flux1_model import _fake_model

    def stock_generate(self, *, seed, prompt, num_inference_steps, guidance, **_kwargs):
        return GeneratedImage(
            image=PIL.Image.new("RGB", (64, 64)),
            model_config=self.model_config,
            seed=seed,
            prompt=prompt,
            steps=num_inference_steps,
            guidance=guidance,
            precision=mx.bfloat16,
            quantization=None,
            generation_time=0.0,
        )

    monkeypatch.setattr(Flux1, "generate_image", stock_generate)
    return _fake_model(tmp_path, monkeypatch)


def _model(family, tmp_path, monkeypatch):
    if family == "flux1":
        return _flux1_model(tmp_path, monkeypatch)
    # The other five run mflux's own loop over a tiny transformer.
    if family == "zimage":  # its stub VAE has no decoder
        import mlx.core as mx
        from mflux.models.z_image.variants.z_image import ZImage

        monkeypatch.setattr(ZImage, "_decode_latents", lambda self, **kw: mx.zeros((1, 3, 64, 64)))
    return importlib.import_module(f"tests._{family}_tiny").fake_model(tmp_path, monkeypatch)


@pytest.mark.parametrize("family", ["flux1", "zimage", "flux2", "qwen21", "ernie", "krea2"])
def test_an_image_does_not_name_the_repository_of_a_stock_model_loaded_earlier(
    family, tmp_path, monkeypatch
):
    # Bug caught: one model returning mflux's image as is, so its metadata names the repository of a stock quantised
    # model loaded earlier in the process (and mflux's --config-from-metadata would load that one); or the class
    # attribute cleared instead of the image's, so the stock model's own later images lose their repository.
    # mflux 0.24 has no such attribute; planting it there keeps the check live on both releases.
    from mflux.utils.generated_image import GeneratedImage

    model = _model(family, tmp_path, monkeypatch)
    monkeypatch.setattr(GeneratedImage, "weights_repo", STOCK_REPO, raising=False)
    image = model.generate_image(seed=1, prompt="a", num_inference_steps=1, height=64, width=64)
    assert isinstance(image, GeneratedImage)
    assert image.weights_repo is None
    assert GeneratedImage.weights_repo == STOCK_REPO
    image.save(tmp_path / "image.png", export_json_metadata=True)
    sidecars = list(tmp_path.glob("image*.json"))
    assert len(sidecars) == 1
    metadata = json.loads(sidecars[0].read_text())
    assert metadata["seed"] == 1
    assert "weights_repo" not in metadata
