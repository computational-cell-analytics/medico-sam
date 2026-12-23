import os
import tempfile
import unittest

import numpy as np
import imageio.v3 as imageio

import torch

from micro_sam.util import get_sam_model


class TestSemanticSegmentation(unittest.TestCase):
    model_type = "vit_b_medical_imaging"

    def test_2d_on_cpu(self):
        from medico_sam.util import get_semantic_sam_model
        from medico_sam.evaluation.inference import run_semantic_segmentation

        model = get_semantic_sam_model(self.model_type, num_classes=3, ndim=2, device="cpu")
        with tempfile.TemporaryDirectory() as tmp:
            image_path = os.path.join(tmp, "image.tif")
            imageio.imwrite(image_path, np.random.randint(0, 255, (64, 64), dtype="uint8"))
            run_semantic_segmentation(model, [image_path], tmp, {"organ": 1})
            self.assertEqual(imageio.imread(os.path.join(tmp, "organ", "image.tif")).shape, (64, 64))

    def test_3d_uses_pretrained_decoder(self):
        from medico_sam.util import get_semantic_sam_model

        _, state = get_sam_model(self.model_type, device="cpu", return_state=True)
        decoder_state = state["decoder_state"]
        model = get_semantic_sam_model(self.model_type, num_classes=3, ndim=3, device="cpu")
        pretrained = {
            k: v for k, v in model.state_dict().items()
            if k in decoder_state and not k.startswith(("encoder", "out_conv"))
        }
        self.assertGreater(len(pretrained), 0)
        for name, weight in pretrained.items():
            self.assertTrue(torch.equal(weight, decoder_state[name]), name)


if __name__ == "__main__":
    unittest.main()
