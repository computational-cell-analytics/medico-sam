import os
import tempfile
import unittest

import numpy as np
import imageio.v3 as imageio


class TestEvaluation(unittest.TestCase):

    def test_iterative_prompting_continues_after_existing_results(self):
        from medico_sam.evaluation.evaluation import run_evaluation_for_iterative_prompting_per_semantic_class

        gt = np.zeros((16, 16), dtype="uint8")
        gt[:4], gt[8:] = 1, 2
        with tempfile.TemporaryDirectory() as tmp:
            gt_path = os.path.join(tmp, "gt.tif")
            imageio.imwrite(gt_path, gt)
            for name, class_id in (("a", 1), ("b", 2)):
                folder = os.path.join(tmp, "predictions", "iteration00", name)
                os.makedirs(folder)
                imageio.imwrite(os.path.join(folder, "gt.tif"), (gt == class_id).astype("uint8"))

            # The results of the first class exist after the first call.
            for class_map in ({"a": 1}, {"a": 1, "b": 2}):
                run_evaluation_for_iterative_prompting_per_semantic_class(
                    [gt_path], os.path.join(tmp, "predictions"), tmp, class_map
                )
            self.assertTrue(os.path.exists(os.path.join(tmp, "results", "b", "iterative_prompts_start_point.csv")))


if __name__ == "__main__":
    unittest.main()
