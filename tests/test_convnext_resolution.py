import sys
import unittest
from unittest.mock import Mock, patch

import torch


class ConvNeXtResolutionTest(unittest.TestCase):
    @torch.inference_mode()
    def test_both_heads_restore_input_resolution(self):
        # Supply ConvNeXt features directly so the test needs no pretrained weights.
        encoder = torch.nn.Module()
        encoder.out_channels = [3, 128, 128, 256, 512, 1024]
        features = [
            torch.zeros(1, channels, size, size)
            for channels, size in zip(encoder.out_channels, [256, 64, 64, 32, 16, 8])
        ]
        encoder.forward = Mock(return_value=features)
        with patch.dict(sys.modules, {"dual_unet.models.encoders": Mock()}):
            from dual_unet.models.mtunet import model_convnext

            with patch.object(model_convnext, "get_encoder", return_value=encoder):
                model = model_convnext.DualUNet_ConvNext(classes_s=6, classes_c=1).eval()
        segmentation, centroids = model(features[0])

        self.assertEqual(segmentation.shape, (1, 6, 256, 256))
        self.assertEqual(centroids.shape, (1, 1, 256, 256))
