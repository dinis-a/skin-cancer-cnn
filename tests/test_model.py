"""Basic sanity tests — mostly checking that models compile and produce
the right output shapes. Not comprehensive, just enough to make sure
I didn't break anything while refactoring.
"""

import sys
import unittest
from pathlib import Path

import torch
import numpy as np

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.model import (
    SkinLesionCNN, build_efficientnet, build_resnet50,
    build_model, count_parameters, _ConvBlock,
)
from src.utils import set_seed, get_device


class TestConvBlock(unittest.TestCase):
    def setUp(self):
        set_seed(42)

    def test_with_pool(self):
        block = _ConvBlock(3, 32, pool=True)
        out = block(torch.randn(4, 3, 224, 224))
        self.assertEqual(out.shape, (4, 32, 112, 112))

    def test_without_pool(self):
        block = _ConvBlock(3, 32, pool=False)
        out = block(torch.randn(4, 3, 224, 224))
        self.assertEqual(out.shape, (4, 32, 224, 224))


class TestCustomCNN(unittest.TestCase):
    def setUp(self):
        set_seed(42)
        self.model = SkinLesionCNN(num_classes=9, dropout_rate=0.4)

    def test_forward_shape(self):
        out = self.model(torch.randn(2, 3, 224, 224))
        self.assertEqual(out.shape, (2, 9))

    def test_features_shape(self):
        feats = self.model.extract_features(torch.randn(2, 3, 224, 224))
        self.assertEqual(feats.shape, (2, 512))

    def test_different_num_classes(self):
        m = SkinLesionCNN(num_classes=5)
        out = m(torch.randn(2, 3, 224, 224))
        self.assertEqual(out.shape, (2, 5))

    def test_gradients_flow(self):
        x = torch.randn(2, 3, 224, 224)
        loss = self.model(x).sum()
        loss.backward()
        for p in self.model.parameters():
            self.assertIsNotNone(p.grad)
            self.assertTrue(p.grad.abs().sum() > 0)


class TestTransferLearning(unittest.TestCase):
    def setUp(self):
        set_seed(42)

    def test_efficientnet_b0(self):
        m = build_efficientnet(num_classes=9, variant="efficientnet_b0", pretrained=False)
        out = m(torch.randn(2, 3, 224, 224))
        self.assertEqual(out.shape, (2, 9))

    def test_resnet50(self):
        m = build_resnet50(num_classes=9, pretrained=False)
        out = m(torch.randn(2, 3, 224, 224))
        self.assertEqual(out.shape, (2, 9))


class TestModelFactory(unittest.TestCase):
    def setUp(self):
        set_seed(42)

    def test_custom_cnn(self):
        m = build_model("custom_cnn", num_classes=9)
        self.assertIsInstance(m, SkinLesionCNN)
        self.assertEqual(m(torch.randn(2, 3, 224, 224)).shape, (2, 9))

    def test_efficientnet(self):
        m = build_model("efficientnet_b0", num_classes=9, pretrained=False)
        self.assertEqual(m(torch.randn(2, 3, 224, 224)).shape, (2, 9))

    def test_resnet50(self):
        m = build_model("resnet50", num_classes=9, pretrained=False)
        self.assertEqual(m(torch.randn(2, 3, 224, 224)).shape, (2, 9))

    def test_bad_arch_raises(self):
        with self.assertRaises(ValueError):
            build_model("not_a_real_architecture")


class TestParamCounting(unittest.TestCase):
    def test_has_params(self):
        m = SkinLesionCNN(num_classes=9)
        total, trainable = count_parameters(m)
        self.assertGreater(total, 100_000)
        self.assertEqual(total, trainable)  # no frozen layers in custom cnn


class TestUtils(unittest.TestCase):
    def test_seed_reproducible(self):
        set_seed(42)
        a = torch.randn(10)
        set_seed(42)
        b = torch.randn(10)
        self.assertTrue(torch.allclose(a, b))

    def test_get_device(self):
        d = get_device()
        self.assertIsInstance(d, torch.device)


if __name__ == "__main__":
    unittest.main()
