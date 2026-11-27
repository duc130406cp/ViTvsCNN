import json
import tempfile
import unittest
from dataclasses import asdict
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from scripts.make_main_table import e0_rows
from src.attention import attention_rollout, mean_attention_distance
from src.data import make_splits, read_splits, write_splits
from src.deit import DistilledViT, HardDistillationLoss
from src.eval import test_run as evaluate_test_run
from src.experiment import Config, learning_rate, seed_everything
from src.models import Attention, ResNet18, ViT
from src.train import fit, train_epoch


class ProtocolTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)

    def test_split_manifest_is_fixed_balanced_and_nested(self):
        targets = np.tile(np.arange(10), 5000)
        splits = make_splits(targets)
        for indices, per_class in zip(splits.values(), (500, 450, 2250, 4500)):
            np.testing.assert_array_equal(np.bincount(targets[indices]), np.full(10, per_class))
            self.assertEqual(len(np.unique(indices)), len(indices))
        self.assertTrue(set(splits["train_010"]) < set(splits["train_050"]) < set(splits["train_100"]))
        self.assertFalse(np.intersect1d(splits["validation"], splits["train_100"]).size)
        with tempfile.TemporaryDirectory() as directory:
            manifest = Path(directory) / "splits.npz"
            write_splits(manifest, targets)
            for name, indices in read_splits(manifest, targets).items():
                np.testing.assert_array_equal(splits[name], indices)
            splits["train_010"][0] = splits["validation"][0]
            np.savez(manifest, **splits)
            with self.assertRaisesRegex(ValueError, "differs"):
                read_splits(manifest, targets)

    def test_attention_matches_pytorch(self):
        attention = Attention(192, 4).eval()
        reference = nn.MultiheadAttention(192, 4, batch_first=True).eval()
        with torch.no_grad():
            reference.in_proj_weight.copy_(attention.qkv.weight)
            reference.in_proj_bias.copy_(attention.qkv.bias)
            reference.out_proj.load_state_dict(attention.proj.state_dict())
        tokens = torch.randn(2, 65, 192)
        actual, weights = attention(tokens, return_attn=True)
        expected, expected_weights = reference(tokens, tokens, tokens, average_attn_weights=False)
        torch.testing.assert_close(actual, expected)
        torch.testing.assert_close(weights, expected_weights)
        self.assertTrue((torch.isfinite(weights) & (weights >= 0)).all())
        torch.testing.assert_close(weights.sum(-1), torch.ones(2, 4, 65))

    def test_model_shapes_parameter_counts_and_gradients(self):
        images = torch.randn(2, 3, 32, 32)
        labels = torch.tensor([0, 1])
        vit = ViT()
        logits, weights = vit(images, return_attn=True)
        self.assertEqual(len(weights), 6)
        self.assertTrue(all(weight.shape == (2, 4, 65, 65) for weight in weights))
        self.assertEqual(logits.shape, (2, 10))
        self.assertEqual(sum(parameter.numel() for parameter in vit.parameters()), 2_693_578)
        nn.functional.cross_entropy(logits, labels).backward()
        for parameter in (vit.patch_embed.weight, vit.blocks[0].attn.qkv.weight, vit.head.weight):
            self.assertTrue(torch.isfinite(parameter.grad).all())
            self.assertGreater(parameter.grad.abs().sum().item(), 0)
        cnn = ResNet18()
        self.assertEqual(sum(parameter.numel() for parameter in cnn.parameters()), 2_797_610)
        logits = cnn(images)
        self.assertEqual(logits.shape, (2, 10))
        nn.functional.cross_entropy(logits, labels).backward()
        self.assertTrue(torch.isfinite(cnn.stem[0].weight.grad).all())

    def test_identity_attention_keeps_cls_and_has_zero_patch_distance(self):
        layers = [torch.eye(5).expand(2, 4, 5, 5)] * 3
        torch.testing.assert_close(attention_rollout(layers), torch.zeros(2, 4))
        torch.testing.assert_close(mean_attention_distance(layers), torch.zeros(2, 3, 4))

    def test_distillation_updates_student_heads_only(self):
        images = torch.randn(2, 3, 32, 32)
        labels = torch.tensor([0, 1])
        teacher = ResNet18()
        student = DistilledViT()
        criterion = HardDistillationLoss(teacher).train()
        logits = student(images)
        self.assertTrue(all(head.shape == (2, 10) for head in logits))
        loss, cls_loss, dist_loss = criterion(logits, images, labels)
        torch.testing.assert_close(loss, (cls_loss + dist_loss) / 2)
        loss.backward()
        self.assertFalse(teacher.training)
        self.assertTrue(all(parameter.grad is None for parameter in teacher.parameters()))
        for head in (student.head, student.dist_head):
            self.assertTrue(torch.isfinite(head.weight.grad).all())
            self.assertGreater(head.weight.grad.abs().sum().item(), 0)
        with torch.no_grad():
            torch.testing.assert_close(student.predict_proba(images).sum(dim=-1), torch.ones(2))

    def test_resume_matches_uninterrupted_run(self):
        config = Config("pilot", "test", "vit", 2, 0.001, 0.05, batch_size=4, amp=False)
        metadata = {"commit": None, "run_id": "fixture", "config": asdict(config), "environment": {"amp": False}}
        device = torch.device("cpu")
        dataset = TensorDataset(torch.randn(12, 3, 4, 4), torch.arange(12).remainder(10))

        def run(directory, resume=False):
            seed_everything(0)
            train = DataLoader(dataset, batch_size=4, shuffle=True, generator=torch.Generator())
            validation = DataLoader(dataset, batch_size=4)
            fit(config, 0, device, train, validation, metadata.copy(), directory, resume)

        with tempfile.TemporaryDirectory() as directory:
            full = Path(directory) / "full"
            resumed = Path(directory) / "resumed"
            full.mkdir()
            resumed.mkdir()
            with patch("src.train.build_model", side_effect=lambda *_: nn.Sequential(nn.Flatten(), nn.Dropout(), nn.Linear(48, 10))):
                run(full)
                with patch("src.train.train_epoch", side_effect=lambda *args: train_epoch(*args) if not args[-2] else self._interrupt()):
                    with self.assertRaises(InterruptedError):
                        run(resumed)
                run(resumed, resume=True)
            expected = torch.load(full / "last.pt", weights_only=True)
            actual = torch.load(resumed / "last.pt", weights_only=True)
            torch.testing.assert_close(actual["model"], expected["model"], rtol=0, atol=0)
            metrics = json.loads((resumed / "validation.json").read_text())
            self.assertEqual(metrics["status"], "completed")
            self.assertFalse((resumed / "test.json").exists())
            with self.assertRaisesRegex(ValueError, "confirmation"):
                evaluate_test_run(resumed, Path(directory), device, 0)

    def test_distillation_config_and_token_weight_decay(self):
        from src.distill import DistillConfig, make_optimizer

        config = DistillConfig(**json.loads(Path("configs/vit_deit_e3.json").read_text(encoding="utf-8")))
        with self.assertRaises(ValueError):
            DistillConfig(**{**asdict(config), "teacher_fraction": 1.0})
        student = DistilledViT()
        decay, no_decay = make_optimizer(student, config).param_groups
        tokens = {id(parameter) for parameter in (student.cls, student.pos, student.dist_token, student.dist_pos)}
        self.assertTrue(tokens <= {id(parameter) for parameter in no_decay["params"]})
        self.assertEqual(no_decay["weight_decay"], 0.0)
        self.assertIn(id(student.dist_head.weight), {id(parameter) for parameter in decay["params"]})

    @staticmethod
    def _interrupt():
        raise InterruptedError

    def test_main_table_preserves_missing_cells(self):
        rows = list(e0_rows([]))
        self.assertEqual(len(rows), 6)
        self.assertTrue(all(row[2:] == ("missing", "", "", "", "") for row in rows))
        self.assertEqual(learning_rate(19, 20, 0.001, 0.05), 0.0)

    def test_main_table_rejects_mixed_splits(self):
        vit = Config("E0", "v1", "vit", 20, 0.001, 0.05)
        cnn = Config("E0", "v1", "resnet18", 20, 0.001, 0.05)
        common = {"fraction": 0.1, "source_id": "fixture", "environment": {"amp": True},
                  "best_epoch": 20, "best_val_accuracy": 0.5, "best_val_loss": 1.0}
        row_a = {**common, "config": asdict(vit), "split_id": "split-a", "run_id": "vit-010"}
        row_b = {**common, "config": asdict(cnn), "split_id": "split-b", "run_id": "resnet18-010"}
        with self.assertRaisesRegex(ValueError, "differ"):
            list(e0_rows([row_a, row_b]))
        row_b["split_id"] = row_a["split_id"]
        self.assertEqual(sum(row[2] == "completed" for row in e0_rows([row_a, row_b])), 2)


if __name__ == "__main__":
    unittest.main()
