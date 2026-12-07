"""Reuse predictions supplied by the CE kernels without repeating reductions."""

import unittest
from dataclasses import replace
from unittest.mock import patch

import torch

from specforge.algorithms.objectives.execution import (
    accepted_draft_tokens,
    execute_batch,
    prepare_supervision,
)
from specforge.algorithms.objectives.execution_options import LossExecution
from specforge.algorithms.objectives.implementations.registry import ExecutionSelection
from specforge.algorithms.objectives.losses import PositionWeighting, TokenLoss
from specforge.algorithms.objectives.plan import LossTerm
from specforge.algorithms.objectives.predictions import (
    PredictionBatch,
    Predictions,
    Teacher,
)
from specforge.algorithms.objectives.projection import Projection
from specforge.losses import fused


@unittest.skipUnless(torch.cuda.is_available(), "CUDA required")
class CEPredictionReuseTest(unittest.TestCase):
    """Indices 7 and 9 are tied to exercise the kernel's lowest-index rule."""

    def setUp(self):
        if not fused.triton_available(torch.device("cuda")):
            self.skipTest("Triton required")
        self.device = torch.device("cuda")
        self.labels = torch.tensor([[7, 9, 0], [0, 7, 9]], device=self.device)
        self.mask = torch.tensor([[1, 1, 0], [0, 0, 0]], device=self.device)

    def prediction(self, kind):
        hidden = (
            (torch.arange(96, dtype=torch.float32, device=self.device) / 8 - 2)
            .reshape(2, 3, 16)
            .to(torch.bfloat16)
            .requires_grad_()
        )
        head = torch.nn.Linear(
            16, 32, bias=False, dtype=torch.bfloat16, device=self.device
        )
        with torch.no_grad():
            head.weight.zero_()
            head.weight[7].fill_(1)
            head.weight[9].fill_(1)
            teacher = Teacher(head(hidden)) if kind in ("ce_l1", "soft_ce") else None
        return (
            Predictions(
                hidden=hidden,
                projection=Projection(lambda value: {"logits": head(value)}),
                mask=self.mask,
                positions=torch.arange(3, device=self.device).expand(2, -1),
                labels=self.labels,
                teacher=teacher,
                default_loss=TokenLoss(kind),
                acceptance_slots=torch.ones(3, dtype=torch.bool, device=self.device),
            ),
            head,
        )

    def evaluate(self, kind, *, chunk_size=0, checkpoint=False, trim=False, fused=None):
        prediction, head = self.prediction(kind)
        selection = ExecutionSelection()
        calls = [0]
        original_argmax = torch.Tensor.argmax

        def count_argmax(tensor, *args, **kwargs):
            calls[0] += 1
            return original_argmax(tensor, *args, **kwargs)

        with (
            patch.object(torch.Tensor, "argmax", count_argmax),
            patch.object(head, "forward", wraps=head.forward) as forward,
        ):
            result = execute_batch(
                PredictionBatch((prediction,), chunk_size=chunk_size),
                None,
                PositionWeighting(kind="uniform"),
                training=True,
                execution=LossExecution(fused=fused, checkpoint=checkpoint, trim=trim),
                selection=selection,
            )
            loss = result.loss.detach().clone()
            result.loss.backward()
            gradients = (prediction.hidden.grad.clone(), head.weight.grad.clone())
        return result, loss, gradients, calls[0], forward.call_count, selection.names

    def test_default_ce_reuses_existing_ids(self):
        for kind, implementation in (("ce", "token_ce"), ("ce_l1", "token_ce_l1")):
            with self.subTest(kind=kind):
                prediction, head = self.prediction(kind)
                result, _, _, calls, _, names = self.evaluate(kind)
                self.assertEqual(calls, 0, names)
                self.assertEqual(names["0:0"], implementation)
                with torch.no_grad():
                    expected_ids = head(prediction.hidden).argmax(-1)
                    expected_hit = expected_ids == prediction.labels
                    expected_accuracy = (
                        (expected_hit * prediction.mask).sum().float(),
                        prediction.mask.sum().float(),
                    )
                    expected_walk = accepted_draft_tokens(
                        expected_hit, prediction.mask > 0, prediction.acceptance_slots
                    )
                torch.testing.assert_close(
                    result.ratios["acc"], expected_accuracy, rtol=0, atol=0
                )
                torch.testing.assert_close(
                    result.ratios["accepted_draft_tokens"],
                    expected_walk,
                    rtol=0,
                    atol=0,
                )

    def test_chunking_and_checkpointing_preserve_loss_and_gradients(self):
        for kind in ("ce", "ce_l1"):
            expected = self.evaluate(kind)
            for chunk_size, checkpoint, trim in (
                (1, False, False),
                (1, True, False),
                (1, True, True),
            ):
                with self.subTest(
                    kind=kind, chunk_size=chunk_size, checkpoint=checkpoint, trim=trim
                ):
                    actual = self.evaluate(
                        kind, chunk_size=chunk_size, checkpoint=checkpoint, trim=trim
                    )
                    self.assertEqual(actual[3], 0)
                    self.assertEqual(actual[5]["0:0"], f"token_{kind}")
                    torch.testing.assert_close(
                        actual[1], expected[1], rtol=1e-5, atol=1e-6
                    )
                    for actual_grad, expected_grad in zip(actual[2], expected[2]):
                        torch.testing.assert_close(
                            actual_grad, expected_grad, rtol=1e-5, atol=1e-6
                        )

    def test_reference_keeps_the_argmax_fallback(self):
        result, _, _, calls, _, _ = self.evaluate("ce", fused=False)
        self.assertEqual(calls, 1)
        self.assertIn("acc", result.ratios)

    def test_token_loss_without_predictions_keeps_argmax_fallback(self):
        result, _, _, calls, _, names = self.evaluate("soft_ce", fused=True)
        self.assertEqual(set(names.values()), {"token_soft_ce"})
        self.assertEqual(calls, 1)
        self.assertIn("acc", result.ratios)

    def test_auxiliary_ce_preserves_main_predictions(self):
        prediction, head = self.prediction("ce")

        def outputs(hidden):
            logits = head(hidden)
            return {"logits": logits, "aux": -logits}

        prediction = replace(
            prediction,
            projection=Projection(outputs),
            plan=replace(
                prediction.plan,
                terms=prediction.plan.terms + (LossTerm("aux", 0.1),),
            ),
        )

        def run(fused):
            selection = ExecutionSelection()
            result = execute_batch(
                PredictionBatch((prediction,)),
                None,
                PositionWeighting(kind="uniform"),
                training=True,
                execution=LossExecution(fused=fused),
                selection=selection,
            )
            return result, selection.names

        with torch.no_grad():
            outputs = prediction.projection.project(prediction.hidden)
            main = outputs["logits"].argmax(-1)
            auxiliary = outputs["aux"].argmax(-1)
        self.assertFalse(torch.equal(main, auxiliary))
        actual, names = run(True)
        expected, _ = run(False)
        self.assertEqual(set(names.values()), {"token_ce"})
        torch.testing.assert_close(actual.ratios, expected.ratios, rtol=0, atol=0)

    def test_vocabulary_mapping_keeps_the_teacher_ids_it_needs(self):
        prediction, _ = self.prediction("ce_l1")
        raw = prediction.teacher.values
        keep = torch.ones(32, dtype=torch.bool, device=self.device)
        keep[7] = False
        for mapped in (False, True):
            candidate = replace(
                prediction,
                vocab_mask=keep if mapped else None,
                draft_to_target=(
                    None if mapped else torch.arange(32, device=self.device)
                ),
            )
            prepared = prepare_supervision(
                candidate,
                None,
                PositionWeighting(kind="uniform"),
                LossExecution(),
            )
            self.assertIsNotNone(prepared.teacher_ids)
            torch.testing.assert_close(
                prepared.teacher_ids, raw.argmax(-1), rtol=0, atol=0
            )
            if mapped:
                # Index 7 is the full-vocabulary argmax; 9 wins after its exclusion.
                self.assertFalse(keep[prepared.teacher_ids[0, -1]])
                torch.testing.assert_close(
                    prepared.labels, raw[..., keep].argmax(-1), rtol=0, atol=0
                )


if __name__ == "__main__":
    unittest.main()
