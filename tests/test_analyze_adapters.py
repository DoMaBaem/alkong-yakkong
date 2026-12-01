import importlib.util
import math
from types import SimpleNamespace
import unittest

import numpy as np

from scripts.analyze_adapters import reference_tokens, response_loss, spectral_metrics
from scripts.train_lora import encode


class AdapterAnalysisTests(unittest.TestCase):
    def test_spectrum_matches_dense_product(self):
        rng = np.random.default_rng(42)
        a = rng.normal(size=(8, 37))
        b = rng.normal(size=(61, 8))
        singular = np.linalg.svd(2 * (b @ a), compute_uv=False)
        energy = singular ** 2 / np.sum(singular ** 2)
        expected_k90 = np.flatnonzero(np.cumsum(energy) >= 0.9)[0] + 1
        expected_entropy = -np.sum(energy[energy > 0] * np.log(energy[energy > 0]))
        k90, entropy = spectral_metrics(a, b, 2)
        self.assertEqual(k90, expected_k90)
        self.assertAlmostEqual(entropy, expected_entropy, places=12)

    def test_cancellation_and_inclusive_ninety_percent_threshold(self):
        a = np.array([[1., 2.], [1., 2.]])
        b = np.array([[1., -1.], [2., -2.]])
        self.assertEqual(spectral_metrics(a, b, 2), (None, None))
        self.assertEqual(spectral_metrics(np.eye(2), np.diag([3., 1.]), 2)[0], 1)
        self.assertAlmostEqual(spectral_metrics(np.eye(2), np.eye(2), 2)[1], math.log(2))

    def test_response_starts_after_training_prompt_and_excludes_eos(self):
        class Tokenizer:
            eos_token = '~'

            def apply_chat_template(self, messages, tokenize, add_generation_prompt=False, **kwargs):
                prompt = messages[0]['content'] + messages[1]['content'] + 'assistant:'
                return prompt if add_generation_prompt else prompt + messages[-1]['content'] + self.eos_token

            def __call__(self, text, add_special_tokens):
                return {'input_ids': list(map(ord, text))}

        tokenizer = Tokenizer()
        row = dict(id='case', question='질문', evidence='근거', reference='답변')
        ids, start = reference_tokens(tokenizer, row, True, 1024)
        trained, _, _ = encode(tokenizer, row, True, 1024)
        self.assertEqual(ids[:start], trained['input_ids'][:start])
        self.assertEqual(trained['labels'][:start], [-100] * start)
        self.assertEqual(ids[start:], tokenizer(row['reference'], False)['input_ids'])
        self.assertEqual(trained['input_ids'][len(ids):], [ord(tokenizer.eos_token)])

    @unittest.skipUnless(importlib.util.find_spec('torch'), 'requires CPU PyTorch')
    def test_loss_uses_shifted_targets_and_a_token_denominator(self):
        import torch

        def toy_model(input_ids, attention_mask, use_cache):
            position = torch.arange(input_ids.shape[1])
            logits = torch.zeros(1, len(position), 5)
            logits[0, position, position % 5] = (1 + position % 3).float()
            return SimpleNamespace(logits=logits)

        examples = [([4, 1, 3, 0, 2], 3), ([1, 0] + [i % 5 for i in range(67)], 2)]
        nll, count = response_loss(toy_model, examples, 'cpu')
        expected = 0.0
        for ids, first_target in examples:
            for pos in range(first_target, len(ids)):
                logit = (pos - 1) % 3 + 1.0
                correct = ids[pos] == (pos - 1) % 5
                expected += math.log(math.exp(logit) + 4) - (logit if correct else 0)
        self.assertEqual(count, 69)
        self.assertAlmostEqual(nll / count, expected / 69, places=5)


if __name__ == '__main__':
    unittest.main()
