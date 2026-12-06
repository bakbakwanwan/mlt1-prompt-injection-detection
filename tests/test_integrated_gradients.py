from types import SimpleNamespace

import pytest
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import Whitespace
from tokenizers.processors import TemplateProcessing
import torch
from transformers import PreTrainedTokenizerFast

from src.interpretability.integrated_gradients import LogitTarget, explain, explain_predicted_labels


class LinearClassifier(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.config = SimpleNamespace(
            num_labels=2, id2label={0: "ATTACK", 1: "BENIGN"},
            label2id={"ATTACK": 0, "BENIGN": 1}, max_position_embeddings=512,
        )
        self.embedding = torch.nn.Embedding.from_pretrained(
            torch.tensor([[0.], [1.], [2.], [3.], [4.], [5.], [6.]])
        )

    def get_input_embeddings(self):
        return self.embedding

    def forward(self, input_ids, attention_mask):
        score = (self.embedding(input_ids).squeeze(-1) * attention_mask).sum(-1)
        return SimpleNamespace(logits=torch.stack((score * 2, score * 3), dim=-1))


@pytest.fixture
def tokenizer():
    vocab = {"[PAD]": 0, "[CLS]": 1, "[SEP]": 2, "[UNK]": 3, "[MASK]": 4,
             "first": 5, "last": 6}
    backend = Tokenizer(WordLevel(vocab, unk_token="[UNK]"))
    backend.pre_tokenizer = Whitespace()
    backend.post_processor = TemplateProcessing(
        single="[CLS] $A [SEP]", special_tokens=[("[CLS]", 1), ("[SEP]", 2)]
    )
    return PreTrainedTokenizerFast(tokenizer_object=backend, pad_token="[PAD]",
                                   cls_token="[CLS]", sep_token="[SEP]", unk_token="[UNK]",
                                   mask_token="[MASK]")


def test_binary_margin_uses_checkpoint_mapping_and_preserves_padding(tokenizer):
    model = LinearClassifier().train()
    with torch.inference_mode():
        result = explain(model, tokenizer, "first last", LogitTarget.attack_margin(),
                         max_length=8, pad_to_max_length=True, n_steps=8)
    assert model.training
    assert result["target"]["indices"] == [0, 1]
    assert result["output_difference"] == -11
    assert result["absolute_error"] < 1e-6
    assert [item["raw_attribution"] for item in result["tokens"]] == pytest.approx(
        [0, -5, -6, 0, 0, 0, 0, 0]
    )
    assert [item["offset"] for item in result["tokens"][1:3]] == [[0, 5], [6, 10]]
    assert [item["baseline_token_id"] for item in result["tokens"]] == [1, 0, 0, 2, 0, 0, 0, 0]
    assert model.embedding.weight.grad is None


def test_single_logit_truncation_and_mask_baseline(tokenizer):
    result = explain(LinearClassifier(), tokenizer, "first last", LogitTarget("BENIGN"),
                     max_length=3, n_steps=8, baseline="mask")
    assert result["truncated"]
    assert result["target"]["indices"] == [1]
    assert result["output_difference"] == 3
    assert result["tokens"][1]["baseline_token_id"] == 4
    assert result["tokens"][1]["raw_attribution"] == pytest.approx(3)


def test_rejects_disagreeing_checkpoint_mappings(tokenizer):
    model = LinearClassifier()
    model.config.label2id = {"ATTACK": 1, "BENIGN": 0}
    with pytest.raises(ValueError, match="mappings disagree"):
        explain(model, tokenizer, "first", LogitTarget.attack_margin())


def test_inference_explains_only_labels_passing_their_thresholds(tokenizer):
    result = explain_predicted_labels(
        LinearClassifier(), tokenizer, "first last",
        {"ATTACK": 0.7, "BENIGN": 0.4},
        {"ATTACK": 0.7, "BENIGN": 0.5},
        n_steps=8,
    )
    assert list(result) == ["ATTACK"]
    assert result["ATTACK"]["target"]["indices"] == [0]
