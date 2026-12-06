"""Shared signed Integrated Gradients for the two DistilBERT classifiers."""

from dataclasses import dataclass
import math

from captum.attr import LayerIntegratedGradients
import torch


@dataclass(frozen=True)
class LogitTarget:
    positive: str
    negative: str | None = None

    @classmethod
    def attack_margin(cls):
        return cls("ATTACK", "BENIGN")

    def resolve(self, config):
        by_name = {label: int(index) for index, label in config.id2label.items()}
        if len(by_name) != config.num_labels or set(by_name.values()) != set(range(config.num_labels)):
            raise ValueError("Expected a complete one-to-one model id2label mapping")
        if config.label2id and by_name != {
            label: int(index) for label, index in config.label2id.items()
        }:
            raise ValueError("Model label2id and id2label mappings disagree")
        names = [self.positive] if self.negative is None else [self.positive, self.negative]
        if len(set(names)) != len(names) or any(name not in by_name for name in names):
            raise ValueError(f"Invalid target {names!r} for model labels {list(by_name)!r}")
        return tuple(by_name[name] for name in names)


def explain(model, tokenizer, text, target, *, max_length=512, n_steps=50,
            internal_batch_size=4, baseline="pad", pad_to_max_length=False):
    """Explain one input, preserving its token positions and attention mask."""
    if not tokenizer.is_fast:
        raise ValueError("A fast tokenizer is required for source character offsets")
    if n_steps < 1 or internal_batch_size < 1 or max_length < 3:
        raise ValueError("Expected positive n_steps and internal_batch_size, and max_length >= 3")
    if baseline not in {"pad", "mask", "input"}:
        raise ValueError("baseline must be pad, mask or input")
    indices = target.resolve(model.config)
    device = model.get_input_embeddings().weight.device
    maximum = getattr(model.config, "max_position_embeddings", max_length)
    if max_length > maximum:
        raise ValueError(f"max_length exceeds the model position limit {maximum}")
    module_states = [(module, module.training) for module in model.modules()]
    model.eval()
    try:
        with torch.inference_mode(False), torch.enable_grad():
            encoding = tokenizer(
                text, truncation=True, max_length=max_length,
                padding="max_length" if pad_to_max_length else False,
                return_tensors="pt", return_offsets_mapping=True, return_special_tokens_mask=True,
                return_attention_mask=True, return_token_type_ids=False,
            )
            offsets = encoding["offset_mapping"][0].tolist()
            ids = encoding["input_ids"].to(device)
            mask = encoding["attention_mask"].to(device)
            special = encoding["special_tokens_mask"].to(device).bool()
            content = mask.bool() & ~special
            reference = ids.clone()
            if baseline != "input":
                replacement = tokenizer.pad_token_id if baseline == "pad" else tokenizer.mask_token_id
                if replacement is None:
                    raise ValueError(f"Tokenizer does not define a {baseline} token")
                reference[content] = replacement

            def forward(input_ids, attention_mask):
                logits = model(input_ids=input_ids, attention_mask=attention_mask).logits
                score = logits[:, indices[0]]
                return score if len(indices) == 1 else score - logits[:, indices[1]]

            with torch.no_grad():
                original_output = float(forward(ids, mask).item())
                baseline_output = float(forward(reference, mask).item())
            lig = LayerIntegratedGradients(forward, model.get_input_embeddings())
            attribution, convergence = lig.attribute(
                inputs=ids, baselines=reference, additional_forward_args=(mask,),
                n_steps=n_steps, method="gausslegendre",
                internal_batch_size=internal_batch_size, return_convergence_delta=True,
            )
            raw = attribution[0].sum(-1).detach().cpu()
            if not torch.isfinite(raw).all() or not torch.isfinite(convergence).all():
                raise RuntimeError("Integrated Gradients produced non-finite values")
            difference = original_output - baseline_output
            summed = float(raw.double().sum().item())
            error = summed - difference
            token_ids = ids[0].tolist()
            active = content[0].tolist()
            scale = max((abs(value) for value, used in zip(raw.tolist(), active) if used),
                        default=0.0)
            full_length = len(tokenizer(text, truncation=False, verbose=False)["input_ids"])
            return {
                "text": text,
                "target": {"positive": target.positive, "negative": target.negative,
                           "indices": list(indices)},
                "original_output": original_output,
                "baseline_output": baseline_output,
                "output_difference": difference,
                "attribution_sum": summed,
                "convergence_delta": float(convergence.item()),
                "absolute_error": abs(error),
                "relative_error": abs(error) / abs(difference) if abs(difference) >= 1e-3 else None,
                "truncated": full_length > max_length,
                "settings": {"baseline": baseline, "n_steps": n_steps, "method": "gausslegendre",
                             "max_length": max_length, "internal_batch_size": internal_batch_size,
                             "pad_to_max_length": pad_to_max_length, "relative_error_floor": 1e-3},
                "tokens": [
                    {"token_id": token_id, "token": token, "offset": offset,
                     "attention_mask": attention, "special": is_special,
                     "baseline_token_id": reference_id,
                     "raw_attribution": value,
                     "visualization_attribution": value / scale if scale and used else 0.0}
                    for token_id, token, offset, attention, is_special, reference_id, value, used in zip(
                        token_ids, tokenizer.convert_ids_to_tokens(token_ids), offsets,
                        mask[0].tolist(), special[0].tolist(), reference[0].tolist(), raw.tolist(),
                        active,
                    )
                ],
            }
    finally:
        for module, was_training in module_states:
            module.training = was_training


def explain_predicted_labels(model, tokenizer, text, scores, thresholds, **settings):
    """Explain only labels that passed the supplied multi-label inference thresholds."""
    if set(scores) != set(thresholds):
        raise ValueError("Scores and thresholds must use the same label names")
    for label, value in scores.items():
        LogitTarget(label).resolve(model.config)
        if not (math.isfinite(value) and 0 <= value <= 1 and 0 <= thresholds[label] <= 1):
            raise ValueError(f"Invalid multi-label score or threshold for {label}")
    return {
        label: explain(model, tokenizer, text, LogitTarget(label), **settings)
        for label, score in scores.items() if score >= thresholds[label]
    }
