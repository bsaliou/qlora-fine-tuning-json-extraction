"""
Inférence unifiée pour le modèle de base (avec few-shot prompting, la seule
façon réaliste de faire de l'extraction structurée sans fine-tuning) et le
modèle fine-tuné (zero-shot, l'adaptateur LoRA a appris le format).

C'est ce contraste — base model + few-shot vs. modèle fine-tuné + zero-shot —
qui constitue la comparaison "avant/après" du projet : le fine-tuning ne
gagne pas seulement en qualité, il gagne aussi en tokens de prompt (donc en
coût et en latence). Voir docs/DESIGN_CHOICES.md §4.
"""
from __future__ import annotations

from dataclasses import dataclass

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

SYSTEM_PROMPT = (
    "Tu extrais les informations d'un ticket de support client au format "
    "JSON strict, selon le schéma fourni. Ne réponds que par le JSON, sans texte autour."
)

# Utilisés uniquement pour l'inférence few-shot du modèle de base (non
# fine-tuné) — 3 exemples fixes tirés de train.jsonl, jamais du eval set.
FEW_SHOT_EXAMPLES = [
    {
        "ticket": "Bonjour, j'ai commandé une paire de baskets (commande #FR38291) il y a 10 jours et je n'ai toujours rien reçu. Le suivi n'a pas bougé depuis 5 jours. C'est inadmissible, je veux être remboursé immédiatement.",
        "json": '{"category": "livraison", "priority": "haute", "sentiment": "tres_negatif", "requested_action": "remboursement_total", "order_id": "FR38291", "product_mentioned": "baskets", "entities": [{"type": "numero_commande", "value": "FR38291"}]}',
    },
    {
        "ticket": "Salut, petite question : est-ce que le sac à dos 'Trek 40L' est disponible en bleu marine ? Merci d'avance !",
        "json": '{"category": "question_produit", "priority": "basse", "sentiment": "neutre", "requested_action": "information", "order_id": null, "product_mentioned": "sac à dos Trek 40L", "entities": [{"type": "nom_produit", "value": "Trek 40L"}]}',
    },
    {
        "ticket": "Vous m'avez facturé deux fois 89,90€ le 12 mars pour la même commande. Je veux comprendre pourquoi et être remboursé du doublon rapidement, c'est urgent.",
        "json": '{"category": "facturation", "priority": "critique", "sentiment": "tres_negatif", "requested_action": "remboursement_partiel", "order_id": null, "product_mentioned": null, "entities": [{"type": "montant", "value": "89,90€"}, {"type": "date", "value": "12 mars"}]}',
    },
]


@dataclass
class InferenceResult:
    raw_output: str
    prompt_tokens: int
    completion_tokens: int
    latency_seconds: float


class ExtractionModel:
    def __init__(self, base_model: str, adapter_path: str | None = None, use_4bit: bool = True):
        """
        adapter_path=None -> modèle de base seul (baseline "avant fine-tuning")
        adapter_path="outputs/qlora-adapter" -> modèle de base + adaptateur LoRA
        """
        self.tokenizer = AutoTokenizer.from_pretrained(base_model)
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

        quant_config = (
            BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_compute_dtype=torch.bfloat16)
            if use_4bit
            else None
        )
        self.model = AutoModelForCausalLM.from_pretrained(
            base_model,
            quantization_config=quant_config,
            device_map="auto",
            torch_dtype=torch.bfloat16,
        )
        self.is_finetuned = adapter_path is not None
        if adapter_path:
            self.model = PeftModel.from_pretrained(self.model, adapter_path)
        self.model.eval()

    def _build_messages(self, ticket_text: str) -> list[dict]:
        if self.is_finetuned:
            # zero-shot : le modèle fine-tuné a appris le format directement
            return [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": ticket_text},
            ]
        # few-shot : nécessaire pour que le modèle de base produise un JSON exploitable
        messages = [{"role": "system", "content": SYSTEM_PROMPT}]
        for ex in FEW_SHOT_EXAMPLES:
            messages.append({"role": "user", "content": ex["ticket"]})
            messages.append({"role": "assistant", "content": ex["json"]})
        messages.append({"role": "user", "content": ticket_text})
        return messages

    @torch.inference_mode()
    def extract(self, ticket_text: str, max_new_tokens: int = 256) -> InferenceResult:
        import time

        messages = self._build_messages(ticket_text)
        prompt = self.tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
        inputs = self.tokenizer(prompt, return_tensors="pt").to(self.model.device)
        prompt_tokens = inputs["input_ids"].shape[1]

        start = time.time()
        output_ids = self.model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            temperature=None,
            top_p=None,
            pad_token_id=self.tokenizer.pad_token_id,
        )
        latency = time.time() - start

        completion_ids = output_ids[0][prompt_tokens:]
        raw_output = self.tokenizer.decode(completion_ids, skip_special_tokens=True)

        return InferenceResult(
            raw_output=raw_output.strip(),
            prompt_tokens=prompt_tokens,
            completion_tokens=len(completion_ids),
            latency_seconds=latency,
        )
