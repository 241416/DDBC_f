import torch
from transformers import GPT2Config, GPT2LMHeadModel

from dataset import AbstractDataset
from ...model import AbstractModel
from ...tokenizer import AbstractTokenizer


class SASRec(AbstractModel):
    def __init__(
        self,
        config: dict,
        dataset: AbstractDataset,
        tokenizer: AbstractTokenizer
    ):
        super(SASRec, self).__init__(config, dataset, tokenizer)

        gpt2config = GPT2Config(
            vocab_size=tokenizer.vocab_size,
            n_positions=tokenizer.max_token_seq_len,
            n_embd=config['n_embd'],
            n_layer=config['n_layer'],
            n_head=config['n_head'],
            n_inner=config['n_inner'],
            activation_function=config['activation_function'],
            resid_pdrop=config['resid_pdrop'],
            embd_pdrop=config['embd_pdrop'],
            attn_pdrop=config['attn_pdrop'],
            layer_norm_epsilon=config['layer_norm_epsilon'],
            initializer_range=config['initializer_range'],
            eos_token_id=tokenizer.eos_token,
        )
        self.maxk = max(config['topk'])
        self.length = 15

        self.gpt2 = GPT2LMHeadModel(gpt2config)
        self.loss_fct = torch.nn.CrossEntropyLoss(ignore_index=tokenizer.ignored_label)

    @property
    def n_parameters(self) -> str:
        total_params = sum(p.numel() for p in self.parameters() if p.requires_grad)
        emb_params = sum(p.numel() for p in self.gpt2.get_input_embeddings().parameters() if p.requires_grad)
        return (
            f'#Embedding parameters: {emb_params}\n'
            f'#Non-embedding parameters: {total_params - emb_params}\n'
            f'#Total trainable parameters: {total_params}\n'
        )

    def forward(self, batch: dict) -> torch.Tensor:
        outputs = self.gpt2(
            input_ids=batch['input_ids'],
            attention_mask=batch['attention_mask']
        )
        logits = outputs.logits.view(-1, outputs.logits.shape[-1])
        labels = batch['labels'].view(-1)
        outputs.loss = self.loss_fct(logits, labels)
        return outputs

    def _apply_illegal_mask(self, logits, tokenizer, pos=None):
        masked_logits = logits.clone()
        vocab_size = logits.size(-1)

        legal_indices = torch.arange(1, vocab_size - 1, device=logits.device)

        legal_mask = torch.zeros_like(masked_logits, dtype=torch.bool)
        legal_mask[:, :, legal_indices] = True

        masked_logits[~legal_mask] = -1e9
        return masked_logits

    def beam_search(
        self,
        input_ids,
        attention_mask,
        max_length=15,
        num_beams=1,
        num_return_sequences=1,
        return_score=False
    ):
        batch_size = input_ids.shape[0]
        vocab_size = self.tokenizer.vocab_size

        beam_scores = torch.zeros((batch_size, num_beams), dtype=torch.float, device=input_ids.device)
        beam_scores[:, 1:] = -1e9
        beam_scores = beam_scores.view(-1)

        L = input_ids.shape[1]
        input_ids = input_ids.unsqueeze(1).repeat(1, num_beams, 1).view(batch_size * num_beams, -1)[:, :15]
        generated = torch.zeros((batch_size * num_beams, 0), dtype=torch.long, device=input_ids.device)

        while generated.size(1) < max_length:
            with torch.no_grad():
                if generated.size(1) == 0:
                    model_input = input_ids
                else:
                    model_input = torch.cat([input_ids, generated], dim=1)
                    pad_len = L - model_input.size(1)
                    pad = torch.zeros((model_input.size(0), pad_len), dtype=model_input.dtype, device=model_input.device)
                    model_input = torch.cat([model_input, pad], dim=1)
                attention_mask = (model_input != 0).long()
                outputs = self.gpt2(input_ids=model_input, attention_mask=attention_mask)
                logits = outputs.logits[:, -1, :]

            logits = self._apply_illegal_mask(logits.unsqueeze(1), self.tokenizer).squeeze(1)

            next_token_scores = torch.log_softmax(logits, dim=-1) + beam_scores[:, None]

            next_token_scores = next_token_scores.view(batch_size, num_beams * vocab_size)

            topk_scores, topk_tokens = torch.topk(next_token_scores, num_beams, dim=1)

            beam_indices = topk_tokens // vocab_size
            next_tokens = topk_tokens % vocab_size

            beam_scores = topk_scores.view(-1)
            beam_indices = beam_indices.view(-1)
            next_tokens = next_tokens.view(-1)

            batch_offset = (
                torch.arange(batch_size, device=generated.device)
                * num_beams
            ).unsqueeze(1).repeat(1, num_beams).view(-1)
            beam_indices = beam_indices + batch_offset

            generated = torch.cat([generated[beam_indices], next_tokens.unsqueeze(-1)], dim=-1)

        generated = generated.view(batch_size, num_beams, -1)
        beam_scores = beam_scores.view(batch_size, num_beams)

        topk_scores, topk_indices = torch.topk(beam_scores, num_return_sequences, dim=1)
        batch_idx = torch.arange(batch_size, device=input_ids.device).unsqueeze(1)
        final_sequences = generated[batch_idx, topk_indices, :]

        if return_score:
            return final_sequences, topk_scores / (final_sequences.shape[-1] - 1)

        return final_sequences

    def generate(self, batch, n_return_sequences=1):
        outputs = self.beam_search(
            input_ids=batch['input_ids'],
            attention_mask=batch['attention_mask'],
            max_length=self.length,
            num_beams=self.maxk,
            num_return_sequences=n_return_sequences,
            return_score=False
        )
        outputs = outputs.reshape(batch['input_ids'].shape[0], n_return_sequences, -1)[:, :, :self.length]
        return outputs

