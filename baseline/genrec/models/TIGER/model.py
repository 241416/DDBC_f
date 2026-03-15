import torch
from transformers import T5Config, T5ForConditionalGeneration

from ...model import AbstractModel
from dataset import AbstractDataset
from ...tokenizer import AbstractTokenizer


class TIGER(AbstractModel):
    def __init__(
        self,
        config: dict,
        dataset: AbstractDataset,
        tokenizer: AbstractTokenizer,
    ):
        super(TIGER, self).__init__(config, dataset, tokenizer)

        t5config = T5Config(
            num_layers=config['num_layers'],
            num_decoder_layers=config['num_decoder_layers'],
            d_model=config['d_model'],
            d_ff=config['d_ff'],
            num_heads=config['num_heads'],
            d_kv=config['d_kv'],
            dropout_rate=config['dropout_rate'],
            activation_function=config['activation_function'],
            vocab_size=tokenizer.vocab_size,
            pad_token_id=tokenizer.padding_token,
            eos_token_id=tokenizer.eos_token,
            decoder_start_token_id=0,
            feed_forward_proj=config['feed_forward_proj'],
            n_positions=tokenizer.max_token_seq_len,
        )

        self.t5 = T5ForConditionalGeneration(config=t5config)

        self.maxk = 1
        self.length = 122

    @property
    def n_parameters(self) -> str:
        total_params = sum(p.numel() for p in self.parameters() if p.requires_grad)
        emb_params = sum(p.numel() for p in self.t5.get_input_embeddings().parameters() if p.requires_grad)
        return (
            f'#Embedding parameters: {emb_params}\n'
            f'#Non-embedding parameters: {total_params - emb_params}\n'
            f'#Total trainable parameters: {total_params}\n'
        )

    def _apply_illegal_mask(self, logits, tokenizer, pos):
        masked_logits = logits.clone()
        codebook_size = tokenizer.config['rq_codebook_size']
        vocab_size = masked_logits.size(-1)

        pos_mod = pos % 4
        start = pos_mod * codebook_size + 1
        end = start + codebook_size

        legal_mask = torch.zeros(vocab_size, dtype=torch.bool, device=logits.device)
        legal_mask[start:end] = True

        masked_logits[:, ~legal_mask] = -1e9
        return masked_logits

    def forward(self, batch: dict) -> torch.Tensor:
        outputs = self.t5(**batch)
        return outputs

    def prepare_beam_search_inputs(self, input_ids, attention_mask, batch_size, num_beams):
        decoder_input_ids = torch.ones((batch_size * num_beams, 1), device=self.t5.device, dtype=torch.long)
        initial_decoder_input_ids = decoder_input_ids * self.t5.config.decoder_start_token_id

        beam_scores = torch.zeros((batch_size, num_beams), dtype=torch.float, device=input_ids.device)
        beam_scores[:, 1:] = -1e9
        initial_beam_scores = beam_scores.view((batch_size * num_beams,))

        beam_idx_offset = torch.arange(batch_size, device=self.t5.device).repeat_interleave(num_beams) * num_beams

        input_ids = input_ids.repeat_interleave(num_beams, dim=0)
        attention_mask = attention_mask.repeat_interleave(num_beams, dim=0)

        return input_ids, attention_mask, initial_decoder_input_ids, initial_beam_scores, beam_idx_offset

    def beam_search_step(self, logits, decoder_input_ids, beam_scores, beam_idx_offset, batch_size, num_beams):
        vocab_size = logits.size(-1)
        next_token_scores = torch.log_softmax(logits[:, -1, :], dim=-1) + beam_scores[:, None]
        next_token_scores = next_token_scores.view(batch_size, num_beams * vocab_size)

        topk_scores, topk_tokens = torch.topk(next_token_scores, num_beams, dim=1)

        beam_indices = topk_tokens // vocab_size
        next_tokens = topk_tokens % vocab_size

        beam_scores = topk_scores.view(-1)
        beam_indices = beam_indices.view(-1)
        next_tokens = next_tokens.view(-1)

        beam_indices = beam_indices + beam_idx_offset

        decoder_input_ids = torch.cat(
            [decoder_input_ids[beam_indices], next_tokens.unsqueeze(-1)], dim=-1
        )

        return decoder_input_ids, beam_scores

    def beam_search(
        self,
        input_ids,
        attention_mask,
        max_length=122,
        num_beams=1,
        num_return_sequences=1,
        return_score=False
    ):
        batch_size = input_ids.shape[0]

        input_ids, attention_mask, decoder_input_ids, beam_scores, beam_idx_offset = \
            self.prepare_beam_search_inputs(
                input_ids, attention_mask, batch_size, num_beams
            )

        with torch.no_grad():
            encoder_outputs = self.t5.get_encoder()(
                input_ids=input_ids,
                attention_mask=attention_mask,
                return_dict=True
            )

        while decoder_input_ids.shape[1] < max_length:
            with torch.no_grad():
                outputs = self.t5(
                    encoder_outputs=encoder_outputs,
                    attention_mask=attention_mask,
                    decoder_input_ids=decoder_input_ids
                )

            if max_length - 1 > outputs.logits.shape[1]:
                step_logits = outputs.logits[:, -1, :]
                step_logits = self._apply_illegal_mask(step_logits, self.tokenizer, outputs.logits.shape[1] - 1)
                outputs.logits[:, -1, :] = step_logits

            decoder_input_ids, beam_scores = self.beam_search_step(
                outputs.logits,
                decoder_input_ids,
                beam_scores,
                beam_idx_offset,
                batch_size,
                num_beams
            )

        selection_mask = torch.zeros(batch_size, num_beams, dtype=bool)
        selection_mask[:, :num_return_sequences] = True

        if return_score:
            return decoder_input_ids[selection_mask.view(-1), :], \
                beam_scores[selection_mask.view(-1)] / (decoder_input_ids.shape[1] - 1)

        return decoder_input_ids[selection_mask.view(-1), :]

    def generate(self, batch: dict, n_return_sequences: int = 1) -> torch.Tensor:
        outputs = self.beam_search(
            input_ids=batch['input_ids'],
            attention_mask=batch['attention_mask'],
            max_length=self.length,
            num_beams=self.maxk,
            num_return_sequences=n_return_sequences,
            return_score=False
        )
        outputs = outputs.reshape(batch['input_ids'].shape[0], n_return_sequences, -1)
        return outputs

