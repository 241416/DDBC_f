import os
import numpy as np
from tqdm import tqdm
import json
from collections import defaultdict, Counter
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset
from sentence_transformers import SentenceTransformer
import random

from dataset import AbstractDataset
from ...tokenizer import AbstractTokenizer
from .layers import RQVAEModel


class TIGERTokenizer(AbstractTokenizer):
    """
    Local TIGER tokenizer with GenRec-compatible semantic ID discretization.

    This implementation relies on SentenceTransformer, Faiss, and RQ-VAE
    to encode sentence-level metadata into discrete codebook tokens.
    """

    def __init__(self, config: dict, dataset: AbstractDataset):
        super(TIGERTokenizer, self).__init__(config, dataset)
        self.max_item_seq_len = self.config['seq_len']
        self.item2meta = dataset.item2meta
        self.dataset_dir = dataset.dir
        self.n_items = dataset.n_items
        self.weight, self.item2tokens, self.sent_embs = self._init_tokenizer(dataset)
        self.base_user_token = sum(self.n_codebook) + 1
        self.n_user_tokens = self.config['n_user_tokens']
        self.eos_token = self.base_user_token + self.n_user_tokens

    def _encode_sent_emb(self, dataset: AbstractDataset, output_path: str):
        assert self.config['metadata'] == 'sentence', \
            'TIGERTokenizer only supports sentence metadata.'

        sent_emb_model = SentenceTransformer(
            self.config['sent_emb_model']
        ).to(self.config['device'])

        meta_sentences = []
        for i in range(dataset.n_items):
            meta_sentences.append(dataset.item2meta[str(i)])
        sent_embs = sent_emb_model.encode(
            meta_sentences,
            convert_to_numpy=True,
            batch_size=self.config['sent_emb_batch_size'],
            show_progress_bar=True,
            device=self.config['device']
        )

        if self.config['sent_emb_pca'] > 0:
            self.log(f'[TOKENIZER] Applying PCA to sentence embeddings...')
            from sklearn.decomposition import PCA
            pca = PCA(n_components=self.config['sent_emb_pca'], whiten=True)
            sent_embs = pca.fit_transform(sent_embs)

        np.save(output_path, sent_embs)
        return sent_embs

    def _train_rqvae(self, sent_embs: torch.Tensor, model_path: str) -> RQVAEModel:
        device = self.config['device']

        all_hidden_sizes = [sent_embs.shape[1]] + self.config['rqvae_hidden_sizes']
        rqvae_model = RQVAEModel(
            hidden_sizes=all_hidden_sizes,
            n_codebooks=self.config['rq_n_codebooks'],
            codebook_size=self.config['rq_codebook_size'],
            dropout=self.config['rqvae_dropout'],
            low_usage_threshold=self.config['rqvae_low_usage_threshold']
        ).to(device)
        self.log(rqvae_model)
        if os.path.exists(model_path):
            self.log(f"[TOKENIZER] Loading RQ-VAE model from {model_path}...")
            rqvae_model.load_state_dict(torch.load(model_path))
            return rqvae_model

        batch_size = self.config['ravae_batch_size']
        num_epochs = self.config['rqvae_epoch']
        beta = self.config['rqvae_beta']
        verbose = self.config['rqvae_verbose']

        rqvae_model.generate_codebook(sent_embs, device)
        optimizer = torch.optim.Adagrad(rqvae_model.parameters(), lr=self.config['rqvae_lr'])
        train_dataset = TensorDataset(sent_embs)
        dataloader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)

        self.log("[TOKENIZER] Training RQ-VAE model...")
        rqvae_model.train()
        for epoch in tqdm(range(num_epochs)):
            total_loss = 0.0
            total_rec_loss = 0.0
            total_quant_loss = 0.0
            total_count = 0
            for batch in dataloader:
                x_batch = batch[0]
                optimizer.zero_grad()
                recon_x, quant_loss, count = rqvae_model(x_batch)
                reconstruction_mse_loss = F.mse_loss(recon_x, x_batch, reduction='mean')
                loss = reconstruction_mse_loss + beta * quant_loss
                loss.backward()
                optimizer.step()
                total_loss += loss.detach().cpu().item()
                total_rec_loss += reconstruction_mse_loss.detach().cpu().item()
                total_quant_loss += quant_loss.detach().cpu().item()
                total_count += count

            if (epoch + 1) % verbose == 0:
                self.log(
                    f"[TOKENIZER] RQ-VAE training\n"
                    f"\tEpoch [{epoch+1}/{num_epochs}]\n"
                    f"\t  Training loss: {total_loss/ len(dataloader)}\n"
                    f"\t  Unused codebook:{total_count/ len(dataloader)}\n"
                    f"\t  Recosntruction loss: {total_rec_loss/ len(dataloader)}\n"
                    f"\t  Quantization loss: {total_quant_loss/ len(dataloader)}\n")
        self.log("[TOKENIZER] RQ-VAE training complete.")

        torch.save(rqvae_model.state_dict(), model_path, pickle_protocol=4)
        return rqvae_model

    def _extend_semantic_ids(self, sem_ids: np.ndarray):
        sem_id2item = defaultdict(list)
        item2sem_ids = {}
        max_conflict = 0
        for i in range(sem_ids.shape[0]):
            str_id = ' '.join(map(str, sem_ids[i].tolist()))
            sem_id2item[str_id].append(i)
            item2sem_ids[i] = (*tuple(sem_ids[i].tolist()), len(sem_id2item[str_id]))
            max_conflict = max(max_conflict, len(sem_id2item[str_id]))
        self.log(f'[TOKENIZER] RQ-VAE semantic IDs, maximum conflict: {max_conflict}')
        if max_conflict > self.n_codebook[-1]:
            raise ValueError(
                f'[TOKENIZER] RQ-VAE semantic IDs conflict with codebook size: '
                f'{max_conflict} > {self.n_codebook[-1]}. Please increase the codebook size.'
            )
        return item2sem_ids

    def _token_to_feature(self, token) -> np.ndarray:
        sid = []
        for digit in range(len(token) - 1):
            sid.append(token[digit] - 1)

        feature = np.zeros(self.weight.shape[1])
        for i in sid:
            feature += self.weight[i]
        return feature

    def _generate_semantic_id(
        self,
        rqvae_model: RQVAEModel,
        sent_embs: torch.Tensor,
        sem_ids_path: str
    ) -> None:
        rqvae_model.eval()
        rqvae_sem_ids = rqvae_model.encode(sent_embs)
        item2sem_ids = self._extend_semantic_ids(rqvae_sem_ids)
        self.log(f'[TOKENIZER] Saving semantic IDs to {sem_ids_path}...')
        with open(sem_ids_path, 'w') as f:
            json.dump(item2sem_ids, f)

    def _get_items_for_training(self, dataset: AbstractDataset) -> np.ndarray:
        items_for_training = set()
        for item_seq in dataset.split_data['train']['item_seq']:
            for item in item_seq:
                items_for_training.add(item)
        self.log(f'[TOKENIZER] Items for training: {len(items_for_training)} of {dataset.n_items}')
        mask = np.zeros(dataset.n_items, dtype=bool)
        for item in items_for_training:
            mask[int(item)] = True
        return mask

    def _generate_semantic_id_faiss(
        self,
        sent_embs: np.ndarray,
        sid_path: str,
        weight_path: str
    ):
        n_bits = int(np.log2(self.config['rq_codebook_size']))

        import faiss
        faiss.omp_set_num_threads(self.config['faiss_omp_num_threads'])
        index = faiss.IndexResidualQuantizer(
            sent_embs.shape[-1],
            self.config['rq_n_codebooks'],
            n_bits,
            faiss.METRIC_INNER_PRODUCT
        )
        self.log(f'[TOKENIZER] Training index...')
        index.train(sent_embs)
        index.add(sent_embs)
        faiss_sem_ids = []
        uint8_code = index.rq.compute_codes(sent_embs)
        n_bytes = uint8_code.shape[1]
        self.logger.info(f'[TOKENIZER] Generating semantic IDs...')
        for u8_code in uint8_code:
            bs = faiss.BitstringReader(faiss.swig_ptr(u8_code), n_bytes)
            code = []
            for i in range(self.config['rq_n_codebooks']):
                code.append(bs.read(n_bits))
            faiss_sem_ids.append(code)
        faiss_sem_ids = np.array(faiss_sem_ids)
        item2sem_ids = self._extend_semantic_ids(faiss_sem_ids)

        np.save(sid_path, faiss_sem_ids)
        np.save(weight_path, self.weight)
        return item2sem_ids, self.weight

    def _sem_ids_to_tokens(self, item2sem_ids: dict, token_path: str) -> dict:
        for item in item2sem_ids:
            tokens = list(item2sem_ids[item])
            for digit in range(self.n_digit):
                tokens[digit] += self.n_codebook[digit] * digit + 1
            item2sem_ids[item] = tuple(tokens)

        os.makedirs(os.path.dirname(token_path), exist_ok=True)
        with open(token_path, 'w') as f:
            json.dump(item2sem_ids, f)

        return item2sem_ids

    def _feature_pca(self, feature: np.ndarray, path: str) -> np.ndarray:
        from sklearn.decomposition import PCA
        pca = PCA(n_components=self.config['sent_emb_pca'], whiten=True)

        feature_pca = pca.fit_transform(feature)
        np.save(path, feature_pca)
        return feature_pca

    def _init_tokenizer(self, dataset: AbstractDataset):
        sid_path = os.path.join(dataset.dir, f'{self.config["feature_type"]}_sid.npy')
        weight_path = os.path.join(dataset.dir, f'{self.config["feature_type"]}_weight.npy')
        token_path = os.path.join(dataset.dir, f'{self.config["feature_type"]}_token.json')
        if self.config['sent_emb_pca'] > 0:
            feature_path = os.path.join(dataset.dir, f'{self.config["feature_type"]}_pca.npy')
        else:
            feature_path = os.path.join(dataset.dir, f'{self.config["feature_type"]}.pt')

        sent_embs = torch.load(feature_path).cpu().numpy()
        if not os.path.exists(sid_path) or not os.path.exists(weight_path) or not os.path.exists(token_path):
            self.log(f'[TOKENIZER] embeddings shape: {sent_embs.shape}')

            if self.config['rq_faiss']:
                self.log(f'[TOKENIZER] Semantic IDs not found. Training index using Faiss...')
                sid, weight = self._generate_semantic_id_faiss(sent_embs, sid_path, weight_path)
                token = self._sem_ids_to_tokens(sid, token_path)
                return weight, token, sent_embs
        self.log(f'[TOKENIZER] Loading item Semantic IDs')
        sid = np.load(sid_path, allow_pickle=True)
        token = json.load(open(token_path, 'r'))
        weight = np.load(weight_path, allow_pickle=True)

        return weight, token, sent_embs

    @property
    def n_digit(self):
        return self.config['rq_n_codebooks'] + 1

    @property
    def n_codebook(self):
        if isinstance(self.config['rq_codebook_size'], list):
            return self.config['rq_codebook_size']
        else:
            return [self.config['rq_codebook_size']] * self.n_digit

    def _token_single_user(self, user: str) -> int:
        user_id = int(user)
        return self.base_user_token + user_id % self.n_user_tokens

    def _token_single_item(self, item: str) -> int:
        return self.item2tokens[item]

    def _tokenize_once(self, example: dict) -> tuple:
        max_item_seq_len = self.max_item_seq_len

        user_token = self._token_single_user(example['bundle'])
        input_ids = [user_token]

        for item in example['item_seq'][:-1][-max_item_seq_len:]:
            input_ids.extend(self._token_single_item(item))
        input_ids.append(self.eos_token)
        input_ids.extend([self.padding_token] * (self.max_token_seq_len - len(input_ids)))

        item_seq_len = min(len(example['item_seq'][:-1]), max_item_seq_len)
        attention_mask = [1] * (4 * item_seq_len + 2)
        attention_mask.extend([0] * (self.max_token_seq_len - len(attention_mask)))

        labels = list(self._token_single_item(example['item_seq'][-1]))

        return input_ids, attention_mask, labels

    def tokenize_function(self, example: dict, split: str) -> dict:
        example['item_seq'][0] = example['item_seq'][0][:self.config['seq_len']]
        if split == 'train':
            n_return_examples = max(len(example['item_seq'][0]) - 1, 1)
            all_input_ids, all_attention_mask, all_labels = [], [], []
            for i in range(n_return_examples):
                cur_example = {
                    'bundle': example['bundle'][0],
                    'item_seq': example['item_seq'][0][:i + 2]
                }
                input_ids, attention_mask, labels = self._tokenize_once(cur_example)
                all_input_ids.append(input_ids)
                all_attention_mask.append(attention_mask)
                all_labels.append(labels)
            return {
                'input_ids': all_input_ids,
                'attention_mask': all_attention_mask,
                'labels': all_labels
            }
        else:
            items = example['item_seq'][0]
            n_items = len(items)

            input_indices_set = set(random.sample(range(n_items), n_items // 2))
            label_indices_set = set(range(n_items)) - input_indices_set

            bundle_token = self._token_single_user(example['bundle'][0])
            input_ids = [bundle_token]

            for idx in range(n_items):
                if idx in input_indices_set:
                    input_ids.extend(self._token_single_item(items[idx]))
            input_ids.append(self.eos_token)

            if len(input_ids) < self.max_token_seq_len:
                input_ids.extend([self.padding_token] * (self.max_token_seq_len - len(input_ids)))
            else:
                input_ids = input_ids[:self.max_token_seq_len]

            attention_mask = [1 if token != self.padding_token else 0 for token in input_ids]

            labels = []
            for idx in range(n_items):
                if idx in label_indices_set:
                    labels.extend(self._token_single_item(items[idx]))

            return {
                'input_ids': [input_ids],
                'attention_mask': [attention_mask],
                'labels': [labels]
            }

    def tokenize(self, datasets: dict) -> dict:
        tokenized_datasets = {}
        datasets['train'] = datasets['train'].filter(lambda x: len(x['item_seq']) >= self.config['seq_len'])
        datasets['valid'] = datasets['valid'].filter(lambda x: len(x['item_seq']) >= self.config['seq_len'])
        datasets['test'] = datasets['test'].filter(lambda x: len(x['item_seq']) >= self.config['seq_len'])

        for split in datasets:
            tokenized_datasets[split] = datasets[split].map(
                lambda t: self.tokenize_function(t, split),
                batched=True,
                batch_size=1,
                remove_columns=datasets[split].column_names,
                num_proc=self.config['num_proc'],
                desc=f'Tokenizing {split} set: '
            )

        for split in datasets:
            tokenized_datasets[split].set_format(type='torch')

        return tokenized_datasets

    @property
    def vocab_size(self) -> int:
        return self.eos_token + 1

    @property
    def max_token_seq_len(self) -> int:
        return self.max_item_seq_len * self.n_digit + 2

