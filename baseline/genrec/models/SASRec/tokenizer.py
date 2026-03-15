from dataset import AbstractDataset
from ...tokenizer import AbstractTokenizer
import random


class SASRecTokenizer(AbstractTokenizer):
    def __init__(self, config: dict, dataset: AbstractDataset):
        super(SASRecTokenizer, self).__init__(config, dataset)

        self.eos_token = dataset.n_items + 1
        self.ignored_label = -100

    def _init_tokenizer(self):
        pass

    def _tokenize_first_n_items(self, item_seq: list) -> tuple:
        input_ids = [int(item) + 1 for item in item_seq[:-1]]
        seq_lens = len(input_ids)
        attention_mask = [1] * seq_lens

        pad_lens = self.max_token_seq_len - seq_lens
        input_ids.extend([0] * pad_lens)
        attention_mask.extend([0] * pad_lens)

        labels = [int(item) + 1 for item in item_seq[1:]]
        labels.extend([self.ignored_label] * pad_lens)

        return input_ids, attention_mask, labels, seq_lens

    def _tokenize_later_items(self, item_seq: list, pad_labels: bool = True) -> tuple:
        random.shuffle(item_seq)
        mid_index = len(item_seq) // 2
        input_ids = [int(item) + 1 for item in item_seq[:mid_index]]
        seq_lens = len(input_ids)
        attention_mask = [1] * seq_lens
        labels = [self.ignored_label] * seq_lens
        labels.extend([int(item) + 1 for item in item_seq[mid_index:]])

        pad_lens = self.max_token_seq_len - seq_lens
        input_ids.extend([0] * pad_lens)
        attention_mask.extend([0] * pad_lens)
        labels.extend([self.ignored_label] * (self.max_token_seq_len - len(labels)))
        return input_ids, attention_mask, labels, seq_lens

    def tokenize_function(self, example: dict, split: str) -> dict:
        max_item_seq_len = self.max_token_seq_len
        item_seq = example['item_seq'][0]
        if split == 'train':
            n_return_examples = max(len(item_seq) - 1, 1)
            all_input_ids, all_attention_mask, all_labels, all_seq_lens = [], [], [], []
            for i in range(n_return_examples):
                cur_item_seq = item_seq[:i + 2]
                input_ids, attention_mask, labels, seq_lens = self._tokenize_later_items(
                    cur_item_seq[-(max_item_seq_len + 1):]
                )
                all_input_ids.append(input_ids)
                all_attention_mask.append(attention_mask)
                all_labels.append(labels)
                all_seq_lens.append(seq_lens)
            return {
                'input_ids': all_input_ids,
                'attention_mask': all_attention_mask,
                'labels': all_labels,
                'seq_lens': all_seq_lens,
            }
        else:
            item_seq = item_seq[:self.config['seq_len']]
            input_ids, attention_mask, labels, seq_lens = self._tokenize_later_items(
                item_seq=item_seq[-(max_item_seq_len + 1):],
                pad_labels=False
            )
            return {
                'input_ids': [input_ids],
                'attention_mask': [attention_mask],
                'labels': [labels],
                'seq_lens': [seq_lens]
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
        return self.config['seq_len']

