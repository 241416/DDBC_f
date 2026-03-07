from typing import Any
import torch
import numpy as np
from scipy.optimize import linear_sum_assignment
import torch.nn.functional as F
import json
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.metrics.pairwise import cosine_distances
import matplotlib.pyplot as plt

class Evaluator:
    def __init__(self, config, tokenizer):
        self.config = config
        self.tokenizer = tokenizer
        self.metric2func = {
            'recall': self.recall_at_k,
            'precision': self.prec_at_k,
            'hit': self.hit_at_k,
            'hitf': self.hitf_at_k,
            'jaccard': self.jac_at_k,
            'oas': self.oas_at_k,
            'f1': self.f1_at_k 
        }
        self.cir = config['cir']
        self.maxk = max(config['topk'])
        if self.config['sent_emb_pca'] > 0:
            self.feature = np.load(f"/workspace/{config['dataset']}/{config['feature_type']}_pca.npy")
            self.feature = torch.tensor(self.feature, dtype=torch.float32)
        else:
            self.feature = torch.load(f"/workspace/{config['dataset']}/{config['feature_type']}.pt")
        

        self.id2token = json.load(open(f"/workspace/{config['dataset']}/{config['feature_type']}_token.json", 'r'))
        self.token2id = {tuple(v): k for k, v in self.id2token.items()}


    def f1_at_k(self,preds, k, labels):
        return 2*self.recall_at_k(preds, k, labels)*self.recall_at_k(preds,k,labels)/(self.recall_at_k(preds, k, labels)+self.recall_at_k(preds,k,labels))
    
    def hit_at_k(self, preds, k, labels):
        """
        if a sequence contains n items: return 1 if it does, 0 otherwise."
        """
        hits = [[] for _ in range(5)]
        for i in range(len(labels)):
            hit_count = [0, 0, 0, 0, 0]
            for j in range(k):
                pred_items = [tuple(row.tolist()) for row in preds[i][j]] 
                label_items = [tuple(row.tolist()) for row in labels[i]] 
                common_items = set(pred_items) & set(label_items)
                num_hits = len(common_items)

                for n in range(1, 6):  # hit_1 ~ hit_5
                    if num_hits >= n:
                        hit_count[n-1] = 1

            for c in range(5):
                hits[c].append(hit_count[c])

        return {
            "hit_1": torch.tensor(hits[0], dtype=torch.float32),
            "hit_2": torch.tensor(hits[1], dtype=torch.float32),
            "hit_3": torch.tensor(hits[2], dtype=torch.float32),
            "hit_4": torch.tensor(hits[3], dtype=torch.float32),
            "hit_5": torch.tensor(hits[4], dtype=torch.float32),
        }


    
    def hitf_at_k(self, preds, k, labels):
        """
        if it is completely correct: return 1 if all are correct, otherwise 0.
        """
        hitfs = []
        for i in range(len(labels)):
            hitf_count = 0
            for j in range(k):
                pred_set = set(tuple(x) for x in preds[i][j].tolist()) #x  
                label_set = set(tuple(x) for x in labels[i].tolist()) #x 
                if pred_set==label_set:
                    hitf_count=1
                    break
            hitfs.append(hitf_count)
        return {"hit_full": torch.tensor(hitfs, dtype=torch.float32)}

    def recall_at_k(self, preds, k, labels):
        """
        Proportion of ground-truth successfully predicted.
        """
        recalls = []
        for i in range(len(labels)):
            pred_set = set()
            for j in range(k):
                pred_set = pred_set | set(tuple(x) for x in preds[i][j].tolist()) #
            label_set = set(tuple(x) for x in labels[i].tolist()) #
            
            recall = len(pred_set & label_set)/len(label_set)         
            recalls.append(recall)
        return torch.tensor(recalls, dtype=torch.float32)




    def prec_at_k(self, preds, k, labels):
        """
        Number of correct predictions / number of predictions.
        """
        precs = []
        for i in range(len(labels)):
            pred_set = set()
            for j in range(k):
                pred_set = pred_set | set(tuple(x) for x in preds[i][j].tolist()) #
            label_set = set(tuple(x) for x in labels[i].tolist()) #
            prec = len(pred_set & label_set)/len(pred_set)
            precs.append(prec)
        return torch.tensor(precs, dtype=torch.float32)
        


    def jac_at_k(self, preds, k, labels):
        """
        Intersection over union.
        """
        jacs = []
        for i in range(len(labels)):
            pred_set = set()
            for j in range(k):
                pred_set = pred_set | set(tuple(x) for x in preds[i][j].tolist()) #x
            label_set = set(tuple(x) for x in labels[i].tolist()) #x
            jsc = len(pred_set & label_set)/len(pred_set | label_set)
            jacs.append(jsc)
        return torch.tensor(jacs, dtype=torch.float32)

    def hgd_dist(self, pred, label, distance_type='cosine'):
        pred_feat = self.token2feat2(pred)
        label_feat = self.token2feat2(label)
        

        if distance_type == 'cosine':
            pred_norm = pred_feat / pred_feat.norm(dim=1, keepdim=True)
            label_norm = label_feat / label_feat.norm(dim=1, keepdim=True)
            dist_matrix = 1 - pred_norm @ label_norm.T  # [n, n]
            dist_matrix = dist_matrix.cpu().numpy()  
        elif distance_type == 'l2':
            dist_matrix = torch.cdist(pred_feat, label_feat, p=2).cpu().numpy()
        else:
            raise ValueError("Unsupported distance type. Use 'cosine' or 'l2'.")

        row_ind, col_ind = linear_sum_assignment(dist_matrix)
        total_dist = dist_matrix[row_ind, col_ind].sum()
        
        return total_dist / len(pred)
    
    def token2feat2(self, item_list):
        """
        For each item list, each item consists of a sequence of tokens, corresponding to its feature.
        """
        result = torch.zeros(item_list.shape[0],self.feature.shape[1],dtype=self.feature.dtype)
        for i in range(item_list.shape[0]):
            result[i] = self.token2feat(item_list[i].tolist())
        return result
    
    def token2feat(self, token_list):
        """
        For each generated token sequence, return the corresponding feature.
        """

        result = torch.zeros(self.feature.shape[1],
                            dtype=self.feature.dtype)
        try:
            idx = int(self.token2id[tuple(token_list)])
            result = self.feature[idx]
        except:
            result = self.tokenizer._token_to_feature(token_list)
            if isinstance(result, np.ndarray):
                result = torch.from_numpy(result)

        return result.to(self.feature.device)

        
    def oas_at_k(self,preds,k,labels,distance_type="cosine"):
        max_list, min_list, mean_list, var_list = [], [], [], []

        for i in range(len(labels)):
            distances = []
            for j in range(k):
                dist = self.hgd_dist(preds[i][j],labels[i],distance_type)               
                distances.append(dist)
            distances = torch.tensor(distances, dtype=torch.float32)
            max_list.append(distances.max())
            min_list.append(distances.min())
            mean_list.append(distances.mean())
            var_list.append(distances.var())

        return {
            "oas_max": torch.tensor(max_list),
            "oas_min": torch.tensor(min_list),
            "oas_mean": torch.tensor(mean_list),
            "oas_var": torch.tensor(var_list)
        }

    
    def to_numpy(self,x):
        if isinstance(x, torch.Tensor):
            return x.detach().cpu().numpy()
        return x  

    def _if_generation_legal(self, sequence: torch.Tensor) -> torch.Tensor:
        reshaped = sequence

        legal_mask = torch.ones(1, dtype=torch.bool, device=sequence.device)

        mask0 = (reshaped[0] > 0) & (reshaped[0] <= 256)
        mask1 = (reshaped[1] > 256) & (reshaped[1] <= 256 * 2)
        mask2 = (reshaped[2] > 256 * 2) & (reshaped[2] <= 256 * 3)

        legal_mask = mask0 & mask1 & mask2
        return legal_mask
        
    def retrive_item(self,preds,labels):
        """
        besed on preds component semantic id, retrieve the item semantic id.
        1. candidate item pool(len(labels)*100): items in labels + randomly sampled items from the dataset
        2. preds component semantic id-->feature, candidate items sid-->feature, nearest neighbor search len(labels) items
        3. searched items' semantic id as preds and return
        """
        token_values_set = set(self.token2id.values())
        pred_items = np.zeros((preds.shape[0], preds.shape[1], labels.shape[1],labels.shape[2]), dtype=int)#]

        for i in range(len(labels)):
            label_items = set()
            for j in range(labels.shape[1]):
                label_items.add(self.token2id[tuple[Any, ...](labels[i][j].tolist())]) 
            remaining_items = token_values_set - label_items
                        
            for m in range(preds.shape[1]):
                candidate_items = list(label_items) + np.random.choice(list(remaining_items), size=len(labels[i])*99, replace=False).tolist()
                candidate_items = [int(id) for id in candidate_items]
                for k in range(preds.shape[2]):     
                    candidate_feature = self.feature[candidate_items].cpu().numpy()
                    
                    try:
                        comp_token = self.token2id[tuple(preds[i][m][k].tolist())] 
                        feature = self.feature[int(comp_token)] #int()
                    except:
                        feature = self.tokenizer._token_to_feature(preds[i][m][k].tolist()) #decup code is not listed
                    
                    similarities = cosine_similarity(
                        self.to_numpy(feature).reshape(1, -1),
                        self.to_numpy(candidate_feature)
                    )

                    similarities = similarities.flatten()   
                    
                    top_indices = np.argsort(-similarities)[:1]
                    top_candidates = [candidate_items[idx] for idx in top_indices]
                    # pred_items[i, m, k:(k+1)] = [x+1 for x in top_candidates]
                    pred_items[i, m, k:(k+1)] = [self.id2token[str(x)] for x in top_candidates]
 
                    for idx in sorted(top_indices, reverse=True):
                        candidate_items.pop(idx)
        return pred_items

            
    def count_legal(self,preds):
        return
        
        
    def calculate_metrics(self, preds, labels):     
        preds = preds[:,:,1:-1].reshape(preds.shape[0],1,-1,5) #
        preds = preds[:,:,:,1:]
        labels_item = labels[:,1:-1].reshape(labels.shape[0],-1,4)# ##   
        
        preds_item = self.retrive_item(preds, labels_item)
        
        results = {}
        for metric in self.config['metrics']:
            for k in self.config['topk']:
                metric_func = self.metric2func[metric]
                result = metric_func(preds_item, k, labels_item)
                
                if isinstance(result, dict):
                    for sub_metric, tensor in result.items():
                        results[f"{sub_metric}@{k}"] = tensor
                else:
                    results[f"{metric}@{k}"] = result

        return results

