import torch
import os
from torch import nn
import torch.nn.functional as F
try:
    from torchcrf import CRF
except Exception:
    try:
        from TorchCRF import CRF
    except Exception:
        CRF = None
        print("Warning: CRF backend not available (torchcrf import failed). Falling back to CrossEntropyLoss.")
from .modeling_bert import BertModel
from transformers.modeling_outputs import TokenClassifierOutput
from torchvision.models import resnet50
import timm
import math
import transformers
import numpy as np


class TMR_NERModel(nn.Module):
    def __init__(self, label_list, args):
        """
        label_list: the list of target labels
        args: argparse
        """
        super(TMR_NERModel, self).__init__()
        self.args = args
        # Load BERT: prefer a local path provided via args or env var to avoid network access
        bert_local = getattr(args, 'bert_local', None) or os.environ.get('BERT_LOCAL')
        if bert_local and os.path.exists(bert_local):
            try:
                self.bert = BertModel.from_pretrained(bert_local)
                print(f"Loaded BERT from local path: {bert_local}")
            except Exception as e:
                print(f"Failed to load local BERT at {bert_local}: {e}; falling back to '{args.bert_name}'")
                self.bert = BertModel.from_pretrained(args.bert_name)
        else:
            self.bert = BertModel.from_pretrained(args.bert_name)  # get the pre-trained BERT model for the text
        self.bert_config = self.bert.config
        self.image2token_emb = 1024

        # Create ResNet model and load local checkpoint if provided (avoid network download)
        resnet_local = getattr(args, 'resnet_local', None) or os.environ.get('RESNET_LOCAL')
        self.model_resnet50 = timm.create_model('resnet101', pretrained=False)
        if resnet_local and os.path.isfile(resnet_local):
            try:
                state = torch.load(resnet_local, map_location='cpu')
                # some checkpoints wrap weights under 'state_dict'
                if isinstance(state, dict) and 'state_dict' in state:
                    state = state['state_dict']
                # try loading; allow non-strict in case keys differ
                self.model_resnet50.load_state_dict(state, strict=False)
                print(f"Loaded ResNet checkpoint from: {resnet_local}")
            except Exception as e:
                print(f"Failed to load ResNet checkpoint {resnet_local}: {e}; using default random/init weights")

        self.num_labels = len(label_list)  # the number of target labels
        # initialize CRF if available, otherwise prepare CrossEntropy fallback
        ignore_idx = getattr(args, 'ignore_idx', 0)
        if CRF is not None:
            # Try to initialize with common signatures; create thin wrappers for decode/loss
            initialized = False
            try:
                # try common modern signature
                crf_obj = CRF(self.num_labels, batch_first=True)
                self.crf = crf_obj
                # wrappers that assume batch_first=True
                self._crf_dec_fn = lambda emissions, mask: self.crf.decode(emissions, mask=mask)
                self._crf_loss_fn = lambda emissions, labels, mask: -1 * self.crf(emissions, labels, mask=mask, reduction='sum')
                initialized = True
            except TypeError:
                try:
                    # try older signature without batch_first; wrap to transpose tensors
                    crf_obj = CRF(self.num_labels)
                    self.crf = crf_obj
                    def _decode_old(emissions, mask):
                        # emissions: (batch, seq, num_labels) -> (seq, batch, num_labels)
                        e = emissions.permute(1, 0, 2).contiguous()
                        m = mask.permute(1, 0).contiguous()
                        return self.crf.decode(e, mask=m)
                    def _loss_old(emissions, labels, mask):
                        e = emissions.permute(1, 0, 2).contiguous()
                        l = labels.permute(1, 0).contiguous() if labels is not None else None
                        m = mask.permute(1, 0).contiguous()
                        return -1 * self.crf(e, l, mask=m, reduction='sum')
                    self._crf_dec_fn = _decode_old
                    self._crf_loss_fn = _loss_old
                    initialized = True
                except Exception:
                    initialized = False
            if not initialized:
                # give up on CRF and use CE fallback
                self.crf = None
                self.ce_loss = nn.CrossEntropyLoss(ignore_index=ignore_idx, reduction='sum')
            else:
                self.ce_loss = None
        else:
            self.crf = None
            self.ce_loss = nn.CrossEntropyLoss(ignore_index=ignore_idx, reduction='sum')
        # logging about CRF availability and supported methods
        if self.crf is not None:
            decode_candidates = [n for n in ('decode', 'viterbi_decode', 'viterbi_tags', 'viterbi', 'predict') if hasattr(self.crf, n)]
            loss_candidates = [n for n in ('__call__', 'forward', 'loss', 'neg_log_likelihood', 'log_likelihood') if hasattr(self.crf, n)]
            print(f"CRF initialized. decode methods present: {decode_candidates}; loss methods present: {loss_candidates}")
        else:
            print("CRF not available; using CrossEntropyLoss fallback.")
        self.fc = nn.Linear(1000, self.num_labels)
        self.dropout = nn.Dropout(0.4)

        self.linear_extend_pic = nn.Linear(self.bert.config.hidden_size, self.args.max_seq*self.image2token_emb)
        self.linear_pic = nn.Linear(2048, self.bert.config.hidden_size)
        # project attended image vector per text token to image-token embedding
        self.linear_pic_token = nn.Linear(self.bert.config.hidden_size, self.image2token_emb)

        # the attention mechanism for fine-grained features
        self.linear_q_fine = nn.Linear(self.bert.config.hidden_size, self.bert.config.hidden_size)
        self.linear_k_fine = nn.Linear(self.bert.config.hidden_size, self.bert.config.hidden_size)
        self.linear_v_fine = nn.Linear(self.bert.config.hidden_size, self.bert.config.hidden_size)

        # the attention mechanism for coarse-grained features
        self.linear_q_coarse = nn.Linear(self.bert.config.hidden_size, self.bert.config.hidden_size)
        self.linear_k_coarse = nn.Linear(self.bert.config.hidden_size, self.bert.config.hidden_size)
        self.linear_v_coarse = nn.Linear(self.bert.config.hidden_size, self.bert.config.hidden_size)

        self.combine_linear = nn.Linear(self.bert.config.hidden_size + self.image2token_emb, 1000)

    def forward(self, input_ids=None, token_type_ids=None, attention_mask=None, labels=None, images=None, aux_imgs=None,
                images_dif=None, aux_images_dif=None, weight=None):
        """
        input_ids: the ids of tokens from input text
        attention_mask: the attention mask for the token list
        labels: the ground truth
        images: the original images from the dataset
        aux_images: the visual objects from the original images
        images_dif: the generated images from stable-diffusion
        aux_images_dif: the visual objects from the generated images
        weight: the correlation coefficient between text and two types of images
        input_ids_phrase: the ids of tokens from phrases used for visual objects detection
        attention_mask_phrase: the attention mask for input_ids_phrase
        """

        # process only original images (fine-grained and coarse-grained)
        feature_OriImg_FineGrained = self.model_resnet50.forward_features(images)
        feature_OriImg_CoarseGrained = self.model_resnet50.forward_features(aux_imgs.reshape(-1, 3, 224, 224))

        pic_ori = torch.reshape(feature_OriImg_FineGrained, (-1, 2048, 49))
        pic_ori = torch.transpose(pic_ori, 1, 2)
        pic_ori = torch.reshape(pic_ori, (-1, 49, 2048))
        pic_ori = self.linear_pic(pic_ori)
        pic_ori_ = torch.sum(pic_ori, dim=1)

        pic_ori_objects = torch.reshape(feature_OriImg_CoarseGrained, (-1, 2048, 49))
        pic_ori_objects = torch.transpose(pic_ori_objects, 1, 2)
        pic_ori_objects = torch.reshape(pic_ori_objects, (-1, 3, 49, 2048))
        pic_ori_objects = torch.sum(pic_ori_objects, dim=2)
        pic_ori_objects = self.linear_pic(pic_ori_objects)
        pic_ori_objects_ = torch.sum(pic_ori_objects, dim=1)

        # single BERT call on combined sequence [CLS] text [SEP] caption [SEP]
        # token_type_ids indicates 0 for text segment and 1 for caption segment
        output_all = self.bert(input_ids, attention_mask, token_type_ids=token_type_ids)
        hidden_all = output_all['last_hidden_state']  # (batch, seq, hidden)

        # Cross-attention: use combined text+caption hidden states as Query, image regions as Key/Value
        # Build queries from hidden_all
        q_text = self.linear_q_fine(hidden_all)  # (batch, seq, hidden)

        # Keys/values from original image regions
        k_ori = self.linear_k_fine(pic_ori)  # (batch, n_regions, hidden)
        v_ori = self.linear_v_fine(pic_ori)
        att_img_ori_per_token = self.att(q_text, k_ori, v_ori)  # (batch, seq, hidden)

        # optionally include coarse-grained object features by concatenation
        try:
            if pic_ori_objects is not None:
                # pic_ori_objects: (batch, 3, hidden) -> concatenate to k_ori/v_ori along region dim
                k_ori_full = torch.cat([k_ori, pic_ori_objects], dim=1)
                v_ori_full = torch.cat([v_ori, pic_ori_objects], dim=1)
                att_img_ori_per_token = self.att(q_text, k_ori_full, v_ori_full)
        except Exception:
            pass

        # project attended image vectors per token to image-token embedding size
        pic_ori_token = torch.tanh(self.linear_pic_token(att_img_ori_per_token))  # (batch, seq, image2token_emb)

        # combine text hidden and per-token image embeddings (only original images)
        emissions = self.fc(torch.relu(self.combine_linear(torch.cat([hidden_all, pic_ori_token], dim=-1))))

        # build CRF mask: only original text tokens (token_type_ids == 0) and non-padded positions
        crf_mask = None
        if token_type_ids is not None and attention_mask is not None:
            crf_mask = ((token_type_ids == 0) & (attention_mask == 1))
        elif attention_mask is not None:
            crf_mask = (attention_mask == 1)
        else:
            # fallback to all ones
            crf_mask = torch.ones(emissions.size()[:2], dtype=torch.bool, device=emissions.device)

        # classification using CRF if available; otherwise use CrossEntropy fallback
        loss = None
        if self.crf is not None:
            # try several possible decode/loss method names to support different CRF packages
            def try_crf_decode(emissions, mask):
                candidates = ['decode', 'viterbi_decode', 'viterbi_tags', 'viterbi', 'predict']
                last_exc = None
                for name in candidates:
                    fn = getattr(self.crf, name, None)
                    if fn is None:
                        continue
                    try:
                        return fn(emissions, mask)
                    except TypeError:
                        try:
                            return fn(emissions)
                        except Exception as e:
                            last_exc = e
                    except Exception as e:
                        last_exc = e
                # fallback: try wrappers created earlier if any
                if hasattr(self, '_crf_dec_fn'):
                    try:
                        return self._crf_dec_fn(emissions, mask)
                    except Exception:
                        pass
                # final fallback -> argmax decode
                preds = emissions.argmax(dim=-1)
                out = []
                for i in range(preds.size(0)):
                    seq_preds = []
                    for j in range(preds.size(1)):
                        if mask is None or mask[i, j]:
                            seq_preds.append(int(preds[i, j].item()))
                    out.append(seq_preds)
                return out

            def try_crf_loss(emissions, labels, mask):
                candidates = ['__call__', 'forward', 'loss', 'neg_log_likelihood', 'log_likelihood']
                for name in candidates:
                    fn = getattr(self.crf, name, None)
                    if fn is None:
                        continue
                    try:
                        res = -1 * fn(emissions, labels, mask=mask)
                        if torch.is_tensor(res) and res.numel() > 1:
                            return res.sum()
                        return res
                    except TypeError:
                        try:
                            res = -1 * fn(emissions, labels, mask)
                            if torch.is_tensor(res) and res.numel() > 1:
                                return res.sum()
                            return res
                        except TypeError:
                            try:
                                res = -1 * fn(emissions, labels)
                                if torch.is_tensor(res) and res.numel() > 1:
                                    return res.sum()
                                return res
                            except Exception:
                                pass
                    except Exception:
                        pass
                # fallback to wrapper if present
                if hasattr(self, '_crf_loss_fn'):
                    try:
                        res = self._crf_loss_fn(emissions, labels, mask)
                        if torch.is_tensor(res) and res.numel() > 1:
                            return res.sum()
                        return res
                    except Exception:
                        pass
                # final fallback -> CrossEntropyLoss
                if self.ce_loss is not None:
                    bsz, seq_len, n_labels = emissions.size()
                    return self.ce_loss(emissions.view(-1, n_labels), labels.view(-1))
                # if nothing works, raise
                raise RuntimeError('No suitable CRF loss method found and no CE fallback available')

            logits = try_crf_decode(emissions, mask=crf_mask.byte())
            if labels is not None:
                loss = try_crf_loss(emissions, labels, mask=crf_mask.byte())
        else:
            # CrossEntropyLoss expects (N, C) and (N,), flatten batch and seq dims
            if labels is not None and self.ce_loss is not None:
                bsz, seq_len, n_labels = emissions.size()
                emissions_flat = emissions.view(-1, n_labels)
                labels_flat = labels.view(-1)
                loss = self.ce_loss(emissions_flat, labels_flat)
            # simple argmax decode and filter by crf_mask
            with torch.no_grad():
                preds = emissions.argmax(dim=-1)  # (batch, seq)
                logits = []
                for i in range(preds.size(0)):
                    seq_preds = []
                    for j in range(preds.size(1)):
                        if crf_mask is None or crf_mask[i, j]:
                            seq_preds.append(int(preds[i, j].item()))
                    logits.append(seq_preds)
        return TokenClassifierOutput(
            loss=loss,
            logits=logits
        )

    # the attention mechanism
    def att(self, query, key, value):
        d_k = query.size(-1)

        scores = torch.matmul(
            query, key.transpose(-2, -1)
        ) / math.sqrt(d_k)  # (5,50)
        att_map = F.softmax(scores, dim=-1)

        return torch.matmul(att_map, value)

    def init_weights(self, module):
        """ Initialize the weights.
        """
        if isinstance(module, (nn.Linear, nn.Embedding)):
            module.weight.data.normal_(sum=0.0, std=0.05)



