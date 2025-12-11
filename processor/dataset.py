import random
import os
import torch
import json
import ast
from PIL import Image
from torch.utils.data import Dataset, DataLoader
from transformers import BertTokenizer
from torchvision import transforms
import logging
import json
logger = logging.getLogger(__name__)

class NERProcessor(object):
    def __init__(self, data_path, bert_name) -> None:
        self.data_path = data_path
        # Prefer a local tokenizer path if provided via env var or if the given bert_name is a valid path.
        bert_local = os.environ.get('BERT_LOCAL')
        if bert_local and os.path.exists(bert_local):
            bert_name_to_use = os.path.abspath(bert_local)
        elif bert_name and os.path.exists(bert_name):
            bert_name_to_use = os.path.abspath(bert_name)
        else:
            bert_name_to_use = bert_name

        # If we're using a local path, avoid network calls to the HuggingFace Hub
        local_only = os.path.exists(bert_name_to_use) if bert_name_to_use is not None else False
        try:
            if local_only:
                self.tokenizer = BertTokenizer.from_pretrained(bert_name_to_use, do_lower_case=True, local_files_only=True)
            else:
                self.tokenizer = BertTokenizer.from_pretrained(bert_name_to_use, do_lower_case=True)
        except Exception:
            # Fallback: try without local_files_only in case of older transformers
            self.tokenizer = BertTokenizer.from_pretrained(bert_name_to_use, do_lower_case=True)

    def load_from_file(self, mode="train", sample_ratio=1.0):
        """
        mode: dataset mode. Defaults to "train"
        sample_ratio: sample ratio in low resouce. Defaults to 1.0
        """
        load_file = self.data_path[mode]
        logger.info("Loading data from {}".format(load_file))

        # split text and img id
        with open(load_file, "r", encoding="utf-8") as f:
            lines = f.readlines()
            raw_words, raw_targets = [], []
            raw_word, raw_target = [], []
            imgs = []
            imgs_dif = []
            for line in lines:
                if line.startswith("IMGID:"):
                    img_id = line.strip().split('IMGID:')[1] + '.jpg'
                    img_id_dif = line + '.png'
                    imgs.append(img_id)
                    imgs_dif.append(img_id_dif)
                    continue
                if line != "\n":
                    raw_word.append(line.split('\t')[0])
                    label = line.split('\t')[1][:-1]
                    if 'OTHER' in label:
                        label = label[:2] + 'MISC'
                    raw_target.append(label)
                else:
                    raw_words.append(raw_word)
                    raw_targets.append(raw_target)
                    raw_word, raw_target = [], []
        assert len(raw_words) == len(raw_targets) == len(imgs) == len(imgs_dif), "{}, {}, {}, {}".format(len(raw_words), len(raw_targets), len(imgs), len(imgs_dif))

        # load visual objects from original and generated images
        aux_path = self.data_path[mode+"_auximgs"]
        aux_imgs = torch.load(aux_path)
        aux_path_dif = self.data_path[mode+"_auximgs_dif"]
        aux_imgs_dif = torch.load(aux_path_dif)

        # load weak correlation between text and original image
        with open(self.data_path['%s_weak_ori'%mode], 'r', encoding='utf-8') as f_rel:
            lines = f_rel.readlines()
            weak_ori = {}
            for line in lines:
                img_id_key, score = line.split('	')[0], float(line.split('	')[1].replace('\n', ''))
                weak_ori[img_id_key] = score

        # load strong correlation between text and original image
        with open(self.data_path['%s_strong_ori'%mode], 'r', encoding='utf-8') as f_rel:
            lines = f_rel.readlines()
            strong_ori = {}
            for line in lines:
                img_id_key, score = line.split('	')[0], float(line.split('	')[1].replace('\n', ''))
                strong_ori[img_id_key] = score

        # load weak correlation between text and generated image
        with open(self.data_path['%s_weak_dif'%mode], 'r', encoding='utf-8') as f_rel:
            lines = f_rel.readlines()
            weak_dif = {}
            for line in lines:
                img_id_key, score = line.split('	')[0], float(line.split('	')[1].replace('\n', ''))
                weak_dif[img_id_key] = score

        # load strong correlation between text and generated image
        with open(self.data_path['%s_strong_dif'%mode], 'r', encoding='utf-8') as f_rel:
            lines = f_rel.readlines()
            strong_dif = {}
            for line in lines:
                img_id_key, score = line.split('	')[0], float(line.split('	')[1].replace('\n', ''))
                strong_dif[img_id_key] = score

        # load phrases for visual objects detection
        with open(self.data_path['%s_grounding_text'%mode], 'r', encoding='utf-8') as f_ner_phrase_text:
            data_phrase_text = json.load(f_ner_phrase_text)

        # load pre-generated captions (used as supplemental text)
        data_captions = {}
        if '%s' % 'captions' in self.data_path and self.data_path.get('captions', None) is not None:
            try:
                with open(self.data_path['captions'], 'r', encoding='utf-8') as f_cap:
                    data_captions = json.load(f_cap)
            except Exception as e:
                logger.warning("Failed to load captions file {}: {}".format(self.data_path.get('captions', ''), e))

        # sample data, only for low-resource
        if sample_ratio != 1.0:
            sample_indexes = random.choices(list(range(len(raw_words))), k=int(len(raw_words)*sample_ratio))
            sample_raw_words = [raw_words[idx] for idx in sample_indexes]
            sample_raw_targets = [raw_targets[idx] for idx in sample_indexes]
            sample_imgs = [imgs[idx] for idx in sample_indexes]
            imgs_dif = [imgs_dif[idx] for idx in sample_indexes]

            assert len(sample_raw_words) == len(sample_raw_targets) == len(sample_imgs), "{}, {}, {}".format(len(sample_raw_words), len(sample_raw_targets), len(sample_imgs))
            return {"words": sample_raw_words, "targets": sample_raw_targets, "imgs": sample_imgs, "aux_imgs":aux_imgs, 'imgs_dif': imgs_dif, 'aux_imgs_dif': aux_imgs_dif, 'weak_ori':weak_ori, 'strong_ori':strong_ori,
                'weak_dif':weak_dif, 'strong_dif':strong_dif, 'phrase_text':data_phrase_text, 'captions': data_captions}

        return {"words": raw_words, "targets": raw_targets, "imgs": imgs, "aux_imgs":aux_imgs, 'imgs_dif': imgs_dif, 'aux_imgs_dif': aux_imgs_dif, 'weak_ori':weak_ori, 'strong_ori':strong_ori,
            'weak_dif':weak_dif, 'strong_dif':strong_dif, 'phrase_text':data_phrase_text, 'captions': data_captions}

    # transform labels to numbers
    def get_label_mapping(self):
        LABEL_LIST = ["O", "B-MISC", "I-MISC", "B-PER", "I-PER", "B-ORG", "I-ORG", "B-LOC", "I-LOC", "X", "[CLS]", "[SEP]"]
        label_mapping = {label:idx for idx, label in enumerate(LABEL_LIST, 1)}
        label_mapping["PAD"] = 0
        return label_mapping


class NERDataset(Dataset):
    def __init__(self, processor, transform, img_path=None, aux_img_path=None, img_path_dif=None,
                 max_seq=40, sample_ratio=1, mode='train', ignore_idx=0) -> None:
        """
        processor: NERProcessor
        transform: image transformation operation
        img_path: the loading path for original images
        aux_img_path: the loading path for visual objects extracted from original images
        img_path_dif: the loading path for generated images
        max_seq: the max length for input text
        sample_ratio: sample ratio in low resouce. Defaults to 1.0
        mode: dataset mode. Defaults to "train"
        ignore_idx: the index for padding tokens
        """
        self.processor = processor
        self.transform = transform
        self.data_dict = processor.load_from_file(mode, sample_ratio)
        self.tokenizer = processor.tokenizer
        self.label_mapping = processor.get_label_mapping()
        self.max_seq = max_seq
        self.ignore_idx = ignore_idx
        self.img_path = img_path
        self.aux_img_path = aux_img_path[mode] if aux_img_path is not None else None
        self.img_path_dif = img_path_dif
        self.mode = mode
        self.sample_ratio = sample_ratio

    def __len__(self):
        return len(self.data_dict['words'])

    def __getitem__(self, idx):
        # get input text, labels and two kinds of images
        word_list, label_list, img, img_dif = self.data_dict['words'][idx], self.data_dict['targets'][idx], self.data_dict['imgs'][idx], self.data_dict['imgs_dif'][idx]
        # get correlation coefficient
        weak_ori, weak_dif, strong_ori, strong_dif = self.data_dict['weak_ori'][img], self.data_dict['weak_dif'][img], self.data_dict['strong_ori'][img], self.data_dict['strong_dif'][img]
        # get phrases for visual objects detection
        phrase_text = self.data_dict['phrase_text'][img]

        # text processing by BERT
        tokens, labels = [], []
        for i, word in enumerate(word_list):
            token = self.tokenizer.tokenize(word)
            tokens.extend(token)
            label = label_list[i]
            for m in range(len(token)):
                if m == 0:
                    labels.append(self.label_mapping[label])
                else:
                    labels.append(self.label_mapping["X"])
        if len(tokens) >= self.max_seq - 1:
            tokens = tokens[0:(self.max_seq - 2)]
            labels = labels[0:(self.max_seq - 2)]
        # build combined input: [CLS] text [SEP] caption [SEP]
        cls_id = self.tokenizer.cls_token_id
        sep_id = self.tokenizer.sep_token_id
        pad_id = self.tokenizer.pad_token_id

        # text tokens (we already tokenized to `tokens` above)
        ids_text = self.tokenizer.convert_tokens_to_ids(tokens)

        # caption tokens (from pre-generated captions), truncated to caption generation max length (30)
        caption_text = ''
        try:
            caption_text = self.data_dict.get('captions', {}).get(img.replace('.jpg', ''), '')
        except:
            caption_text = ''
        caption_tokens = []
        if caption_text:
            caption_tokens = self.tokenizer.tokenize(caption_text)
        ids_caption = self.tokenizer.convert_tokens_to_ids(caption_tokens) if len(caption_tokens) > 0 else []

        # ensure combined length fits within max_seq; prioritize preserving text tokens
        max_seq = self.max_seq
        # reserve: [CLS] + text + [SEP] + caption + [SEP]
        max_caption_allowed = max_seq - (len(ids_text) + 3)
        if max_caption_allowed < 0:
            # need to truncate text to fit at least 0 caption tokens
            allowed_text_len = max_seq - 3
            ids_text = ids_text[:allowed_text_len]
            # also truncate labels accordingly
            labels = labels[:allowed_text_len]
            max_caption_allowed = 0

        # apply caption length cap (caption generation used 30)
        caption_cap = 30
        max_caption_allowed = min(max_caption_allowed, caption_cap)
        ids_caption = ids_caption[:max_caption_allowed]

        # assemble input ids and token type ids
        input_ids = [cls_id] + ids_text + [sep_id] + ids_caption + [sep_id]
        token_type_ids = [0] * (1 + len(ids_text) + 1) + [1] * (len(ids_caption) + 1)
        attention_mask = [1] * len(input_ids)

        # pad to max_seq
        pad_len = max_seq - len(input_ids)
        if pad_len > 0:
            input_ids = input_ids + [pad_id] * pad_len
            token_type_ids = token_type_ids + [0] * pad_len
            attention_mask = attention_mask + [0] * pad_len

        # build labels aligned to text tokens; caption positions use ignore_idx
        labels = [self.label_mapping["[CLS]"]] + labels + [self.label_mapping["[SEP]"]]
        # number of positions already in labels; need to pad to max_seq
        labels_pad_len = max_seq - len(labels)
        labels = labels + [self.ignore_idx] * labels_pad_len

        # image process (support case without generated/diff images)
        if self.img_path is not None:
            # fine-grained image feature processing (original image)
            img_path = os.path.join(self.img_path, img)
            try:
                image = Image.open(img_path).convert('RGB')
                image = self.transform(image)
            except:
                image = torch.zeros((3, 224, 224))

            # initialize placeholders for diffusion/generated images
            image_dif = torch.zeros((3, 224, 224))
            aux_imgs_dif = torch.stack([torch.zeros((3, 224, 224)) for _ in range(3)], dim=0)

            # coarse-grained image feature processing (original auxiliary images)
            if self.aux_img_path is not None:
                aux_imgs = []
                aux_img_paths = []
                if img in self.data_dict['aux_imgs']:
                    aux_img_paths = self.data_dict['aux_imgs'][img]
                    aux_img_paths = [os.path.join(self.aux_img_path, path) for path in aux_img_paths]
                for i in range(min(3, len(aux_img_paths))):
                    try:
                        aux_img = Image.open(aux_img_paths[i]).convert('RGB')
                        aux_img = self.transform(aux_img)
                        aux_imgs.append(aux_img)
                    except:
                        aux_imgs.append(torch.zeros((3, 224, 224)))

                # visual objects padding
                for i in range(3-len(aux_img_paths)):
                    aux_imgs.append(torch.zeros((3, 224, 224)))
                aux_imgs = torch.stack(aux_imgs, dim=0)
                assert len(aux_imgs) == 3

            # if generated images path provided, try to load and crop aux dif objects
            if self.img_path_dif is not None:
                try:
                    img_path_dif = os.path.join(self.img_path_dif, img_dif)
                    try:
                        image_dif = Image.open(img_path_dif).convert('RGB')
                    except:
                        image_dif = Image.open(img_path_dif.replace('\n', '')).convert('RGB')
                    image_dif = self.transform(image_dif)
                except:
                    image_dif = torch.zeros((3, 224, 224))

                aux_imgs_dif = []
                for i in range(3):
                    try:
                        if len(self.data_dict['aux_imgs_dif'][img_dif.replace('\n', '')]) > i:
                            xy = self.data_dict['aux_imgs_dif'][img_dif.replace('\n', '')][i].tolist()
                            aux_img_dif = image_dif.crop((xy[0], xy[1], xy[2], xy[3]))
                            img_features_dif = self.transform(aux_img_dif)
                            aux_imgs_dif.append(img_features_dif)
                        else:
                            aux_imgs_dif.append(torch.zeros((3, 224, 224)))
                    except:
                        aux_imgs_dif.append(torch.zeros((3, 224, 224)))

                for i in range(3-len(aux_imgs_dif)):
                    aux_imgs_dif.append(torch.zeros((3, 224, 224)))
                aux_imgs_dif = torch.stack(aux_imgs_dif, dim=0)
                assert len(aux_imgs_dif) == 3

            weight = [weak_ori, strong_ori, weak_dif, strong_dif]

            # always return a consistent tuple: combined input ids, token_type_ids, attention_mask, labels,
            # original image, aux_imgs, image_dif (placeholder if none), aux_imgs_dif, weight
            return torch.tensor(input_ids), torch.tensor(token_type_ids), torch.tensor(
                attention_mask), torch.tensor(labels), image, aux_imgs, image_dif, aux_imgs_dif, torch.tensor(weight)

        assert len(input_ids) == len(token_type_ids) == len(attention_mask) == len(labels)
        return torch.tensor(input_ids), torch.tensor(attention_mask), torch.tensor(labels)
