import os
import sys
import argparse
import torch
from torchvision import transforms
from PIL import Image

from run import DATA_PATH, IMG_PATH, AUX_PATH, set_seed
from processor.dataset import NERProcessor
from models.bert_model import TMR_NERModel


def build_inputs_from_text(tokenizer, text, caption_text='', max_seq=128, caption_cap=30):
    # split text into words (dataset uses per-word tokens), basic whitespace split
    words = text.strip().split()
    tokens = []
    for w in words:
        tks = tokenizer.tokenize(w)
        tokens.extend(tks)

    # truncate text if necessary (reserve space for at least [CLS],[SEP],[SEP])
    ids_text = tokenizer.convert_tokens_to_ids(tokens)
    ids_caption = []
    if caption_text:
        cap_tokens = tokenizer.tokenize(caption_text)
        ids_caption = tokenizer.convert_tokens_to_ids(cap_tokens)

    cls_id = tokenizer.cls_token_id
    sep_id = tokenizer.sep_token_id
    pad_id = tokenizer.pad_token_id

    max_caption_allowed = max_seq - (len(ids_text) + 3)
    if max_caption_allowed < 0:
        allowed_text_len = max_seq - 3
        ids_text = ids_text[:allowed_text_len]
    max_caption_allowed = max_caption_allowed if max_caption_allowed > 0 else 0
    max_caption_allowed = min(max_caption_allowed, caption_cap)
    ids_caption = ids_caption[:max_caption_allowed]

    input_ids = [cls_id] + ids_text + [sep_id] + ids_caption + [sep_id]
    token_type_ids = [0] * (1 + len(ids_text) + 1) + [1] * (len(ids_caption) + 1)
    attention_mask = [1] * len(input_ids)

    pad_len = max_seq - len(input_ids)
    if pad_len > 0:
        input_ids = input_ids + [pad_id] * pad_len
        token_type_ids = token_type_ids + [0] * pad_len
        attention_mask = attention_mask + [0] * pad_len

    return torch.tensor(input_ids).unsqueeze(0), torch.tensor(token_type_ids).unsqueeze(0), torch.tensor(attention_mask).unsqueeze(0), tokens


def load_image(img_path, transform):
    try:
        image = Image.open(img_path).convert('RGB')
        image = transform(image)
    except Exception:
        image = torch.zeros((3, 224, 224))
    return image


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument('--dataset_name', default='twitter15')
    p.add_argument('--bert_name', default='bert-base-uncased')
    p.add_argument('--text', required=True, help='input text')
    p.add_argument('--image', required=True, help='path to single image file')
    p.add_argument('--caption', default='', help='optional caption text to append')
    p.add_argument('--max_seq', default=128, type=int)
    p.add_argument('--device', default='cuda')
    p.add_argument('--load_path', default=None, help='path to model checkpoint (optional)')
    p.add_argument('--bert_local', default=None)
    p.add_argument('--resnet_local', default=None)
    p.add_argument('--debug', action='store_true', help='print debug info (token ids, pred indices, alternative mappings)')
    return p.parse_args()


def main():
    args = parse_args()
    data_path = DATA_PATH[args.dataset_name]

    set_seed(1)

    transform = transforms.Compose([
        transforms.Resize(256),
        transforms.CenterCrop(224),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])

    # initialize processor to get tokenizer and label mapping
    processor = NERProcessor(data_path, args.bert_name)
    tokenizer = processor.tokenizer
    label_mapping = processor.get_label_mapping()
    label_map = {idx: label for label, idx in label_mapping.items()}
    label_list = list(label_mapping.keys())
    # label_map maps numeric ids (as in label_mapping values) -> label names
    # but model outputs may be 0-based indices aligned with label_list order.
    # Provide a robust mapper that handles both cases.
    def map_pred_to_label(p):
        p = int(p)
        if p in label_map:
            return label_map[p]
        if 0 <= p < len(label_list):
            return label_list[p]
        return 'O'

    # build model args namespace
    model_args = argparse.Namespace(bert_name=args.bert_name, max_seq=args.max_seq, ignore_idx=processor.get_label_mapping().get('PAD', 0),
                                    bert_local=args.bert_local, resnet_local=args.resnet_local)

    model = TMR_NERModel(label_list, model_args)
    # load checkpoint if provided
    if args.load_path is not None:
        if not os.path.exists(args.load_path):
            print(f"Error: checkpoint not found at {args.load_path}. Please check the path and retry.")
            sys.exit(1)
        try:
            state = torch.load(args.load_path, map_location=args.device)
            try:
                model.load_state_dict(state)
                print(f"Loaded checkpoint from {args.load_path} (strict=True)")
            except Exception:
                model.load_state_dict(state, strict=False)
                print(f"Loaded checkpoint from {args.load_path} (strict=False)")
        except Exception as e:
            print(f"Warning: failed to load checkpoint {args.load_path}: {e}")
            sys.exit(1)
    model.to(args.device)
    model.eval()

    input_ids, token_type_ids, attention_mask, tokenized_text = build_inputs_from_text(tokenizer, args.text, args.caption, max_seq=args.max_seq)
    # load image
    image = load_image(args.image, transform)
    # aux imgs: three zero tensors to match model expectation
    aux_imgs = torch.stack([torch.zeros((3, 224, 224)) for _ in range(3)], dim=0)
    image_dif = torch.zeros((3, 224, 224))
    aux_imgs_dif = torch.stack([torch.zeros((3, 224, 224)) for _ in range(3)], dim=0)

    # move to device
    input_ids = input_ids.to(args.device)
    token_type_ids = token_type_ids.to(args.device)
    attention_mask = attention_mask.to(args.device)
    images = image.unsqueeze(0).to(args.device)
    aux_imgs = aux_imgs.unsqueeze(0).to(args.device)
    image_dif = image_dif.unsqueeze(0).to(args.device)
    aux_imgs_dif = aux_imgs_dif.unsqueeze(0).to(args.device)

    with torch.no_grad():
        output = model(input_ids=input_ids, token_type_ids=token_type_ids, attention_mask=attention_mask,
                       labels=None, images=images, aux_imgs=aux_imgs, images_dif=image_dif, aux_images_dif=aux_imgs_dif, weight=None)
        logits = output.logits

    # decode predictions
    if isinstance(logits, torch.Tensor):
        preds = logits.argmax(-1).detach().cpu().numpy()[0]
        # preds is full sequence length (maybe); get only positions where attention_mask==1 and token_type==0
        am = attention_mask.detach().cpu().numpy()[0]
        tt = token_type_ids.detach().cpu().numpy()[0]
        pred_labels = []
        tokens_out = []
        # Use input_ids -> convert_ids_to_tokens for exact alignment with model positions
        for i in range(1, len(am)):  # skip CLS at pos 0
            if am[i] == 0:
                break
            if tt[i] == 0:
                tok = tokenizer.convert_ids_to_tokens(int(input_ids[0, i].item()))
                tokens_out.append(tok)
                mapped = map_pred_to_label(preds[i])
                pred_labels.append(mapped)
                if args.debug:
                    # print token id, raw pred index and both mapping attempts for diagnosis
                    raw_idx = int(preds[i])
                    alt_map = label_list[raw_idx] if 0 <= raw_idx < len(label_list) else 'N/A'
                    print(f"DEBUG token_pos={i} tok={tok} token_id={int(input_ids[0,i].item())} raw_pred={raw_idx} mapped={mapped} alt_map={alt_map}")
    else:
        # list-of-lists decode; take first sequence
        seq_preds = logits[0]
        tokens_out = tokenized_text[:len(seq_preds)]
        pred_labels = [map_pred_to_label(p) for p in seq_preds]

    # Align subtoken predictions back to original whitespace-split words (preserve original casing)
    original_words = args.text.strip().split()

    # Ensure lengths match, truncate if necessary
    if len(pred_labels) < 1:
        print('No predictions produced.')
        return

    if args.debug:
        print('\nDEBUG: tokenized_text from build_inputs_from_text:')
        print(tokenized_text)
        print('DEBUG: tokens_out (from input_ids):')
        print(tokens_out)
        print('DEBUG: pred_labels (mapped):')
        print(pred_labels)
    # Filter out special labels that come from label list (e.g., [CLS], [SEP], PAD)
    special_labels = set(['[CLS]', '[SEP]', 'PAD'])
    filtered_pred_labels = [l for l in pred_labels if l not in special_labels]
    if args.debug:
        print('DEBUG: filtered_pred_labels (specials removed):')
        print(filtered_pred_labels)
    pred_labels = filtered_pred_labels
    if args.debug:
        print('DEBUG: original_words:')
        print(original_words)

    # Iterate original words and consume corresponding number of subtokens
    word_level_words = []
    word_level_labels = []
    idx = 0
    for ow in original_words:
        subs = tokenizer.tokenize(ow)
        if len(subs) == 0:
            # fallback: treat whole word as single token
            subs = [ow]
        # If remaining predicted subtokens fewer than expected, consume whatever left
        if idx >= len(pred_labels):
            break
        # take label of first subtoken as word label
        lab = pred_labels[idx]
        if lab is None or lab in ('X', '[CLS]', '[SEP]', 'PAD'):
            lab = 'O'
        word_level_words.append(ow)
        word_level_labels.append(lab)
        # advance by number of subtokens for this word; but don't go past available preds
        if args.debug:
            print(f"DEBUG consume word='{ow}' subs={subs} consume_count={len(subs)} next_idx_before={idx} next_idx_after={min(len(pred_labels), idx+len(subs))}")
        idx += len(subs)

    # Print results
    print('Input text:')
    print(args.text)
    print('\nWord-level prediction (word\tlabel):')
    for w, l in zip(word_level_words, word_level_labels):
        print(f"{w}\t{l}")


if __name__ == '__main__':
    main()
