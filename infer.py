import os
import argparse
import torch
from torch.utils.data import DataLoader
from torchvision import transforms

from run import DATA_PATH, IMG_PATH, AUX_PATH, set_seed
from processor.dataset import NERProcessor, NERDataset
from models.bert_model import TMR_NERModel
from seqeval.metrics import classification_report, f1_score


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument('--dataset_name', default='twitter15', type=str)
    parser.add_argument('--bert_name', default='bert-base-uncased', type=str)
    parser.add_argument('--batch_size', default=8, type=int)
    parser.add_argument('--load_path', default='./ckpt/test_1/best_model.pth', type=str)
    parser.add_argument('--device', default='cuda', type=str)
    parser.add_argument('--max_seq', default=128, type=int)
    parser.add_argument('--num_workers', default=4, type=int)
    parser.add_argument('--out', default='infer_results.txt', type=str, help='file to save report')
    return parser.parse_args()


def main():
    args = parse_args()
    data_path = DATA_PATH[args.dataset_name]
    img_path = IMG_PATH[args.dataset_name]
    aux_path = AUX_PATH[args.dataset_name]

    set_seed(1)

    transform = transforms.Compose([
        transforms.Resize(256),
        transforms.CenterCrop(224),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406],
                             std=[0.229, 0.224, 0.225])])

    # processor and dataset
    processor = NERProcessor(data_path, args.bert_name)
    test_dataset = NERDataset(processor, transform, img_path, aux_path, None, args.max_seq, mode='test')
    test_loader = DataLoader(test_dataset, batch_size=args.batch_size, shuffle=False,
                             num_workers=args.num_workers, pin_memory=True)

    label_mapping = processor.get_label_mapping()  # label -> idx
    label_map = {idx: label for label, idx in label_mapping.items()}
    label_list = list(label_mapping.keys())

    # build model and load checkpoint
    model = TMR_NERModel(label_list, args)
    state = torch.load(args.load_path, map_location=args.device)
    try:
        model.load_state_dict(state)
    except Exception:
        # try loading partial state dict
        model.load_state_dict(state, strict=False)
    model.to(args.device)
    model.eval()

    y_true, y_pred = [], []

    with torch.no_grad():
        for batch in test_loader:
            # move tensors to device, keep other objects as-is
            batch = tuple(t.to(args.device) if isinstance(t, torch.Tensor) else t for t in batch)
            input_ids, token_type_ids, attention_mask, labels, images, aux_imgs, images_dif, aux_imgs_dif, weight = batch

            output = model(input_ids=input_ids, token_type_ids=token_type_ids, attention_mask=attention_mask,
                           labels=None, images=images, aux_imgs=aux_imgs, images_dif=images_dif,
                           aux_images_dif=aux_imgs_dif, weight=weight)
            logits = output.logits

            # logits can be a tensor (when using CE) or a list of predicted label indices (when CRF.decode used)
            if isinstance(logits, torch.Tensor):
                preds = logits.argmax(-1).detach().cpu().numpy()
            else:
                preds = logits  # assume list-of-lists aligned with tokens

            label_ids = labels.detach().cpu().numpy()
            input_mask = attention_mask.detach().cpu().numpy()

            for row, mask_line in enumerate(input_mask):
                true_label = []
                true_predict = []
                for col, m in enumerate(mask_line):
                    if col == 0:
                        continue
                    if m:
                        lab_idx = int(label_ids[row][col])
                        lab_name = label_map.get(lab_idx, 'O')
                        if lab_name != 'X' and lab_name != '[SEP]':
                            true_label.append(lab_name)
                            if isinstance(preds, list):
                                pred_idx = preds[row][col]
                            else:
                                pred_idx = int(preds[row][col])
                            true_predict.append(label_map.get(int(pred_idx), 'O'))
                    else:
                        break
                y_true.append(true_label)
                y_pred.append(true_predict)

    report = classification_report(y_true, y_pred, digits=4)
    f1 = f1_score(y_true, y_pred)

    out_text = []
    out_text.append('Classification report:\n')
    out_text.append(report)
    out_text.append('\nSeqeval F1: {:.4f}\n'.format(float(f1)))

    print('\n'.join(out_text))

    with open(args.out, 'w', encoding='utf-8') as f:
        f.write('\n'.join(out_text))


if __name__ == '__main__':
    main()
