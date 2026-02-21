import re

def clean_caption(caption):
    caption = caption.lower()
    caption = re.sub(r"[^a-z ]+", "", caption)
    caption = 'startseq ' + caption.strip() + ' endseq'
    return caption

def load_and_preprocess_captions(file_path):
    with open(file_path, 'r') as f:
        lines = f.readlines()
    captions = {}
    for line in lines:
        img_id, caption = line.strip().split('\t')
        img_id = img_id.split('.')[0]
        cleaned = clean_caption(caption)
        captions.setdefault(img_id, []).append(cleaned)
    return captions