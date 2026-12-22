# coding=utf-8

import os
import cv2
import json, re, random

import numpy as np

import torch
import torch.utils.data as Data
from torch.utils.data import DataLoader
from torchvision.transforms import transforms

import stanza
from utils.utils import label2yolobox


def _load_stanza_model(model_dir=None, use_gpu=False):
    if model_dir is None:
        model_dir = os.path.expanduser('~/stanza_resources')

    print(f"\n{'=' * 60}")
    print("Loading Stanza Model")
    print(f"{'=' * 60}")
    print(f"Model directory: {model_dir}")


    en_model_path = os.path.join(model_dir, 'en')
    model_exists = os.path.exists(en_model_path) and os.path.isdir(en_model_path)

    if model_exists:
        print(f"✓ Model found locally")

        try:
            nlp = stanza.Pipeline(
                lang='en',
                processors='tokenize,pos,lemma,depparse',
                dir=model_dir,
                download_method=None,
                verbose=False,
                use_gpu=use_gpu
            )
            print(f"✓ Stanza loaded successfully! (GPU: {use_gpu})")
            print(f"{'=' * 60}\n")
            return nlp
        except Exception as e:
            print(f"✗ Failed to load local model: {e}")
            print("Will try to re-download...")
    else:
        print(f"✗ Model not found locally")
        print(f"Will download to: {model_dir}")


    try:
        print("\nDownloading Stanza English model...")
        print("(This is a one-time download, ~250MB)")
        print("Please wait...")

        stanza.download(
            lang='en',
            dir=model_dir,
            verbose=True
        )

        print("\n✓ Download complete!")


        nlp = stanza.Pipeline(
            lang='en',
            processors='tokenize,pos,lemma,depparse',
            dir=model_dir,
            verbose=False,
            use_gpu=use_gpu
        )

        print(f"✓ Stanza loaded successfully! (GPU: {use_gpu})")
        print(f"{'=' * 60}\n")
        return nlp

    except Exception as e:
        print(f"\n✗ Failed to download/load Stanza: {e}")
        print("\nTroubleshooting:")
        print("1. Check internet connection")
        print("2. Manually download:")
        print("   python -c 'import stanza; stanza.download(\"en\")'")
        print("3. Check disk space (need ~250MB)")
        print(f"{'=' * 60}\n")
        return None


class RefCOCODataSet(Data.Dataset):
    def __init__(self, __C, split):
        super(RefCOCODataSet, self).__init__()
        self.__C = __C
        self.split = split
        assert __C.DATASET in ['refcoco', 'refcoco+', 'refcocog', 'referit']

        stat_refs_list = json.load(open(__C.ANN_PATH[__C.DATASET], 'r'))
        total_refs_list = []
        self.ques_list = []
        self.refs_anno = []

        splits = split.split('+')
        for split_ in splits:
            self.refs_anno += stat_refs_list[split_]

        refs = []
        for split in stat_refs_list:
            for ann in stat_refs_list[split]:
                for ref in ann['refs']:
                    refs.append(ref)
        for split in total_refs_list:
            for ann in total_refs_list[split]:
                for ref in ann['refs']:
                    refs.append(ref)

        self.image_path = __C.IMAGE_PATH[__C.DATASET]
        self.mask_path = __C.MASK_PATH[__C.DATASET]
        self.input_shape = __C.INPUT_SHAPE
        self.data_size = len(self.refs_anno)
        print(' ========== Dataset size:', self.data_size)

        self.token_to_ix, self.ix_to_token, self.pretrained_emb, max_token = self.tokenize(
            stat_refs_list, __C.USE_GLOVE
        )
        self.token_size = self.token_to_ix.__len__()
        print(' ========== Question token vocab size:', self.token_size)

        self.max_token = __C.MAX_TOKEN
        if self.max_token == -1:
            self.max_token = max_token
        print('Max token length:', max_token, 'Trimmed to:', self.max_token)



        stanza_dir = getattr(__C, 'STANZA_MODEL_DIR', None)

        self.nlp = _load_stanza_model(
            model_dir=stanza_dir,
            use_gpu=torch.cuda.is_available()
        )

        if self.nlp is None:
            print("\n" + "!" * 60)
            print("WARNING: Stanza failed to load!")
            print("Subject detection will use fallback strategy (lower accuracy)")
            print("!" * 60 + "\n")


        base_object_nouns = {
            'person', 'man', 'woman', 'child', 'kid', 'boy', 'girl', 'baby', 'guy', 'lady',
            'bicycle', 'bike', 'car', 'motorcycle', 'airplane', 'plane', 'bus', 'train', 'truck',
            'boat', 'hydrant', 'sign', 'meter', 'bench', 'bird', 'cat', 'dog', 'horse',
            'sheep', 'cow', 'elephant', 'bear', 'zebra', 'giraffe', 'backpack', 'umbrella', 'handbag',
            'tie', 'suitcase', 'frisbee', 'ski', 'snowboard', 'ball', 'kite', 'bat', 'glove',
            'skateboard', 'surfboard', 'racket', 'bottle', 'glass', 'cup', 'fork', 'knife', 'spoon',
            'bowl', 'banana', 'apple', 'sandwich', 'orange', 'broccoli', 'carrot', 'hotdog', 'pizza',
            'donut', 'cake', 'chair', 'couch', 'sofa', 'plant', 'bed', 'table', 'toilet', 'tv',
            'laptop', 'mouse', 'remote', 'keyboard', 'phone', 'microwave', 'oven', 'toaster', 'sink',
            'refrigerator', 'fridge', 'book', 'clock', 'vase', 'scissor', 'teddy', 'dryer', 'toothbrush',
            'head', 'face', 'hand', 'arm', 'leg', 'foot', 'body', 'hair', 'eye', 'ear', 'nose', 'mouth',
            'neck', 'shoulder', 'chest', 'knee', 'elbow', 'finger', 'toe',
            'shirt', 'pant', 'dress', 'shoe', 'hat', 'coat', 'jacket', 'shorts', 'skirt', 'sock',
            'jean', 'sweater', 'hoodie', 'vest', 'boot', 'sandal', 'sneaker',
            'door', 'window', 'wall', 'floor', 'ceiling', 'roof', 'building', 'house', 'room',
            'kitchen', 'bathroom', 'bedroom', 'office', 'store', 'restaurant',
            'street', 'road', 'sidewalk', 'grass', 'tree', 'flower', 'bush', 'sky', 'cloud', 'water',
            'mountain', 'hill', 'beach', 'ocean', 'lake', 'river', 'park', 'garden',
            'bag', 'plate', 'dish', 'basket', 'container', 'box', 'can', 'package', 'jar', 'bin',
            'screen', 'monitor', 'stand', 'pole', 'post', 'fence', 'rail', 'gate',
            'wheel', 'tire', 'mirror', 'light', 'lamp', 'board', 'counter', 'shelf', 'cabinet',
            'animal', 'chicken', 'duck', 'goose', 'pig', 'cattle', 'deer', 'fox', 'wolf',
            'vehicle', 'cyclist', 'driver', 'passenger', 'helmet',
            'meat', 'vegetable', 'fruit', 'bread', 'rice', 'soup', 'salad', 'dessert',
            'player', 'batter', 'catcher', 'pitcher', 'skateboarder', 'surfer', 'skier',
            'racquet', 'field', 'court', 'base', 'goal', 'net',
            'pot', 'pan', 'towel', 'pillow', 'blanket', 'curtain', 'rug', 'carpet',
            'picture', 'photo', 'painting', 'poster', 'frame', 'shadow', 'reflection',
        }

        self.object_nouns = set(base_object_nouns)
        for word in base_object_nouns:
            if word.endswith(('s', 'ss', 'x', 'z', 'ch', 'sh')):
                self.object_nouns.add(word + 'es')
            elif word.endswith('y') and len(word) > 1 and word[-2] not in 'aeiou':
                self.object_nouns.add(word[:-1] + 'ies')
            elif word.endswith('f'):
                self.object_nouns.add(word[:-1] + 'ves')
            elif word.endswith('fe'):
                self.object_nouns.add(word[:-2] + 'ves')
            elif word.endswith('o') and len(word) > 1 and word[-2] not in 'aeiou':
                self.object_nouns.add(word + 'es')
            else:
                self.object_nouns.add(word + 's')

        irregular_plurals = {
            'people', 'men', 'women', 'children', 'teeth', 'feet', 'mice', 'geese',
            'sheep', 'deer', 'fish', 'oxen', 'pants', 'jeans', 'shorts', 'glasses',
            'scissors', 'shoes', 'boots', 'sneakers', 'sandals',
        }
        self.object_nouns.update(irregular_plurals)


        self.non_object_words = {
            'a', 'an', 'the', 'in', 'on', 'at', 'to', 'for', 'with', 'from', 'of', 'by',
            'about', 'as', 'into', 'through', 'during', 'before', 'after', 'above', 'below',
            'between', 'under', 'over', 'near', 'behind', 'beside', 'next', 'against',
            'among', 'across', 'around', 'onto', 'off', 'out', 'up', 'down', 'along', 'past',
            'toward', 'towards', 'within', 'without', 'underneath', 'throughout',
            'left', 'right', 'top', 'bottom', 'middle', 'center', 'side', 'corner', 'edge',
            'far', 'close', 'back', 'front', 'forward', 'upper', 'lower', 'inner', 'outer',
            'first', 'second', 'third', 'fourth', 'fifth', 'last', 'next', 'previous',
            'north', 'south', 'east', 'west', 'rear', 'frontal',
            'leftmost', 'rightmost', 'topmost', 'bottommost', 'centermost', 'foremost',
            'red', 'blue', 'green', 'yellow', 'orange', 'purple', 'pink', 'brown', 'black',
            'white', 'gray', 'grey', 'dark', 'light', 'bright', 'dim', 'colorful',
            'tan', 'beige', 'silver', 'gold', 'golden', 'bronze', 'pale', 'deep', 'vivid',
            'big', 'small', 'large', 'little', 'huge', 'tiny', 'long', 'short', 'tall',
            'wide', 'narrow', 'empty', 'full', 'open', 'closed', 'new', 'old', 'young',
            'clean', 'dirty', 'hot', 'cold', 'warm', 'cool', 'wet', 'dry', 'hard', 'soft',
            'heavy', 'round', 'square', 'thin', 'thick', 'flat', 'sharp', 'smooth', 'rough',
            'visible', 'hidden', 'covered', 'bare', 'naked', 'clear', 'wooden', 'metal',
            'plastic', 'stone', 'paper', 'leather', 'striped', 'dotted', 'plain', 'shiny',
            'one', 'two', 'three', 'four', 'five', 'six', 'seven', 'eight', 'nine', 'ten',
            'single', 'double', 'triple', 'multiple', 'pair', 'many', 'few', 'several',
            'some', 'any', 'all', 'both', 'each', 'every', 'no', 'none', 'half', 'quarter',
            'whole', 'entire', 'most', 'least',
            'i', 'me', 'you', 'he', 'him', 'she', 'her', 'it', 'we', 'us', 'they', 'them',
            'this', 'that', 'these', 'those', 'who', 'what', 'which', 'where', 'when', 'how',
            'why', 'my', 'your', 'his', 'her', 'its', 'our', 'their', 'mine', 'yours',
            'and', 'or', 'but', 'so', 'yet', 'nor', 'for', 'because', 'since', 'while',
            'is', 'are', 'was', 'were', 'am', 'be', 'been', 'being', 'have', 'has', 'had',
            'do', 'does', 'did', 'will', 'would', 'should', 'could', 'can', 'may', 'might',
            'wearing', 'holding', 'carrying', 'sitting', 'standing', 'lying', 'leaning',
            'walking', 'running', 'eating', 'drinking', 'playing', 'looking', 'watching',
            'facing', 'pointing', 'touching', 'covered', 'filled', 'wrapped', 'placed',
            'resting', 'hanging', 'floating', 'talking', 'smiling', 'reading', 'writing',
            'not', 'no', 'yes', 'very', 'really', 'quite', 'too', 'so', 'much', 'more',
            'most', 'less', 'least', 'nearly', 'almost', 'just', 'only', 'even', 'also',
            'here', 'there', 'now', 'then', 'always', 'never', 'sometimes', 'often',
            'other', 'another', 'same', 'different', 'similar', 'offcenter', 'blk',
            'background', 'foreground',
        }

        print(f'Object nouns vocabulary: {len(self.object_nouns)} words')
        print('Dataset initialization complete!\n')

        self.candidate_transforms = {}
        self.transforms = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize(__C.MEAN, __C.STD)
        ])

    def tokenize(self, stat_refs_list, use_glove):
        token_to_ix = {'PAD': 0, 'UNK': 1, 'CLS': 2}
        pretrained_emb = []

        if use_glove:
            print('Loading spaCy for GloVe embeddings...')
            try:
                import spacy
                spacy_tool = spacy.load("en_vectors_web_lg")
            except:
                try:
                    import spacy
                    spacy_tool = spacy.load("en_core_web_lg")
                except:
                    import spacy
                    spacy_tool = spacy.load("en_core_web_sm")

            print(f'Loaded: {spacy_tool.meta.get("name", "?")}')
            pretrained_emb.append(spacy_tool('PAD').vector)
            pretrained_emb.append(spacy_tool('UNK').vector)
            pretrained_emb.append(spacy_tool('CLS').vector)

        max_token = 0
        for split in stat_refs_list:
            for ann in stat_refs_list[split]:
                for ref in ann['refs']:
                    words = re.sub(r"([.,'!?\"()*#:;])", '', ref.lower()).replace('-', ' ').replace('/', ' ').split()
                    if len(words) > max_token:
                        max_token = len(words)
                    for word in words:
                        if word not in token_to_ix:
                            token_to_ix[word] = len(token_to_ix)
                            if use_glove:
                                pretrained_emb.append(spacy_tool(word).vector)

        if use_glove:
            pretrained_emb = np.array(pretrained_emb, dtype=np.float32)
        else:
            pretrained_emb = np.array([], dtype=np.float32)

        ix_to_token = {idx: tok for tok, idx in token_to_ix.items()}
        return token_to_ix, ix_to_token, pretrained_emb, max_token

    def proc_ref(self, ref, token_to_ix, max_token):
        ques_ix = np.zeros(max_token, np.int64)
        ref_mask = np.zeros(max_token, np.int64)
        subject_mask = np.zeros(max_token, np.int64)

        words = re.sub(r"([.,'!?\"()*#:;])", '', ref.lower()).replace('-', ' ').replace('/', ' ').split()
        if len(words) == 0:
            return ques_ix, ref_mask, subject_mask

        subject_idx = None
        object_indices = set()


        if self.nlp is not None:
            try:
                doc = self.nlp(ref.lower())


                if len(doc.sentences) > 0:
                    sent = doc.sentences[0]


                    token_text_to_idx = {}
                    for i, word in enumerate(words):
                        if word not in token_text_to_idx:
                            token_text_to_idx[word] = []
                        token_text_to_idx[word].append(i)


                    subject_word = None
                    subject_candidates = []


                    for word in sent.words:
                        if word.deprel in ['nsubj', 'nsubj:pass'] and word.upos in ['NOUN', 'PROPN', 'PRON']:
                            subject_candidates.append((word, 1))


                    if not subject_candidates:
                        for word in sent.words:
                            if word.deprel == 'root' and word.upos in ['NOUN', 'PROPN']:
                                subject_candidates.append((word, 2))


                    if not subject_candidates:
                        for word in sent.words:
                            if word.deprel in ['nmod', 'obj', 'obl'] and word.upos in ['NOUN', 'PROPN']:
                                subject_candidates.append((word, 3))


                    if not subject_candidates:
                        prep_positions = set()
                        for word in sent.words:
                            if word.upos == 'ADP':
                                prep_positions.add(word.id)

                        for word in sent.words:
                            if word.upos in ['NOUN', 'PROPN']:

                                is_after_prep = (word.head in prep_positions) or \
                                                any(w.id == word.id - 1 and w.upos == 'ADP' for w in sent.words)
                                if not is_after_prep:
                                    subject_candidates.append((word, 4))
                                    break


                    if subject_candidates:
                        subject_candidates.sort(key=lambda x: x[1])
                        subject_word = subject_candidates[0][0].text.lower()


                    if subject_word and subject_word in token_text_to_idx:

                        candidate_indices = token_text_to_idx[subject_word]
                        for idx in candidate_indices:
                            if words[idx] in self.object_nouns and words[idx] not in self.non_object_words:
                                subject_idx = idx
                                break
                        if subject_idx is None and candidate_indices:
                            subject_idx = candidate_indices[0]


                    for word in sent.words:
                        word_text = word.text.lower()
                        if word_text in self.object_nouns and word_text not in self.non_object_words:
                            if word_text in token_text_to_idx:
                                for idx in token_text_to_idx[word_text]:
                                    object_indices.add(idx)


                        if hasattr(word, 'lemma'):
                            lemma_text = word.lemma.lower()
                            if lemma_text in self.object_nouns and lemma_text not in self.non_object_words:
                                if word_text in token_text_to_idx:
                                    for idx in token_text_to_idx[word_text]:
                                        object_indices.add(idx)

            except Exception as e:

                pass


        if not object_indices:
            for i, w in enumerate(words):
                if w in self.object_nouns and w not in self.non_object_words:
                    object_indices.add(i)

        if subject_idx is None and object_indices:
            subject_idx = min(object_indices)


        if not object_indices:
            for i, w in enumerate(words):
                if w not in self.non_object_words and len(w) > 2 and not w.isdigit():
                    object_indices.add(i)
                    if subject_idx is None:
                        subject_idx = i
                    break


        for ix, word in enumerate(words):
            if ix >= max_token:
                break
            ques_ix[ix] = token_to_ix.get(word, token_to_ix['UNK'])
            if ix in object_indices:
                ref_mask[ix] = 1
            if subject_idx is not None and ix == subject_idx:
                subject_mask[ix] = 1

        return ques_ix, ref_mask, subject_mask

    def load_refs(self, idx):
        refs = self.refs_anno[idx]['refs']
        ref_txt = refs[np.random.choice(len(refs))]
        ref, ref_mask, subject_mask = self.proc_ref(ref_txt, self.token_to_ix, self.max_token)
        return ref, ref_mask, subject_mask, ref_txt

    def preprocess_info(self, img, mask, box, iid, lr_flip=False):
        h, w, _ = img.shape
        imgsize = self.input_shape[0]
        new_ar = w / h
        if new_ar < 1:
            nh = imgsize
            nw = nh * new_ar
        else:
            nw = imgsize
            nh = nw / new_ar
        nw, nh = int(nw), int(nh)
        dx = (imgsize - nw) // 2
        dy = (imgsize - nh) // 2

        img = cv2.resize(img, (nw, nh))
        sized = np.ones((imgsize, imgsize, 3), dtype=np.uint8) * 127
        sized[dy:dy + nh, dx:dx + nw, :] = img
        info_img = (h, w, nh, nw, dx, dy, iid)

        mask = np.expand_dims(mask, -1).astype(np.float32)
        mask = cv2.resize(mask, (nw, nh))
        mask = np.expand_dims(mask, -1).astype(np.float32)
        sized_mask = np.zeros((imgsize, imgsize, 1), dtype=np.float32)
        sized_mask[dy:dy + nh, dx:dx + nw, :] = mask
        sized_mask = np.transpose(sized_mask, (2, 0, 1))

        sized_box = label2yolobox(box, info_img, self.input_shape[0], lrflip=lr_flip)
        return sized, sized_mask, sized_box, info_img

    def load_img_feats(self, idx):
        if self.__C.DATASET in ['refcoco', 'refcoco+', 'refcocog']:
            img_path = os.path.join(self.image_path, 'COCO_train2014_%012d.jpg' % self.refs_anno[idx]['iid'])
        elif self.__C.DATASET == 'referit':
            img_path = os.path.join(self.image_path, '%d.jpg' % self.refs_anno[idx]['iid'])
        else:
            raise NotImplementedError

        image = cv2.imread(img_path)
        if self.__C.DATASET in ['refcoco', 'refcoco+', 'refcocog', 'referit']:
            mask = np.load(os.path.join(self.mask_path, '%d.npy' % self.refs_anno[idx]['mask_id']))
        else:
            mask = np.zeros([image.shape[0], image.shape[1], 1], dtype=np.float32)

        box = np.array([self.refs_anno[idx]['bbox']])
        return image, mask, box, self.refs_anno[idx]['mask_id'], self.refs_anno[idx]['iid'], img_path

    def __getitem__(self, idx):
        ref_iter, ref_mask, subject_mask, ref_txt = self.load_refs(idx)
        image_iter, mask_iter, gt_box_iter, mask_id, iid, img_path = self.load_img_feats(idx)
        image_iter_ori = cv2.cvtColor(image_iter, cv2.COLOR_BGR2RGB)

        ops = None
        if len(list(self.candidate_transforms.keys())) > 0:
            ops = random.choices(list(self.candidate_transforms.keys()), k=1)[0]
        if ops is not None and ops != 'RandomErasing':
            image_iter = self.candidate_transforms[ops](image=image_iter_ori)['image']

        flip_box = False
        image_iter, mask_iter, box_iter, info_iter = self.preprocess_info(
            image_iter_ori, mask_iter, gt_box_iter.copy(), iid, flip_box
        )

        image_iter = self.transforms(image_iter)

        return (
            torch.from_numpy(ref_iter).long(),
            torch.from_numpy(ref_mask).long(),
            torch.from_numpy(subject_mask).long(),
            image_iter,
            torch.from_numpy(mask_iter).float(),
            torch.from_numpy(box_iter).float(),
            torch.from_numpy(gt_box_iter).float(),
            mask_id,
            np.array(info_iter),
            ref_txt,
            img_path,
        )

    def __len__(self):
        return self.data_size

    def shuffle_list(self, list):
        random.shuffle(list)


def loader(__C, dataset: torch.utils.data.Dataset, rank: int, shuffle, drop_last=False):
    data_loader = DataLoader(
        dataset,
        batch_size=__C.BATCH_SIZE,
        shuffle=shuffle,
        num_workers=__C.NUM_WORKER,
        pin_memory=False,
        drop_last=drop_last
    )
    return data_loader