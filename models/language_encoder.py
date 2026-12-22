# coding=utf-8

import torch
import torch.nn as nn

from models.network_blocks import SA,AttFlat
from utils.utils import make_mask


class LSTM_SA(nn.Module):
    def __init__(self, __C, pretrained_emb, token_size):
        super(LSTM_SA, self).__init__()
        self.embedding = nn.Embedding(
            num_embeddings=token_size,
            embedding_dim=__C.WORD_EMBED_SIZE
        )


        if __C.USE_GLOVE:
            self.embedding.weight.data.copy_(torch.from_numpy(pretrained_emb))

        self.lstm = nn.GRU(
            input_size=__C.WORD_EMBED_SIZE,
            hidden_size=__C.HIDDEN_SIZE,
            num_layers=1,
            batch_first=True,
            dropout=__C.DROPOUT_R,
            bidirectional=False
        )

        self.sa_list = nn.ModuleList([SA(__C) for _ in range(__C.N_SA)])
        self.att_flat=AttFlat(__C)
        if __C.EMBED_FREEZE:
            self.frozen(self.embedding)
    def frozen(self, module):
        if getattr(module, 'module', False):
            for child in module.module():
                for param in child.parameters():
                    param.requires_grad = False
        else:
            for param in module.parameters():
                param.requires_grad = False

    def forward(self, ques_ix, subject_mask=None):

        lang_feat_mask = make_mask(ques_ix.unsqueeze(2))
        lang_feat = self.embedding(ques_ix)
        lang_feat, _ = self.lstm(lang_feat)

        for sa in self.sa_list:
            lang_feat = sa(lang_feat, lang_feat_mask)

        flat_lang_feat = self.att_flat(lang_feat, lang_feat_mask)

        subject_lang_feat = None
        non_subject_lang_feat = None

        if subject_mask is not None:

            if subject_mask.dtype not in [torch.long, torch.int]:
                subject_mask = subject_mask.long()


            lang_feat_mask_float = lang_feat_mask.float() if lang_feat_mask.dtype == torch.bool else lang_feat_mask


            subject_mask_expanded = subject_mask.unsqueeze(1).unsqueeze(2).float()
            subject_combined_mask = (lang_feat_mask_float * subject_mask_expanded).bool()
            has_subject = subject_combined_mask.sum(dim=-1, keepdim=True) > 0

            subject_lang_feat = self.att_flat(lang_feat, subject_combined_mask)
            subject_lang_feat = torch.where(
                has_subject.squeeze(-1).squeeze(-1),
                subject_lang_feat,
                flat_lang_feat
            )


            non_subject_mask = 1 - subject_mask
            non_subject_mask_expanded = non_subject_mask.unsqueeze(1).unsqueeze(2).float()
            non_subject_combined_mask = (lang_feat_mask_float * non_subject_mask_expanded).bool()
            has_non_subject = non_subject_combined_mask.sum(dim=-1, keepdim=True) > 0

            non_subject_lang_feat = self.att_flat(lang_feat, non_subject_combined_mask)
            non_subject_lang_feat = torch.where(
                has_non_subject.squeeze(-1).squeeze(-1),
                non_subject_lang_feat,
                flat_lang_feat
            )

        return {
            'flat_lang_feat': flat_lang_feat,
            'lang_feat': lang_feat,
            'lang_feat_mask': lang_feat_mask,
            'subject_lang_feat': subject_lang_feat,
            'non_subject_lang_feat': non_subject_lang_feat
        }


backbone_dict={
    'lstm':LSTM_SA,
}

def language_encoder(__C, pretrained_emb, token_size):
    lang_enc=backbone_dict[__C.LANG_ENC](__C, pretrained_emb, token_size)
    return lang_enc