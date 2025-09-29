import copy
import torch
import torch.nn as nn
import torch.nn.functional as F
from recbole.model.sequential_recommender.sasrec import SASRec
import timm
import os

class PWLayer(nn.Module):
    """Single Parametric Whitening Layer
    """

    def __init__(self, input_size, output_size, dropout=0.0):
        super(PWLayer, self).__init__()

        self.dropout = nn.Dropout(p=dropout)
        self.bias = nn.Parameter(torch.zeros(input_size), requires_grad=True)
        self.lin = nn.Linear(input_size, output_size, bias=False)

        self.apply(self._init_weights)

    def _init_weights(self, module):
        if isinstance(module, nn.Linear):
            module.weight.data.normal_(mean=0.0, std=0.02)

    def forward(self, x):
        x = x.to(self.bias.device)
        return self.lin(self.dropout(x) - self.bias)


class MoEAdaptorLayer(nn.Module):
    """MoE-enhanced Adaptor
    """

    def __init__(self, n_exps, layers, dropout=0.0, noise=True):
        super(MoEAdaptorLayer, self).__init__()

        self.n_exps = n_exps
        self.noisy_gating = noise

        self.experts = nn.ModuleList([PWLayer(layers[0], layers[1], dropout) for i in range(n_exps)])
        self.w_gate = nn.Parameter(torch.zeros(layers[0], n_exps), requires_grad=True)
        self.w_noise = nn.Parameter(torch.zeros(layers[0], n_exps), requires_grad=True)

    def noisy_top_k_gating(self, x, train, noise_epsilon=1e-2):
        x = x.to(self.w_gate.device)
        clean_logits = x @ self.w_gate
        if self.noisy_gating and train:
            raw_noise_stddev = x @ self.w_noise
            noise_stddev = ((F.softplus(raw_noise_stddev) + noise_epsilon))
            noisy_logits = clean_logits + (torch.randn_like(clean_logits).to(x.device) * noise_stddev)
            logits = noisy_logits
        else:
            logits = clean_logits

        gates = F.softmax(logits, dim=-1)
        return gates

    def forward(self, x):
        gates = self.noisy_top_k_gating(x, self.training)  # (B, n_E)
        expert_outputs = [self.experts[i](x).unsqueeze(-2) for i in range(self.n_exps)]  # [(B, 1, D)]
        expert_outputs = torch.cat(expert_outputs, dim=-2)
        multiple_outputs = gates.unsqueeze(-1) * expert_outputs
        return multiple_outputs.sum(dim=-2)


class UniSRec(SASRec):
    def __init__(self, config, dataset):
        super().__init__(config, dataset)

        self.train_stage = config['train_stage']
        self.temperature = config['temperature']
        self.lam = config['lambda']
        self.ITEM_SEQ = config['ITEM_ID_FIELD'] + config['LIST_SUFFIX']
        self.ITEM_SEQ_LEN = config['ITEM_LIST_LENGTH_FIELD']

        assert self.train_stage in [
            'pretrain', 'inductive_ft', 'transductive_ft'
        ], f'Unknown train stage: [{self.train_stage}]'

        if self.train_stage in ['pretrain', 'inductive_ft']:
            self.item_embedding = None
            # for `transductive_ft`, `item_embedding` is defined in SASRec base model
        if self.train_stage in ['inductive_ft', 'transductive_ft']:
            # `plm_embedding` in pre-train stage will be carried via dataloader
            self.plm_embedding = copy.deepcopy(dataset.plm_embedding)

        self.moe_adaptor = MoEAdaptorLayer(
            config['n_exps'],
            config['adaptor_layers'],
            config['adaptor_dropout_prob']
        )

    def forward(self, item_seq, item_emb, item_seq_len):
        position_ids = torch.arange(item_seq.size(1), dtype=torch.long, device=item_seq.device)
        position_ids = position_ids.unsqueeze(0).expand_as(item_seq)
        position_embedding = self.position_embedding(position_ids)

        input_emb = item_emb + position_embedding
        if self.train_stage == 'transductive_ft':
            input_emb = input_emb + self.item_embedding(item_seq)
        input_emb = self.LayerNorm(input_emb)
        input_emb = self.dropout(input_emb)

        extended_attention_mask = self.get_attention_mask(item_seq)

        trm_output = self.trm_encoder(input_emb, extended_attention_mask, output_all_encoded_layers=True)
        output = trm_output[-1]
        output = self.gather_indexes(output, item_seq_len - 1)
        return output  # [B H]

    def seq_item_contrastive_task(self, seq_output, same_pos_id, interaction):
        pos_items_emb = self.moe_adaptor(interaction['pos_item_emb'])
        pos_items_emb = F.normalize(pos_items_emb, dim=1)

        pos_logits = (seq_output * pos_items_emb).sum(dim=1) / self.temperature
        pos_logits = torch.exp(pos_logits)

        neg_logits = torch.matmul(seq_output, pos_items_emb.transpose(0, 1)) / self.temperature
        neg_logits = torch.where(same_pos_id, torch.tensor([0], dtype=torch.float, device=same_pos_id.device),
                                 neg_logits)
        neg_logits = torch.exp(neg_logits).sum(dim=1)

        loss = -torch.log(pos_logits / neg_logits)
        return loss.mean()

    def seq_seq_contrastive_task(self, seq_output, same_pos_id, interaction):
        item_seq_aug = interaction[self.ITEM_SEQ + '_aug']
        item_seq_len_aug = interaction[self.ITEM_SEQ_LEN + '_aug']
        item_emb_list_aug = self.moe_adaptor(interaction['item_emb_list_aug'])
        seq_output_aug = self.forward(item_seq_aug, item_emb_list_aug, item_seq_len_aug)
        seq_output_aug = F.normalize(seq_output_aug, dim=1)

        pos_logits = (seq_output * seq_output_aug).sum(dim=1) / self.temperature
        pos_logits = torch.exp(pos_logits)

        neg_logits = torch.matmul(seq_output, seq_output_aug.transpose(0, 1)) / self.temperature
        neg_logits = torch.where(same_pos_id, torch.tensor([0], dtype=torch.float, device=same_pos_id.device),
                                 neg_logits)
        neg_logits = torch.exp(neg_logits).sum(dim=1)

        loss = -torch.log(pos_logits / neg_logits)
        return loss.mean()

    def pretrain(self, interaction):
        item_seq = interaction[self.ITEM_SEQ]
        item_seq_len = interaction[self.ITEM_SEQ_LEN]
        item_emb_list = self.moe_adaptor(interaction['item_emb_list'])
        seq_output = self.forward(item_seq, item_emb_list, item_seq_len)
        seq_output = F.normalize(seq_output, dim=1)

        # Remove sequences with the same next item
        pos_id = interaction['item_id']
        same_pos_id = (pos_id.unsqueeze(1) == pos_id.unsqueeze(0))
        same_pos_id = torch.logical_xor(same_pos_id, torch.eye(pos_id.shape[0], dtype=torch.bool, device=pos_id.device))

        loss_seq_item = self.seq_item_contrastive_task(seq_output, same_pos_id, interaction)
        loss_seq_seq = self.seq_seq_contrastive_task(seq_output, same_pos_id, interaction)
        loss = loss_seq_item + self.lam * loss_seq_seq
        return loss

    def calculate_loss(self, interaction):
        if self.train_stage == 'pretrain':
            return self.pretrain(interaction)

        # Loss for fine-tuning
        item_seq = interaction[self.ITEM_SEQ]
        item_seq_len = interaction[self.ITEM_SEQ_LEN]
        item_emb_list = self.moe_adaptor(self.plm_embedding(item_seq))
        seq_output = self.forward(item_seq, item_emb_list, item_seq_len)
        test_item_emb = self.moe_adaptor(self.plm_embedding.weight)
        if self.train_stage == 'transductive_ft':
            test_item_emb = test_item_emb + self.item_embedding.weight

        seq_output = F.normalize(seq_output, dim=1)
        test_item_emb = F.normalize(test_item_emb, dim=1)

        logits = torch.matmul(seq_output, test_item_emb.transpose(0, 1)) / self.temperature
        pos_items = interaction[self.POS_ITEM_ID]
        loss = self.loss_fct(logits, pos_items)
        return loss

    def full_sort_predict(self, interaction):
        item_seq = interaction[self.ITEM_SEQ]
        item_seq_len = interaction[self.ITEM_SEQ_LEN]
        item_emb_list = self.moe_adaptor(self.plm_embedding(item_seq))
        seq_output = self.forward(item_seq, item_emb_list, item_seq_len)
        test_items_emb = self.moe_adaptor(self.plm_embedding.weight)
        if self.train_stage == 'transductive_ft':
            test_items_emb = test_items_emb + self.item_embedding.weight

        seq_output = F.normalize(seq_output, dim=-1)
        test_items_emb = F.normalize(test_items_emb, dim=-1)

        scores = torch.matmul(seq_output, test_items_emb.transpose(0, 1))  # [B n_items]
        return scores


class MultiModalUniSRec(UniSRec):
    # 添加class MultiModalUniSRec(UniSRec):
    def __init__(self, config, dataset):
        super().__init__(config, dataset)

        # 添加图像编码器
        self.image_encoder = ImageEncoder(
            image_size=config['image_size'],
            hidden_size=config['hidden_size']
        )

        # 多模态融合层
        self.multi_modal_adaptor = MultiModalMoEAdaptorLayer(
            config['n_exps'],
            config['adaptor_layers'],
            config['adaptor_dropout_prob']
        )

        # 跨模态注意力层
        self.cross_modal_attention = nn.MultiheadAttention(
            embed_dim=config['hidden_size'],
            num_heads=config['n_heads'],
            dropout=config['adaptor_dropout_prob']
        )

    def forward(self, item_seq, item_emb, item_seq_len, item_images=None):
        # 获取文本特征
        text_features = super().forward(item_seq, item_emb, item_seq_len)

        if item_images is not None:
            # 获取图像特征
            image_features = self.image_encoder(item_images)

            # 跨模态注意力
            text_features = text_features.unsqueeze(0)  # [1, B, H]
            image_features = image_features.unsqueeze(0)  # [1, B, H]
            text_features, _ = self.cross_modal_attention(
                text_features, image_features, image_features
            )
            text_features = text_features.squeeze(0)  # [B, H]

            # 多模态融合
            output = self.multi_modal_adaptor(text_features, image_features)
        else:
            output = text_features

        return output

    def calculate_loss(self, interaction):
        if self.train_stage == 'pretrain':
            return self.pretrain(interaction)

        # 获取文本和图像特征
        item_seq = interaction[self.ITEM_SEQ]
        item_seq_len = interaction[self.ITEM_SEQ_LEN]
        item_emb_list = self.moe_adaptor(self.plm_embedding(item_seq))
        item_images = interaction['image_features'] if 'image_features' in interaction else None

        # 前向传播
        seq_output = self.forward(item_seq, item_emb_list, item_seq_len, item_images)

        # 获取测试项的特征
        test_item_emb = self.moe_adaptor(self.plm_embedding.weight)
        if self.train_stage == 'transductive_ft':
            test_item_emb = test_item_emb + self.item_embedding.weight

        if item_images is not None:
            test_item_images = interaction['test_item_images']
            test_image_emb = self.image_encoder(test_item_images)
            test_item_emb = self.multi_modal_adaptor(test_item_emb, test_image_emb)

        # 计算损失
        seq_output = F.normalize(seq_output, dim=1)
        test_item_emb = F.normalize(test_item_emb, dim=1)

        logits = torch.matmul(seq_output, test_item_emb.transpose(0, 1)) / self.temperature
        pos_items = interaction[self.POS_ITEM_ID]
        loss = self.loss_fct(logits, pos_items)

        return loss

    def full_sort_predict(self, interaction):
        # 获取序列数据
        item_seq = interaction[self.ITEM_SEQ]
        item_seq_len = interaction[self.ITEM_SEQ_LEN]
        item_emb_list = self.moe_adaptor(self.plm_embedding(item_seq))

        # 获取图像特征
        item_images = interaction['image_features'] if 'image_features' in interaction else None

        # 前向传播获取序列表示
        seq_output = self.forward(item_seq, item_emb_list, item_seq_len, item_images)

        # 获取所有物品的文本特征
        test_item_emb = self.moe_adaptor(self.plm_embedding.weight)
        if self.train_stage == 'transductive_ft':
            test_item_emb = test_item_emb + self.item_embedding.weight

        # 如果有图像特征，处理测试物品的图像特征
        if item_images is not None:
            # 获取所有物品的图像特征
            all_item_images = []
            for item_id in range(1, self.item_num + 1):
                if item_id in self.image_features:
                    all_item_images.append(self.image_features[item_id])
                else:
                    all_item_images.append(torch.zeros(3, self.image_size, self.image_size))

            # 将图像特征堆叠成批次
            all_item_images = torch.stack(all_item_images).to(item_images.device)

            # 获取图像特征
            test_image_emb = self.image_encoder(all_item_images)

            # 融合文本和图像特征
            test_item_emb = self.multi_modal_adaptor(test_item_emb, test_image_emb)

        # 计算分数
        seq_output = F.normalize(seq_output, dim=-1)
        test_item_emb = F.normalize(test_item_emb, dim=-1)

        scores = torch.matmul(seq_output, test_item_emb.transpose(0, 1))  # [B n_items]
        return scores


# 1. 添加图像编码器
class ImageEncoder(nn.Module):
    def __init__(self, image_size=224, hidden_size=256):
        super().__init__()
        self.model = timm.create_model('mobilenetv3_small_100.lamb_in1k', pretrained=True, num_classes=0, pretrained_cfg_overlay=dict(file='./saved/mobilenetv3/pytorch_model.bin'))
        self.projection = nn.Linear(1024, hidden_size)

    def forward(self, images):
        features = self.model(images)
        return self.projection(features)


# 2. 改进MoEAdaptorLayer，支持多模态输入
class MultiModalMoEAdaptorLayer(nn.Module):
    def __init__(self, n_exps, layers, dropout=0.0):
        super().__init__()
        self.text_experts = nn.ModuleList([PWLayer(layers[0], layers[1], dropout) for _ in range(n_exps)])
        self.image_experts = nn.ModuleList([PWLayer(layers[0], layers[1], dropout) for _ in range(n_exps)])
        self.fusion_layer = nn.Linear(layers[1] * 2, layers[1])

        # 添加门控机制
        self.text_gate = nn.Parameter(torch.zeros(layers[0], n_exps), requires_grad=True)
        self.image_gate = nn.Parameter(torch.zeros(layers[0], n_exps), requires_grad=True)

    def process_modality(self, features, experts, gate):
        # 计算门控权重
        gates = F.softmax(features @ gate, dim=-1)  # [B, n_E]

        # 获取每个专家的输出
        expert_outputs = [expert(features).unsqueeze(-2) for expert in experts]  # [(B, 1, D)]
        expert_outputs = torch.cat(expert_outputs, dim=-2)  # [B, n_E, D]

        # 应用门控机制
        gated_outputs = gates.unsqueeze(-1) * expert_outputs  # [B, n_E, D]
        return gated_outputs.sum(dim=-2)  # [B, D]

    def forward(self, text_features, image_features):
        # 处理文本特征
        text_output = self.process_modality(text_features, self.text_experts, self.text_gate)

        # 处理图像特征
        image_output = self.process_modality(image_features, self.image_experts, self.image_gate)

        # 融合特征
        combined = torch.cat([text_output, image_output], dim=-1)
        return self.fusion_layer(combined)


class MultiLingualModalMoEAdaptorLayer(nn.Module):
    """MoE-enhanced Adaptor for multilingual multimodal fusion with independent gating"""

    def __init__(self, n_exps, layers, dropout=0.0):
        super(MultiLingualModalMoEAdaptorLayer, self).__init__()
        self.n_exps = n_exps

        # 三个模态的专家网络
        self.english_experts = nn.ModuleList([PWLayer(layers[0], layers[1], dropout) for _ in range(n_exps)])
        self.chinese_experts = nn.ModuleList([PWLayer(layers[0], layers[1], dropout) for _ in range(n_exps)])
        self.image_experts = nn.ModuleList([PWLayer(layers[0], layers[1], dropout) for _ in range(n_exps)])

        # 独立的门控参数（每个模态单独的门控）
        self.english_gate = nn.Parameter(torch.zeros(layers[0], n_exps), requires_grad=True)
        self.chinese_gate = nn.Parameter(torch.zeros(layers[0], n_exps), requires_grad=True)
        self.image_gate = nn.Parameter(torch.zeros(layers[0], n_exps), requires_grad=True)

        # 融合层
        self.fusion_layer = nn.Linear(layers[1] * 3, layers[1])

    def process_modality(self, features, experts, gate):
        """处理单个模态特征"""
        # 计算门控权重 [B, n_E]
        gates = F.softmax(features @ gate, dim=-1)

        # 获取每个专家的输出 [B, n_E, D]
        expert_outputs = [expert(features).unsqueeze(-2) for expert in experts]  # [(B, 1, D)]
        expert_outputs = torch.cat(expert_outputs, dim=-2)  # [B, n_E, D]

        # # 应用门控机制并聚合 [B, D]
        gated_outputs = gates.unsqueeze(-1) * expert_outputs
        return gated_outputs.sum(dim=-2)


    def forward(self, english_feat, chinese_feat, image_feat):
        # 独立处理英语特征
        english_output = self.process_modality(english_feat, self.english_experts, self.english_gate)

        # 独立处理中文特征
        chinese_output = self.process_modality(chinese_feat, self.chinese_experts, self.chinese_gate)

        # 独立处理图像特征
        image_output = self.process_modality(image_feat, self.image_experts, self.image_gate)

        # 拼接三个模态的输出
        combined = torch.cat([english_output, chinese_output, image_output], dim=-1)

        # 融合特征
        return self.fusion_layer(combined)


class MultiLingualModalUniSRec(MultiModalUniSRec):
    def __init__(self, config, dataset):
        super().__init__(config, dataset)

        # 替换为多语言多模态适配层
        self.multi_modal_adaptor = MultiLingualModalMoEAdaptorLayer(
            config['n_exps'],
            [config["hidden_size"], config["hidden_size"]],
            config['adaptor_dropout_prob']
        )

        # 中文文本适配器
        self.chinese_adaptor = MoEAdaptorLayer(
            config['n_exps'],
            config['adaptor_layers'],
            config['adaptor_dropout_prob']
        )

        # 加载中文嵌入
        self.chinese_embedding = copy.deepcopy(dataset.chinese_embeddings)
        # 文本融合门控
        self.text_fusion_gate = nn.Linear(config['hidden_size'] * 2, 2)

    def text_fusion(self, english, chinese):
        """英文和中文文本融合"""
        combined = torch.cat([english, chinese], dim=-1)
        gates = torch.sigmoid(self.text_fusion_gate(combined))
        return gates[:, 0:1] * english + gates[:, 1:2] * chinese

    def forward(self, item_seq, item_emb, item_seq_len, item_images=None, item_chinese=None):
        # 获取英文文本特征
        english_features = super().forward(item_seq, item_emb, item_seq_len)
        chinese_item_emb = self.chinese_adaptor(item_chinese)
        chinese_features = super().forward(item_seq, chinese_item_emb, item_seq_len)

        if item_images is not None:
            image_features = self.image_encoder(item_images)
            # 跨模态注意力
            combined_features = torch.stack([
                english_features,
                chinese_features,
                image_features
            ], dim=0)

            attended, _ = self.cross_modal_attention(
                combined_features, combined_features, combined_features
            )

            att_english = attended[0]  # [B, H]
            att_chinese = attended[1]  # [B, H]
            att_image = attended[2]  # [B, H]

            # 多模态融合
            output = self.multi_modal_adaptor(att_english, att_chinese, att_image)
        else:
            output = self.text_fusion(english_features, chinese_features)
        return output

    def calculate_loss(self, interaction):
        if self.train_stage == 'pretrain':
            return self.pretrain(interaction)

        # 获取输入数据
        item_seq = interaction[self.ITEM_SEQ]
        item_seq_len = interaction[self.ITEM_SEQ_LEN]
        item_emb_list = self.moe_adaptor(self.plm_embedding(item_seq))
        item_images = interaction['image_features'] if 'image_features' in interaction else None
        item_chinese = interaction['chinese_embedding'][item_seq] if 'chinese_embedding' in interaction else None


        # 前向传播
        seq_output = self.forward(
            item_seq,
            item_emb_list,
            item_seq_len,
            item_images,
            item_chinese
        )

        # 获取测试项特征
        test_item_emb = self.moe_adaptor(self.plm_embedding.weight)
        test_chinese_emb = self.chinese_adaptor(self.chinese_embedding)
        test_item_images = interaction['test_item_images']
        test_image_emb = self.image_encoder(test_item_images)

        if self.train_stage == 'transductive_ft':
            test_item_emb = test_item_emb + self.item_embedding.weight

        # 融合测试项特征
        test_fused_emb = self.multi_modal_adaptor(
            test_item_emb,
            test_chinese_emb,
            test_image_emb
        )

        # 计算损失
        seq_output = F.normalize(seq_output, dim=1)
        test_fused_emb = F.normalize(test_fused_emb, dim=1)

        logits = torch.matmul(seq_output, test_fused_emb.transpose(0, 1)) / self.temperature
        pos_items = interaction[self.POS_ITEM_ID]
        loss = self.loss_fct(logits, pos_items)

        return loss

    def full_sort_predict(self, interaction):
        # 获取序列数据
        item_seq = interaction[self.ITEM_SEQ]
        item_seq_len = interaction[self.ITEM_SEQ_LEN]
        item_emb_list = self.moe_adaptor(self.plm_embedding(item_seq))
        item_images = interaction['image_features'] if 'image_features' in interaction else None
        item_chinese = interaction['chinese_embedding'][item_seq] if 'chinese_embedding' in interaction else None

        # 前向传播
        seq_output = self.forward(
            item_seq,
            item_emb_list,
            item_seq_len,
            item_images,
            item_chinese
        )

        # 获取测试项特征
        test_item_emb = self.moe_adaptor(self.plm_embedding.weight)
        test_chinese_emb = self.chinese_adaptor(self.chinese_embedding)
        test_item_images = interaction['test_item_images']
        test_image_emb = self.image_encoder(test_item_images)

        if self.train_stage == 'transductive_ft':
            test_item_emb = test_item_emb + self.item_embedding.weight

        # 融合测试项特征
        test_fused_emb = self.multi_modal_adaptor(
            test_item_emb,
            test_chinese_emb,
            test_image_emb
        )

        # 计算损失
        seq_output = F.normalize(seq_output, dim=1)
        test_fused_emb = F.normalize(test_fused_emb, dim=1)

        scores = torch.matmul(seq_output, test_fused_emb.transpose(0, 1))
        return scores
