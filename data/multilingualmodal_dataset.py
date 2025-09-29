import os
import os.path as osp
import numpy as np
import torch
import torch.nn as nn
from PIL import Image
from torchvision import transforms
from recbole.data.dataset import SequentialDataset
from transformers import BertTokenizer, BertModel
import csv
from tqdm import tqdm


class MultiLingualModalDataset(SequentialDataset):
    def __init__(self, config):
        # 设置数据路径
        if 'data_path' not in config:
            config['data_path'] = osp.join('dataset', 'downstream', config['dataset'])

        # 禁用自动下载
        config['download'] = False
        config['url'] = None

        super().__init__(config)

        # 加载文本特征
        self.plm_size = config['plm_size']
        self.plm_suffix = config['plm_suffix']
        self.ITEM_ID_FIELD = config['ITEM_ID_FIELD']
        self.LIST_SUFFIX = config['LIST_SUFFIX']
        self.ITEM_LIST_LENGTH_FIELD = config['ITEM_LIST_LENGTH_FIELD']
        self.image_dir = config['image_dir']
        self.image_size = config['image_size']
        self.max_text_len = 48

        # 设置图像预处理
        self.transform = transforms.Compose([
            transforms.Resize((self.image_size, self.image_size)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        ])

        # 加载中英文文本特征
        self.load_text_features()
        # 加载图像特征
        self.load_image_features()

    def load_text_features(self):
        """加载中英文文本特征"""
        # 加载英文PLM嵌入
        plm_embedding_weight = self.load_plm_embedding()
        self.plm_embedding = self.weight2emb(plm_embedding_weight)
        # 加载中文原始文本和tokenizer
        self.load_chinese_texts()
        # 初始化中文BERT tokenizer
        self.chinese_tokenizer = BertTokenizer.from_pretrained(pretrained_model_name_or_path='saved/bert-base-chinese/')
        # 预加载中文文本嵌入
        self.chinese_embeddings = self.precompute_chinese_embeddings()

    def load_plm_embedding(self):
        """加载英文文本嵌入"""
        feat_path = osp.join(self.config['data_path'], f'{self.dataset_name}.{self.plm_suffix}')
        self.logger.info(f'Loading PLM embedding from [{feat_path}]')
        loaded_feat = np.fromfile(feat_path, dtype=np.float32).reshape(-1, self.plm_size)
        self.logger.info(f'PLM embedding shape: {loaded_feat.shape}')

        mapped_feat = np.zeros((self.item_num, self.plm_size))
        for i, token in enumerate(self.field2id_token['item_id']):
            if token == '[PAD]':
                continue
            mapped_feat[i] = loaded_feat[int(token)]
        return torch.FloatTensor(mapped_feat)

    def load_chinese_texts(self):
        """加载中文原始文本"""
        text_file = osp.join(self.config['data_path'], f'{self.dataset_name}.chinese_text')
        self.logger.info(f'Loading Chinese texts from [{text_file}]')

        # 创建从内部ID到中文文本的映射
        self.id2chinese_text = {}
        token2id = self.field2token_id['item_id']

        # 处理 field2id_token 类型
        if isinstance(self.field2id_token['item_id'], np.ndarray):
            id2token = {i: str(token) for i, token in enumerate(self.field2id_token['item_id'])}
        else:
            id2token = self.field2id_token['item_id']

        # 创建原始ID到文本的映射（仅包含有效的物品）
        rawid2text = {}

        # 读取文本文件（跳过标题行）
        with open(text_file, 'r', encoding='utf-8') as f:
            # 检查并跳过标题行
            first_line = f.readline().strip()
            if 'item_id' in first_line or 'token' in first_line:
                self.logger.info('Skipping header row in Chinese text file')
            else:
                # 处理第一行数据
                parts = first_line.split('\t')
                if len(parts) >= 2:
                    raw_id = parts[0].strip()
                    if raw_id in token2id:  # 只添加存在的物品
                        rawid2text[raw_id] = parts[1].strip()

            # 处理剩余行
            for line in f:
                parts = line.strip().split('\t')
                if len(parts) >= 2:
                    raw_id = parts[0].strip()
                    if raw_id in token2id:  # 只添加存在的物品
                        rawid2text[raw_id] = parts[1].strip()

        # 映射到内部ID（双向确保一致性）
        for raw_id, text in rawid2text.items():
            inner_id = token2id[raw_id]
            self.id2chinese_text[inner_id] = text

        # 确保所有item都有中文文本
        for i in range(1, self.item_num):
            if i not in self.id2chinese_text:
                raw_id = id2token.get(i, "UNKNOWN")
                self.id2chinese_text[i] = ""  # 设置为空字符串而不是警告
                # 仅在实际缺失文本时记录警告
                if raw_id in rawid2text:
                    self.logger.warning(f'Mapping issue for item inner_id={i}, raw_id={raw_id}')
                else:
                    self.logger.warning(f'Missing Chinese text for item inner_id={i}, raw_id={raw_id}')

    def precompute_chinese_embeddings(self):
        """预计算中文文本嵌入 """
        embeddings = torch.zeros((self.item_num, self.plm_size))

        # 初始化中文BERT模型
        model = BertModel.from_pretrained(pretrained_model_name_or_path='saved/bert-base-chinese')
        model.eval()

        for inner_id, text in tqdm(self.id2chinese_text.items(), desc='Computing Chinese embeddings'):
            if inner_id == 0:  # 跳过padding
                continue

            inputs = self.chinese_tokenizer(
                text,
                max_length=self.max_text_len,
                padding='max_length',
                truncation=True,
                return_tensors='pt'
            )

            with torch.no_grad():
                outputs = model(**inputs)
                cls_embedding = outputs.last_hidden_state[:, 0, :]
                embeddings[inner_id] = cls_embedding.squeeze(0)

        return embeddings

    def weight2emb(self, weight):
        plm_embedding = nn.Embedding(self.item_num, self.plm_size, padding_idx=0)
        plm_embedding.weight.requires_grad = False
        plm_embedding.weight.data.copy_(weight)
        return plm_embedding

    def load_image_features(self):
        """加载图像特征"""
        self.image_features = {}
        for item_id in range(self.item_num):
            image_path = osp.join(self.image_dir, f'{item_id}.jpg')
            if osp.exists(image_path):
                try:
                    image = Image.open(image_path).convert('RGB')
                    image = self.transform(image)
                    self.image_features[item_id] = image
                except Exception as e:
                    self.logger.warning(f'Failed to load image {image_path}: {str(e)}')
                    # 使用零张量作为默认值
                    self.image_features[item_id] = torch.zeros(3, self.image_size, self.image_size)
            else:
                # 使用零张量作为默认值
                self.image_features[item_id] = torch.zeros(3, self.image_size, self.image_size)

    def __getitem__(self, index):
        """重写以添加中文文本特征"""
        interaction = super().__getitem__(index)

        # 添加中文文本输入
        item_id = interaction[self.ITEM_ID_FIELD]
        chinese_text = self.id2chinese_text.get(item_id, "")

        # 中文文本编码
        encoding = self.chinese_tokenizer(
            chinese_text,
            max_length=self.max_text_len,
            padding='max_length',
            truncation=True,
            return_tensors='pt'
        )

        interaction['chinese_input_ids'] = encoding['input_ids'].squeeze(0)
        interaction['chinese_attention_mask'] = encoding['attention_mask'].squeeze(0)
        img_features = torch.stack(
            [self.image_features[i] for i in range(len(self.image_features))],
            dim=0
        )
        interaction['image_features'] = img_features[item_id]

        # 添加预计算的中文嵌入（可选）
        interaction['chinese_embedding'] = self.chinese_embeddings

        interaction['test_item_images'] = img_features

        return interaction