import os
import os.path as osp
import numpy as np
import torch
import torch.nn as nn
from PIL import Image
from torchvision import transforms
from recbole.data.dataset import SequentialDataset
from recbole.utils import FeatureType, FeatureSource, set_color
from recbole.data.interaction import Interaction


class MultiModalDataset(SequentialDataset):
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

        # 设置图像预处理
        self.transform = transforms.Compose([
            transforms.Resize((self.image_size, self.image_size)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        ])

        # 加载文本特征
        plm_embedding_weight = self.load_plm_embedding()
        self.plm_embedding = self.weight2emb(plm_embedding_weight)

        # 加载图像特征
        self.load_image_features()

    def load_plm_embedding(self):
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

    def weight2emb(self, weight):
        plm_embedding = nn.Embedding(self.item_num, self.plm_size, padding_idx=0)
        plm_embedding.weight.requires_grad = False
        plm_embedding.weight.data.copy_(weight)
        return plm_embedding

    def load_image_features(self):
        """加载图像特征"""
        self.image_features = {}
        for item_id in range(1, self.item_num + 1):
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
