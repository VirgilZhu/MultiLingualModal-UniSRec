import argparse
from logging import getLogger
import torch
from recbole.config import Config
from recbole.data import data_preparation
from recbole.utils import init_seed, init_logger, get_trainer, set_color

from unisrec import MultiLingualModalUniSRec
from data.multilingualmodal_dataset import MultiLingualModalDataset


def multilingualmodal_finetune(dataset, pretrained_file, fix_enc=True, **kwargs):
    # 配置文件列表
    props = ['props/UniSRec.yaml', 'props/multilingualmodal_finetune.yaml']
    print(f"Using config files: {props}")

    # 配置初始化
    config = Config(model=MultiLingualModalUniSRec, dataset=dataset, config_file_list=props, config_dict=kwargs)

    # 替换路径占位符
    if 'image_dir' in config:
        config['image_dir'] = config['image_dir'].format(dataset=dataset)

    # 初始化随机种子和日志
    init_seed(config['seed'], config['reproducibility'])
    init_logger(config)
    logger = getLogger()
    logger.info(config)

    # 数据集加载
    dataset = MultiLingualModalDataset(config)
    logger.info(dataset)

    # 数据集划分
    train_data, valid_data, test_data = data_preparation(config, dataset)

    # 模型初始化
    model = MultiLingualModalUniSRec(config, train_data.dataset).to(config['device'])

    # 加载预训练模型
    if pretrained_file != '':
        checkpoint = torch.load(pretrained_file, map_location=config['device'])
        logger.info(f'Loading pretrained model from: {pretrained_file}')
        logger.info(f'Transfer from [{checkpoint["config"]["dataset"]}] to [{dataset}]')

        # 过滤预训练权重
        pretrained_dict = checkpoint['state_dict']
        model_dict = model.state_dict()

        # 筛选兼容的权重
        load_keys = [
            k for k in pretrained_dict.keys()
            if k in model_dict
               and 'chinese_' not in k  # 跳过中文相关模块
               and 'multi_modal_adaptor' not in k  # 跳过多模态适配器
               and 'image_encoder' not in k  # 跳过图像编码器
        ]

        # 更新模型权重
        for k in load_keys:
            model_dict[k] = pretrained_dict[k]

        model.load_state_dict(model_dict, strict=False)
        logger.info(f'Loaded {len(load_keys)} parameters from pretrained model')

        # 固定编码器参数
        if fix_enc:
            logger.info('Fixing encoder parameters')
            # 固定位置编码
            for param in model.position_embedding.parameters():
                param.requires_grad = False
            # 固定Transformer编码器
            for param in model.trm_encoder.parameters():
                param.requires_grad = False
            # 固定图像编码器
            for param in model.image_encoder.parameters():
                param.requires_grad = False

    logger.info(model)

    # 初始化训练器
    trainer = get_trainer(config['MODEL_TYPE'], config['model'])(config, model)

    # 模型训练
    best_valid_score, best_valid_result = trainer.fit(
        train_data, valid_data, saved=True, show_progress=config['show_progress']
    )

    # 模型评估
    test_result = trainer.evaluate(test_data, load_best_model=True, show_progress=config['show_progress'])

    logger.info(set_color('best valid result', 'yellow') + f': {best_valid_result}')
    logger.info(set_color('test result', 'yellow') + f': {test_result}')

    return {
        'best_valid_score': best_valid_score,
        'valid_score_bigger': config['valid_metric_bigger'],
        'best_valid_result': best_valid_result,
        'test_result': test_result
    }


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('-d', '--dataset', type=str, default='Bili_Food', help='Dataset name')
    parser.add_argument('-p', '--pretrained', type=str, default='', help='Path to pretrained model')
    parser.add_argument('-f', '--fix_encoder', action='store_true', help='Fix encoder parameters during finetuning')
    args = parser.parse_args()

    print(f"Finetuning on dataset: {args.dataset}")
    print(f"Using pretrained model: {args.pretrained if args.pretrained else 'None'}")
    print(f"Fix encoder: {args.fix_encoder}")

    multilingualmodal_finetune(
        args.dataset,
        pretrained_file=args.pretrained,
        fix_enc=args.fix_encoder
    )