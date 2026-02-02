import argparse
from datetime import datetime
import os
import random
import numpy as np
import torch
from audio_cross_domain_trainer import CrossDomainAudioTrainer

def parse_args():
    parser = argparse.ArgumentParser(description='Cross-Domain Audio Long-Tail Training')

    # --- 数据集和路径 ---
    parser.add_argument('--data_dir', default='data/', help='Root directory of datasets')
    parser.add_argument('--source_domain', default='cold_zone', help='Folder name of the source domain dataset')
    parser.add_argument('--target_domain', default='hot_13.31', help='Folder name of the target domain dataset')
    parser.add_argument('--out', default='output', help='Directory to output the results')

        # --- 模型和任务 ---
    parser.add_argument('--num_class', type=int, default=2, help='Number of classes (cough/non-cough)')
    parser.add_argument('--pretrained_model', 
                        default='models/vggish_audioset.pth',
                        type=str,
                        help='Path to the pretrained VGGish model')
    parser.add_argument('--cur_stage', default='stage1', type=str, help='Internal tracking of training stage')
        
    # --- Stage 1 模型控制 ---
    parser.add_argument('--skip_stage1', action='store_true', default=False,
                        help='Skip stage 1 training and load a pretrained stage 1 model')
    parser.add_argument('--stage1_model_path', type=str, default=None,
                        help='Path to stage 1 model. If not specified and skip_stage1 is True, '
                             'will use the latest model from output/cold_zone_to_hot_zone_*/best_model_stage1_audio.pth')

    # --- Stage 1: 特征学习参数 (源域) ---
    parser.add_argument('--epochs', default=100, type=int, help='Number of total epochs for stage 1')
    parser.add_argument('--lr', '--learning-rate', default=0.0001, type=float, help='Initial learning rate for stage 1')
    parser.add_argument('--wd', default=1e-3, type=float, help='Weight decay for stage 1 optimizer')
    parser.add_argument('--early_stopping_patience', default=10, type=int, 
                        help='Patience for early stopping in stage 1. Set to 0 to disable.')

    # --- Stage 2: 分类器微调和蒸馏参数 (源域+目标域) ---
    parser.add_argument('--finetune_epoch', default=25, type=int, help='Number of total epochs for stage 2')
    parser.add_argument('--finetune_lr', default=3e-5, type=float, 
                        help='Learning rate for stage 2 ')
    parser.add_argument('--finetune_wd', default=1e-4, type=float, help='Weight decay for stage 2 optimizer')
    # --- LOS 参数 ---
    parser.add_argument('--label_smooth', default=0.02, type=float, help='Label smoothing epsilon value. Recommended: 0.0 ~ 0.1')


    # --- dynamic-cdfsl 参数 ---
    parser.add_argument('--distill_weight', default=1.0, type=float, help='Weight for the distillation loss')
    parser.add_argument('--momentum_update', default=0.999, type=float, help='EMA momentum for teacher model update')
    parser.add_argument('--center_momentum', default=0.9, type=float, help='EMA momentum for the center vector')
    parser.add_argument('--apply_center', action='store_true', default=False,
                        help='Apply center vector to teacher logits')
    parser.add_argument('--stage2_ce_conf_thresh', type=float, default=0.6,
                        help='Min confidence to use hard pseudo labels for CE in Stage2')
    parser.add_argument('--stage2_ce_conf_thresh_pos', type=float, default=0.3,
                        help='Confidence threshold for POSITIVE (cough) pseudo labels in Stage2')
    parser.add_argument('--stage2_ce_conf_thresh_neg', type=float, default=0.85,
                        help='Confidence threshold for NEGATIVE (non-cough) pseudo labels in Stage2 ')
    parser.add_argument('--distill_temperature', type=float, default=4.0,
                        help='Temperature for KL distillation in Stage2')
    parser.add_argument('--kd_neg_margin', type=float, default=0.20,
                        help='Margin threshold for KD on negative samples: only apply KD when P(neg)-P(pos) >= margin')
    
    # --- Teacher EMA Warm-up 参数 ---
    parser.add_argument('--teacher_ema_warmup', type=int, default=5,
                        help='Number of epochs to wait before starting teacher EMA updates (default: 5)')
    parser.add_argument('--distill_weight_high', type=float, default=0.5,
                        help='High distillation weight during warm-up period')
    parser.add_argument('--distill_weight_low', type=float, default=0.1,
                        help='Low distillation weight after warm-up period')
    
    # --- KD权重余弦衰减参数 ---
    parser.add_argument('--use_kd_cosine_decay', action='store_true', default=False,
                        help='Enable cosine decay for KD weight from distill_weight_high to 0')
    
    # --- Stage 2 Label Smoothing 控制 ---
    parser.add_argument('--disable_label_smoothing_stage2', action='store_true', default=True,
                        help='Disable label smoothing in Stage 2 to improve recall (default: True)')
    parser.add_argument('--enable_label_smoothing_stage2', dest='disable_label_smoothing_stage2', 
                        action='store_false',
                        help='Keep label smoothing enabled in Stage 2')

    # --- 温度缩放和先验logit平移参数---
    parser.add_argument('--apply_temperature_scaling', action='store_true', default=True,
                        help='Apply temperature scaling for probability calibration')
    parser.add_argument('--apply_prior_shift', action='store_true', default=True,
                        help='Apply prior logit shift to compensate for source-target domain prior mismatch')
    parser.add_argument('--source_prior', type=float, default=0.07,
                        help='Source domain prior for positive class (cough), default=0.07 (96/1369)')
    parser.add_argument('--target_prior', type=float, default=0.49,
                        help='Target domain prior for positive class (cough), default=0.49 (399/811)')

    # --- 训练设置 ---
    parser.add_argument('--batch_size', default=32, type=int, help='Train batchsize')
    parser.add_argument('--test_batch_size', default=1, type=int, help='Test batchsize, must be 1 for sliding window')
    parser.add_argument('--workers', type=int, default=4, help='Number of data loading workers')
    parser.add_argument('--seed', type=str, default='42', help='Manual seed')
    parser.add_argument('--gpu', default='0', type=str, help='id(s) for CUDA_VISIBLE_DEVICES')

    # === 消融实验参数 ===
    
    # --- WeightedRandomSampler 控制 ---
    parser.add_argument('--use_weighted_sampler', action='store_true', default=True,
                        help='Use weighted random sampler to handle class imbalance (Stage 1)')
    parser.add_argument('--no_weighted_sampler', dest='use_weighted_sampler', action='store_false',
                        help='Disable weighted random sampler')
    parser.add_argument('--use_weighted_sampler_stage2', action='store_true', default=False,
                        help='Use weighted sampler in Stage 2')
    
    # --- Focal Loss 参数 ---
    parser.add_argument('--use_focal_loss', action='store_true', default=False,
                        help='Use focal loss instead of cross entropy')
    parser.add_argument('--focal_gamma', type=float, default=2.0,
                        help='Focal loss gamma parameter. Set to 0 to disable focal loss effect')
    parser.add_argument('--focal_alpha', type=float, default=None,
                        help='Focal loss alpha parameter for class weighting. None for no weighting')
    
    # --- BCEWithLogits pos_weight 参数---
    parser.add_argument('--use_bce_pos_weight', action='store_true', default=False,
                        help='Use BCEWithLogitsLoss with pos_weight to boost recall')
    parser.add_argument('--bce_pos_weight', type=float, default=2.0,
                        help='pos_weight for positive class (cough) in BCEWithLogits. Higher = more recall. 建议: 1.5-3.0')
    
    # --- Logit Adjustment 参数 ---
    parser.add_argument('--use_logit_adjustment', action='store_true', default=False,
                        help='Use logit adjustment for long-tail distribution')
    parser.add_argument('--logit_adj_tau', type=float, default=1.0,
                        help='Temperature parameter for logit adjustment. Set to 0 to disable')
    
    # --- 快捷配置参数 ---
    parser.add_argument('--ablation_config', type=str, default=None,
                        choices=['combo1', 'combo2', 'combo3', 'combo4', 'combo5'],
                        help='Predefined ablation experiment configurations: '
                             'combo1: Focal Loss + Logit Adj (no sampler), '
                             'combo2: Only Logit Adj (no focal, no sampler), '
                             'combo3: Sampler + Focal (no logit adj), '
                             'combo4: Only Sampler, '
                             'combo5: ALl Enabled')
    
    # --- 课程学习参数 (Curriculum Learning for Stage 2) ---
    parser.add_argument('--use_curriculum_learning', action='store_true', default=False,
                        help='Enable curriculum learning based on teacher model confidence')
    parser.add_argument('--initial_confidence_threshold', type=float, default=0.95,
                        help='Initial confidence threshold for curriculum learning')
    parser.add_argument('--final_confidence_threshold', type=float, default=0.80,
                        help='Final confidence threshold for curriculum learning')
    
    # --- Stage 2 源域数据使用参数 ---
    parser.add_argument('--use_source_in_stage2', action='store_true', default=False,
                        help='Use source domain data in stage 2 (in addition to target domain data)')
    parser.add_argument('--source_target_ratio', type=float, default=1.0,
                        help='Ratio of source to target batches in stage 2 when use_source_in_stage2 is enabled')
    
    # --- Stage 2 半监督学习参数 ---
    parser.add_argument('--label_ratio', type=float, default=0.0,
                        help='Ratio of target domain samples in Stage 2 that use ground-truth labels (0.0 = unsupervised, 1.0 = fully supervised on target).')

    args = parser.parse_args()

    now = datetime.now()
    time_str = f'{now.month}-{now.day}_{now.hour}-{now.minute}'

    # 在输出路径中包含消融配置信息
    ablation_suffix = ""

    # 添加 Stage 2 源域数据使用标识
    if args.use_source_in_stage2:
        ablation_suffix += f"_S2Src{args.source_target_ratio}"
    
    # 添加 Stage 2 label_ratio 标识
    if args.label_ratio > 0:
        ablation_suffix += f"_S2Label{args.label_ratio}"
    
    args.out = os.path.join(args.out, f'{args.source_domain}_to_{args.target_domain}{ablation_suffix}_{time_str}')

    if args.gpu:
        os.environ['CUDA_DEVICE_ORDER'] = 'PCI_BUS_ID'
        os.environ['CUDA_VISIBLE_DEVICES'] = args.gpu

    return args

def set_reproducibility(seed):
    if seed != 'None':
        seed = int(seed)
        # 设置Python、NumPy、PyTorch的随机种子
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)  # 多GPU情况
        
        # 设置cuDNN为确定性模式
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False  # 关闭自动优化，保证可复现性
        
        # 设置Python哈希种子（可选，但更彻底）
        os.environ['PYTHONHASHSEED'] = str(seed)
        os.environ['CUBLAS_WORKSPACE_CONFIG'] = os.environ.get('CUBLAS_WORKSPACE_CONFIG', ':4096:8')

        torch.use_deterministic_algorithms(True, warn_only=True)

def main():
    args = parse_args()
    set_reproducibility(args.seed)
    
    # 打印消融实验配置
    print("\n" + "="*60)
    print("EXPERIMENT CONFIGURATION")
    print("="*60)
    print(f"Skip Stage 1: {'YES' if args.skip_stage1 else 'NO'}")
    if args.skip_stage1:
        print(f"  - Stage 1 Model Path: {args.stage1_model_path if args.stage1_model_path else 'Auto (latest from output/)'}")
    print(f"\n[Stage 1 配置]")
    print(f"WeightedRandomSampler (Stage 1): {'ENABLED' if args.use_weighted_sampler else 'DISABLED'}")
    print(f"Focal Loss: {'ENABLED' if args.use_focal_loss else 'DISABLED'}")
    if args.use_focal_loss:
        print(f"  - Gamma: {args.focal_gamma}")
        print(f"  - Alpha: {args.focal_alpha}")
    print(f"Logit Adjustment: {'ENABLED' if args.use_logit_adjustment else 'DISABLED'}")
    if args.use_logit_adjustment:
        print(f"  - Tau: {args.logit_adj_tau}")
    
    print(f"\n[Stage 2 配置]")
    print(f"Learning Rate: {args.finetune_lr:.2e}")
    print(f"WeightedRandomSampler (Stage 2): {'ENABLED' if args.use_weighted_sampler_stage2 else 'DISABLED'}")
    print(f"Distillation Weight (High→Low): {args.distill_weight_high} → {args.distill_weight_low}")
    print(f"KD Weight Cosine Decay: {'ENABLED' if args.use_kd_cosine_decay else 'DISABLED'}")
    print(f"KD Temperature: {args.distill_temperature}")
    print(f"KD Negative Margin: {args.kd_neg_margin}")
    print(f"Label Smoothing (Stage 2): {'DISABLED' if args.disable_label_smoothing_stage2 else 'ENABLED'}")
    print(f"BCE pos_weight: {'ENABLED (weight=' + str(args.bce_pos_weight) + ')' if args.use_bce_pos_weight else 'DISABLED'}")
    print(f"Label Ratio (Stage 2 Target Supervision): {args.label_ratio}")
    
    print(f"\n[概率校准和阈值]")
    print(f"Temperature Scaling: {'ENABLED' if args.apply_temperature_scaling else 'DISABLED'}")
    print(f"Prior Logit Shift: {'ENABLED' if args.apply_prior_shift else 'DISABLED'}")
    if args.apply_prior_shift:
        print(f"  - Source Prior: {args.source_prior:.4f}")
        print(f"  - Target Prior: {args.target_prior:.4f}")
        import numpy as np
        delta = np.log(args.target_prior / (1 - args.target_prior)) - np.log(args.source_prior / (1 - args.source_prior))
        print(f"  - Logit Shift (Δ): {delta:.4f} (系统性降低cough阈值)")
    print("="*60 + "\n")

    # 实例化训练器
    trainer = CrossDomainAudioTrainer(args)

    # 启动完整的两阶段训练
    trainer.run_full_training()


if __name__ == '__main__':
    main()

