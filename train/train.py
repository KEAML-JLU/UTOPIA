from args import get_args, create_gnnencoder, create_classifier, create_adaptergnnencoder
from model.log import create_logger
import os
from datetime import datetime, timezone
import pandas as pd
import argparse

from model.metrictrain import MetricTrainer
from model.utils import log_args

def main():
    # 创建命令行参数解析器
    parser = argparse.ArgumentParser(description='Training script with configurable parameters')
    parser.add_argument('--dataset', type=str, default='bace', 
                       choices=['bace','hiv','tox21','muv','clintox','sider'],
                       help='Dataset to run')
    parser.add_argument('--nshot', type=int, default=5,
                       help='n_shot value')
    parser.add_argument('--ot_num', type=int, default=20,
                       help='ot_num value')
    parser.add_argument('--times', type=int, default=10,
                       help='Number of times to repeat each experiment')
    parser.add_argument('--gpu_id', type=int, default=0,
                       help='GPU ID to use')
    
    args_cmd = parser.parse_args()
    
    # 现在只处理单个dataset
    args = get_args(dataset=args_cmd.dataset, seed=0, gpu_id=args_cmd.gpu_id, data_dir="../data/chem_dataset/dataset/")
    args.n_shot = args_cmd.nshot
    args.use_ot = True
    args.use_ot_proto = True
    args.ot_num = args_cmd.ot_num
    
    auc_score_list = []
    auc_scores_list = []
    
    for j in range(args_cmd.times):
        current_time = datetime.now(timezone.utc).strftime("%Y_%m_%d_%H_%M") + f"time_{j}"
        args.log_dir = f"../metric_mixup_result/{args.n_shot}_finetune_otnum{args_cmd.ot_num}/{args.source_dataset}_{args.dataset}_{current_time}"
        logger = create_logger(os.path.join(args.log_dir, 'log.txt'))
        if not os.path.exists(args.log_dir):
            os.makedirs(args.log_dir)
        log_args(args, logger)
        trainer = MetricTrainer(logger, args)
        auc_score, auc_scores = trainer.metric_mix_up_finetune()
        auc_score_list.append(auc_score)
        auc_scores_list.append(auc_scores)
    
    current_time = datetime.now(timezone.utc).strftime("%Y_%m_%d_%H_%M")
    log_dir = f"../metric_mixup_result/{args.n_shot}_finetune_otnum{args_cmd.ot_num}/{args.source_dataset}_{args.dataset}_{current_time}_summary"
    if not os.path.exists(log_dir):
        os.makedirs(log_dir)
    
    # 保存结果
    auc_pd = pd.DataFrame(auc_score_list)
    average_auc = auc_pd.iloc[:, 0].mean()
    std_auc = auc_pd.iloc[:, 0].std()
    auc_pd_with_mean = auc_pd.copy()
    auc_pd_with_mean.loc['mean'] = [average_auc]
    auc_pd_with_mean.loc['std'] = [std_auc]
    auc_pd_with_mean.to_csv(log_dir + "/auc_num.csv")
    
    aucs_pd = pd.DataFrame(auc_scores_list)
    aucs_pd['Row_Mean'] = aucs_pd.mean(axis=1)
    column_means = aucs_pd.mean(axis=0)
    aucs_pd_with_means = aucs_pd.copy()
    aucs_pd_with_means.loc['Column_Mean'] = column_means
    aucs_pd_with_means.to_csv(log_dir + "/auc_task_num.csv")
    
    print(f"Training completed for dataset: {args_cmd.dataset}")
    print(f"Results saved to: {log_dir}")

if __name__ == "__main__":
    main()