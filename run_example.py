#!/usr/bin/env python3
"""
大模型知识蒸馏型热词适配器 - 示例运行脚本
"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from hotword_adapter.distill_adapter import HotwordDistiller
from hotword_adapter.report_generator import ReportGenerator


def main():
    print("=" * 80)
    print("大模型知识蒸馏型热词适配器")
    print("=" * 80)
    print()
    
    corpus_path = os.path.join(os.path.dirname(__file__), 'data', 'corpus.txt')
    hotwords_path = os.path.join(os.path.dirname(__file__), 'data', 'base_hotwords.txt')
    output_path = os.path.join(os.path.dirname(__file__), 'output', 'distill_result.json')
    report_path = os.path.join(os.path.dirname(__file__), 'output', 'adapter_report.txt')
    json_summary_path = os.path.join(os.path.dirname(__file__), 'output', 'report_summary.json')
    
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    
    print("第一步: 初始化热词蒸馏器")
    print("-" * 80)
    
    distiller = HotwordDistiller(
        model_name='distilbert-base-uncased',
        alpha=0.5,
        beta=0.5,
        weight_range='1-100',
        top_k=10
    )
    
    print()
    print("第二步: 执行热词蒸馏")
    print("-" * 80)
    
    result = distiller.distill(
        corpus_path=corpus_path,
        hotwords_path=hotwords_path,
        output_path=output_path
    )
    
    print()
    print("第三步: 生成分析报告")
    print("-" * 80)
    
    generator = ReportGenerator(output_path)
    
    report = generator.generate_report(report_path)
    generator.generate_json_summary(json_summary_path)
    
    print()
    print("=" * 80)
    print("执行完成!")
    print("=" * 80)
    print()
    print("输出文件:")
    print(f"  蒸馏结果: {output_path}")
    print(f"  分析报告: {report_path}")
    print(f"  JSON摘要: {json_summary_path}")
    print()
    
    print("\n" + "=" * 80)
    print("Top-10 热词结果")
    print("=" * 80)
    
    for i, item in enumerate(result['top_hotwords'], 1):
        print(f"\n{i}. {item['word']}")
        print(f"   词频: {item['frequency']}")
        print(f"   语义相似度: {item['similarity']:.4f}")
        print(f"   综合得分: {item['composite_score']:.4f}")
        print(f"   归一化权重: {item['normalized_weight']:.2f}")
    
    print("\n" + "=" * 80)
    print("FunASR 热词配置格式")
    print("=" * 80)
    print()
    
    hotwords_asr = distiller.get_hotwords_for_asr(result)
    for word, weight in hotwords_asr:
        print(f"{word} {weight:.2f}")
    
    print()
    print("=" * 80)
    print("使用方法示例")
    print("=" * 80)
    print()
    print("命令行用法:")
    print("  # 执行热词蒸馏")
    print("  python -m hotword_adapter.distill_adapter \\")
    print("      --corpus data/corpus.txt \\")
    print("      --hotwords data/base_hotwords.txt \\")
    print("      --output output/distill_result.json \\")
    print("      --alpha 0.5 --beta 0.5 \\")
    print("      --weight_range 1-100 --top_k 10")
    print()
    print("  # 生成分析报告")
    print("  python -m hotword_adapter.report_generator \\")
    print("      --result output/distill_result.json \\")
    print("      --report output/adapter_report.txt \\")
    print("      --json output/report_summary.json")
    print()


if __name__ == '__main__':
    main()
