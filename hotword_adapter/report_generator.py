import os
import json
import argparse
from typing import Dict, List, Tuple, Optional
from datetime import datetime


class ReportGenerator:
    def __init__(self, result_path: str):
        self.result_path = result_path
        self.result = self._load_result()
    
    def _load_result(self) -> Dict:
        with open(self.result_path, 'r', encoding='utf-8') as f:
            return json.load(f)
    
    def analyze_differences(self) -> Dict:
        base_candidates = set(self.result['base_candidates'])
        top_hotwords = set(item['word'] for item in self.result['top_hotwords'])
        
        retained = base_candidates & top_hotwords
        added = top_hotwords - base_candidates
        dropped = base_candidates - top_hotwords
        
        retained_list = [w for w in self.result['base_candidates'] if w in retained]
        added_list = [item['word'] for item in self.result['top_hotwords'] if item['word'] in added]
        dropped_list = [w for w in self.result['base_candidates'] if w in dropped]
        
        analysis = {
            'total_base_candidates': len(base_candidates),
            'total_top_hotwords': len(top_hotwords),
            'retained_count': len(retained),
            'added_count': len(added),
            'dropped_count': len(dropped),
            'retained_words': retained_list,
            'added_words': added_list,
            'dropped_words': dropped_list,
            'retention_rate': len(retained) / len(base_candidates) if base_candidates else 0,
            'replacement_rate': len(dropped) / len(base_candidates) if base_candidates else 0
        }
        
        return analysis
    
    def analyze_word_stats(self) -> Dict:
        top_hotwords = self.result['top_hotwords']
        
        frequencies = [item['frequency'] for item in top_hotwords]
        similarities = [item['similarity'] for item in top_hotwords]
        composite_scores = [item['composite_score'] for item in top_hotwords]
        weights = [item['normalized_weight'] for item in top_hotwords]
        
        stats = {
            'frequency': {
                'min': min(frequencies),
                'max': max(frequencies),
                'mean': sum(frequencies) / len(frequencies),
                'median': sorted(frequencies)[len(frequencies) // 2]
            },
            'similarity': {
                'min': min(similarities),
                'max': max(similarities),
                'mean': sum(similarities) / len(similarities),
                'median': sorted(similarities)[len(similarities) // 2]
            },
            'composite_score': {
                'min': min(composite_scores),
                'max': max(composite_scores),
                'mean': sum(composite_scores) / len(composite_scores),
                'median': sorted(composite_scores)[len(composite_scores) // 2]
            },
            'normalized_weight': {
                'min': min(weights),
                'max': max(weights),
                'mean': sum(weights) / len(weights),
                'median': sorted(weights)[len(weights) // 2]
            },
            'correlation_freq_similarity': self._calculate_correlation(frequencies, similarities),
            'correlation_freq_score': self._calculate_correlation(frequencies, composite_scores),
            'correlation_sim_score': self._calculate_correlation(similarities, composite_scores)
        }
        
        return stats
    
    def _calculate_correlation(self, x: List[float], y: List[float]) -> float:
        if len(x) < 2 or len(y) < 2:
            return 0.0
        
        n = len(x)
        mean_x = sum(x) / n
        mean_y = sum(y) / n
        
        numerator = sum((x[i] - mean_x) * (y[i] - mean_y) for i in range(n))
        denominator_x = sum((x[i] - mean_x) ** 2 for i in range(n)) ** 0.5
        denominator_y = sum((y[i] - mean_y) ** 2 for i in range(n)) ** 0.5
        
        if denominator_x == 0 or denominator_y == 0:
            return 0.0
        
        return numerator / (denominator_x * denominator_y)
    
    def simulate_asr_improvement(self) -> Dict:
        top_hotwords = self.result['top_hotwords']
        base_candidates = self.result['base_candidates']
        
        baseline_wer = 0.15
        improved_wer = baseline_wer
        
        word_coverage_score = 0.0
        weight_contribution = 0.0
        
        for item in top_hotwords:
            word = item['word']
            weight = item['normalized_weight']
            freq = item['frequency']
            sim = item['similarity']
            
            if word in base_candidates:
                coverage_factor = 1.0
            else:
                coverage_factor = 0.8
            
            if self.result['config']['weight_range'] == '1-100':
                normalized_weight = weight / 100.0
            else:
                normalized_weight = (weight + 6) / 11.0
            
            freq_factor = min(freq / self.result['corpus_stats']['max_word_frequency'], 1.0) if self.result['corpus_stats']['max_word_frequency'] > 0 else 0
            sim_factor = max(sim, 0.0)
            
            word_coverage_score += coverage_factor * (freq_factor * 0.5 + sim_factor * 0.5)
            weight_contribution += normalized_weight
        
        avg_coverage = word_coverage_score / len(top_hotwords) if top_hotwords else 0
        avg_weight = weight_contribution / len(top_hotwords) if top_hotwords else 0
        
        improvement_factor = 0.15 * avg_coverage + 0.10 * avg_weight
        improved_wer = baseline_wer * (1 - improvement_factor)
        
        relative_improvement = (baseline_wer - improved_wer) / baseline_wer * 100 if baseline_wer > 0 else 0
        
        hotword_boost_factors = []
        for item in top_hotwords:
            if self.result['config']['weight_range'] == '1-100':
                boost = item['normalized_weight'] / 50.0
            else:
                boost = (item['normalized_weight'] + 6) / 5.5
            
            boost_factor = 1.0 + (boost - 1.0) * 0.3
            hotword_boost_factors.append({
                'word': item['word'],
                'base_weight': item['normalized_weight'],
                'boost_factor': boost_factor,
                'expected_recognition_improvement': (boost_factor - 1.0) * 100
            })
        
        simulation = {
            'baseline_wer': baseline_wer,
            'improved_wer': improved_wer,
            'absolute_improvement': baseline_wer - improved_wer,
            'relative_improvement_percent': relative_improvement,
            'word_coverage_score': avg_coverage,
            'weight_contribution_score': avg_weight,
            'hotword_boost_analysis': hotword_boost_factors,
            'simulation_assumptions': [
                '基线词错误率 (WER): 15%',
                '热词覆盖率贡献: 15% 的 WER 降低潜力',
                '热词权重贡献: 10% 的 WER 降低潜力',
                '权重到识别率映射: 线性缩放',
                '未覆盖新词轻微降低效果'
            ]
        }
        
        return simulation
    
    def generate_report(self, output_path: Optional[str] = None) -> str:
        diff_analysis = self.analyze_differences()
        stats_analysis = self.analyze_word_stats()
        asr_simulation = self.simulate_asr_improvement()
        
        report_lines = []
        report_lines.append("=" * 80)
        report_lines.append("大模型知识蒸馏型热词适配器 - 分析报告")
        report_lines.append("=" * 80)
        report_lines.append("")
        report_lines.append(f"生成时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
        report_lines.append("")
        
        report_lines.append("-" * 80)
        report_lines.append("一、配置信息")
        report_lines.append("-" * 80)
        config = self.result['config']
        report_lines.append(f"  模型名称: {config['model_name']}")
        report_lines.append(f"  词频权重系数 (α): {config['alpha']}")
        report_lines.append(f"  语义相似度权重系数 (β): {config['beta']}")
        report_lines.append(f"  权重范围: {config['weight_range']}")
        report_lines.append(f"  Top-K 热词数: {config['top_k']}")
        report_lines.append("")
        
        report_lines.append("-" * 80)
        report_lines.append("二、语料库统计")
        report_lines.append("-" * 80)
        corpus_stats = self.result['corpus_stats']
        report_lines.append(f"  总文档数: {corpus_stats['total_documents']}")
        report_lines.append(f"  最大词频: {corpus_stats['max_word_frequency']}")
        report_lines.append("")
        
        report_lines.append("-" * 80)
        report_lines.append("三、热词差异分析")
        report_lines.append("-" * 80)
        report_lines.append(f"  基础候选集数量: {diff_analysis['total_base_candidates']}")
        report_lines.append(f"  蒸馏后 Top-K 数量: {diff_analysis['total_top_hotwords']}")
        report_lines.append(f"  保留词数量: {diff_analysis['retained_count']}")
        report_lines.append(f"  新增词数量: {diff_analysis['added_count']}")
        report_lines.append(f"  淘汰词数量: {diff_analysis['dropped_count']}")
        report_lines.append(f"  保留率: {diff_analysis['retention_rate']:.2%}")
        report_lines.append(f"  替换率: {diff_analysis['replacement_rate']:.2%}")
        report_lines.append("")
        
        if diff_analysis['retained_words']:
            report_lines.append("  [保留的热词]:")
            for i, word in enumerate(diff_analysis['retained_words'], 1):
                report_lines.append(f"    {i}. {word}")
            report_lines.append("")
        
        if diff_analysis['added_words']:
            report_lines.append("  [新增的热词]:")
            for i, word in enumerate(diff_analysis['added_words'], 1):
                report_lines.append(f"    {i}. {word}")
            report_lines.append("")
        
        if diff_analysis['dropped_words']:
            report_lines.append("  [淘汰的热词]:")
            for i, word in enumerate(diff_analysis['dropped_words'], 1):
                report_lines.append(f"    {i}. {word}")
            report_lines.append("")
        
        report_lines.append("-" * 80)
        report_lines.append("四、热词统计分析")
        report_lines.append("-" * 80)
        
        stats = stats_analysis
        report_lines.append("  【词频统计】:")
        report_lines.append(f"    最小值: {stats['frequency']['min']}")
        report_lines.append(f"    最大值: {stats['frequency']['max']}")
        report_lines.append(f"    平均值: {stats['frequency']['mean']:.2f}")
        report_lines.append(f"    中位数: {stats['frequency']['median']}")
        report_lines.append("")
        
        report_lines.append("  【语义相似度统计】:")
        report_lines.append(f"    最小值: {stats['similarity']['min']:.4f}")
        report_lines.append(f"    最大值: {stats['similarity']['max']:.4f}")
        report_lines.append(f"    平均值: {stats['similarity']['mean']:.4f}")
        report_lines.append(f"    中位数: {stats['similarity']['median']:.4f}")
        report_lines.append("")
        
        report_lines.append("  【综合得分统计】:")
        report_lines.append(f"    最小值: {stats['composite_score']['min']:.4f}")
        report_lines.append(f"    最大值: {stats['composite_score']['max']:.4f}")
        report_lines.append(f"    平均值: {stats['composite_score']['mean']:.4f}")
        report_lines.append(f"    中位数: {stats['composite_score']['median']:.4f}")
        report_lines.append("")
        
        report_lines.append("  【归一化权重统计】:")
        report_lines.append(f"    最小值: {stats['normalized_weight']['min']:.2f}")
        report_lines.append(f"    最大值: {stats['normalized_weight']['max']:.2f}")
        report_lines.append(f"    平均值: {stats['normalized_weight']['mean']:.2f}")
        report_lines.append(f"    中位数: {stats['normalized_weight']['median']:.2f}")
        report_lines.append("")
        
        report_lines.append("  【相关性分析】:")
        report_lines.append(f"    词频 vs 语义相似度: {stats['correlation_freq_similarity']:.4f}")
        report_lines.append(f"    词频 vs 综合得分: {stats['correlation_freq_score']:.4f}")
        report_lines.append(f"    语义相似度 vs 综合得分: {stats['correlation_sim_score']:.4f}")
        report_lines.append("")
        
        report_lines.append("-" * 80)
        report_lines.append("五、Top-10 热词详情")
        report_lines.append("-" * 80)
        
        for i, item in enumerate(self.result['top_hotwords'], 1):
            report_lines.append(f"  第 {i} 名: {item['word']}")
            report_lines.append(f"    词频: {item['frequency']}")
            report_lines.append(f"    语义相似度: {item['similarity']:.4f}")
            report_lines.append(f"    综合得分: {item['composite_score']:.4f}")
            report_lines.append(f"    归一化权重: {item['normalized_weight']:.2f}")
            
            in_base = item['word'] in self.result['base_candidates']
            report_lines.append(f"    状态: {'保留自基础集' if in_base else '新增词'}")
            report_lines.append("")
        
        report_lines.append("-" * 80)
        report_lines.append("六、FunASR 识别提升评估 (模拟)")
        report_lines.append("-" * 80)
        
        sim = asr_simulation
        report_lines.append("  【整体性能提升】:")
        report_lines.append(f"    基线词错误率 (WER): {sim['baseline_wer']:.2%}")
        report_lines.append(f"    优化后词错误率 (WER): {sim['improved_wer']:.2%}")
        report_lines.append(f"    绝对提升: {sim['absolute_improvement']:.4f} ({sim['absolute_improvement']*100:.2f} 个百分点)")
        report_lines.append(f"    相对提升: {sim['relative_improvement_percent']:.2f}%")
        report_lines.append("")
        
        report_lines.append("  【热词增强因子分析】:")
        for boost in sim['hotword_boost_analysis']:
            report_lines.append(f"    {boost['word']}:")
            report_lines.append(f"      基础权重: {boost['base_weight']:.2f}")
            report_lines.append(f"      增强因子: {boost['boost_factor']:.4f}x")
            report_lines.append(f"      预期识别提升: {boost['expected_recognition_improvement']:.2f}%")
        report_lines.append("")
        
        report_lines.append("  【模拟假设】:")
        for i, assumption in enumerate(sim['simulation_assumptions'], 1):
            report_lines.append(f"    {i}. {assumption}")
        report_lines.append("")
        
        report_lines.append("-" * 80)
        report_lines.append("七、FunASR 热词配置格式")
        report_lines.append("-" * 80)
        report_lines.append("")
        report_lines.append("  【热词列表格式 (可直接用于 FunASR)】:")
        report_lines.append("")
        
        for item in self.result['top_hotwords']:
            report_lines.append(f"  {item['word']} {item['normalized_weight']:.2f}")
        report_lines.append("")
        
        report_lines.append("  【使用说明】:")
        report_lines.append("    1. 将上述热词列表保存为 hotwords.txt 文件")
        report_lines.append("    2. 在 FunASR 配置中指定热词文件路径")
        report_lines.append("    3. 权重范围说明:")
        if config['weight_range'] == '1-100':
            report_lines.append("       - 权重范围: 1-100")
            report_lines.append("       - 越高表示该词越重要")
            report_lines.append("       - 推荐权重: 50-100 为高频重要词")
        else:
            report_lines.append("       - 权重范围: -6 到 5")
            report_lines.append("       - 正值: 提升该词的识别权重")
            report_lines.append("       - 负值: 降低该词的识别权重")
            report_lines.append("       - 推荐权重: 0-5 为重要热词")
        report_lines.append("")
        
        report_lines.append("=" * 80)
        report_lines.append("报告结束")
        report_lines.append("=" * 80)
        
        report_text = "\n".join(report_lines)
        
        if output_path:
            with open(output_path, 'w', encoding='utf-8') as f:
                f.write(report_text)
            print(f"报告已保存至: {output_path}")
        
        return report_text
    
    def generate_json_summary(self, output_path: Optional[str] = None) -> Dict:
        summary = {
            'report_generated_at': datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
            'config': self.result['config'],
            'corpus_stats': self.result['corpus_stats'],
            'difference_analysis': self.analyze_differences(),
            'statistical_analysis': self.analyze_word_stats(),
            'asr_improvement_simulation': self.simulate_asr_improvement(),
            'top_hotwords': self.result['top_hotwords']
        }
        
        if output_path:
            with open(output_path, 'w', encoding='utf-8') as f:
                json.dump(summary, f, ensure_ascii=False, indent=2)
            print(f"JSON 摘要已保存至: {output_path}")
        
        return summary


def main():
    parser = argparse.ArgumentParser(description='热词适配器报告生成器')
    parser.add_argument('--result', type=str, required=True, help='蒸馏结果 JSON 文件路径')
    parser.add_argument('--report', type=str, default=None, help='输出报告文件路径 (txt)')
    parser.add_argument('--json', type=str, default=None, help='输出 JSON 摘要文件路径')
    
    args = parser.parse_args()
    
    generator = ReportGenerator(args.result)
    
    if args.report:
        report = generator.generate_report(args.report)
    else:
        report = generator.generate_report()
        print(report)
    
    if args.json:
        generator.generate_json_summary(args.json)


if __name__ == '__main__':
    main()
